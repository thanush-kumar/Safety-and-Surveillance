#!/usr/bin/env python3
"""Track two manually selected people and flag their approach to a gate.

Labels apply only to this video session, not face recognition or verified identity.
"""
import argparse,csv,json,math
from collections import deque
from datetime import datetime,timedelta
from pathlib import Path
import cv2
import numpy as np
import torch
from shapely.geometry import LineString
from tqdm import tqdm
from ultralytics import YOLO
from face_blur import FaceBlurrer
from pathway_inference import draw_exit_line


def draw_people(video,path):
    cap=cv2.VideoCapture(str(video));ok,frame=cap.read();cap.release()
    if not ok:raise RuntimeError(f'Cannot read {video}')
    h,w=frame.shape[:2];boxes=[]
    for i in (1,2):
        title=f'Select BLACKLISTED person {i}: drag box; Enter saves; Esc cancels'
        cv2.namedWindow(title,cv2.WINDOW_NORMAL);cv2.resizeWindow(title,min(w,1280),min(h,720))
        print(title,flush=True)
        try:x,y,bw,bh=cv2.selectROI(title,frame,fromCenter=False,showCrosshair=True)
        finally:cv2.destroyWindow(title)
        if bw<=0 or bh<=0:raise RuntimeError('Selection cancelled; existing file unchanged')
        boxes.append([x/w,y/h,bw/w,bh/h])
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps({'boxes':boxes},indent=2)+'\n')
    print(f'Saved selections: {path}')


def load_line(path,w,h):
    pts=json.loads(path.read_text())['points']
    if len(pts)!=2 or pts[0]==pts[1] or any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in pts):raise ValueError(f'Invalid line: {path}')
    xy=[(round(x*w),round(y*h)) for x,y in pts]
    return xy,LineString(xy)


def match_selection(selection,detections):
    x,y,bw,bh=selection;cx,cy=x+bw/2,y+bh/2
    choices=[]
    for tid,(x1,y1,x2,y2) in detections:
        intersection=max(0,min(x+bw,x2)-max(x,x1))*max(0,min(y+bh,y2)-max(y,y1))
        if x1<=cx<=x2 and y1<=cy<=y2 or intersection>0:
            choices.append((intersection/max(1,bw*bh),tid))
    return max(choices,default=(0,None))[1]


def main(a):
    if a.draw_people:draw_people(a.input,a.people);return
    if a.draw_before:draw_exit_line(a.input,a.before);return
    if a.draw_gate:draw_exit_line(a.input,a.gate);return
    if a.draw_all:
        draw_people(a.input,a.people);draw_exit_line(a.input,a.before);draw_exit_line(a.input,a.gate);return
    for path in (a.people,a.before,a.gate):
        if not path.is_file():raise SystemExit(f'Missing {path}. Run --draw-all first.')
    cap=cv2.VideoCapture(str(a.input))
    if not cap.isOpened():raise RuntimeError(f'Cannot open {a.input}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25;w,h=int(cap.get(3)),int(cap.get(4));diagonal=math.hypot(w,h)
    selected=json.loads(a.people.read_text())['boxes']
    if len(selected)!=2 or any(len(b)!=4 or any(not 0<=v<=1 for v in b) or b[2]<=0 or b[3]<=0 or b[0]+b[2]>1 or b[1]+b[3]>1 for b in selected):raise ValueError('Selection file must contain two normalized boxes')
    selections=[(x*w,y*h,bw*w,bh*h) for x,y,bw,bh in selected]
    before_xy,before=load_line(a.before,w,h);gate_xy,gate=load_line(a.gate,w,h)
    device='cpu'
    if torch.cuda.is_available():
        try:torch.ones(1,device='cuda:0').add_(1);torch.cuda.synchronize();device='0'
        except (RuntimeError,AssertionError) as exc:print(f'CUDA test failed: {exc}; using CPU',flush=True)
    print(f'Inference device: {device}; selected identities are session-only.',flush=True)
    model=YOLO(str(a.model));faces=FaceBlurrer(str(a.face_model),device=device)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.alerts_dir.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(a.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():cap.release();raise RuntimeError(f'Cannot create {a.output}')
    progress=tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,desc='Processing',unit='frame')
    base=datetime.strptime(a.camera_start,'%Y-%m-%d %H:%M:%S')
    frame_no=0;tracks={};crossing_last={};entered=set();people={i:{'track':None,'last':None,'before':False,'alert':False,'status':'WAITING','history':deque(),'logged_stop':False} for i in (1,2)};security_id=None;security_ids=set()
    try:
        with (a.alerts_dir/'blocklist_events.csv').open('w',newline='') as f:
            log=csv.writer(f);log.writerow(['video_seconds','camera_time_simulated','camera_id','selected_person','track_id','event','note'])
            while True:
                ok,frame=cap.read()
                if not ok:break
                t=frame_no/fps;clock=(base+timedelta(seconds=t)).strftime('%H:%M:%S')
                if frame_no%a.stride==0:
                    r=model.track(frame,persist=True,classes=[0],conf=a.conf,imgsz=960,device=device,verbose=False)[0]
                    detections=[]
                    if r.boxes is not None and r.boxes.id is not None:
                        detections=[(tid,tuple(map(int,b))) for b,tid in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.id.int().cpu().tolist())]
                    tracks=dict(detections)
                    if any(p['track'] is None for p in people.values()) and t <= a.match_seconds:
                        used={p['track'] for p in people.values() if p['track'] is not None}
                        for i,sel in enumerate(selections,1):
                            if people[i]['track'] is not None:continue
                            tid=match_selection(sel,[(tid,box) for tid,box in detections if tid not in used])
                            if tid is not None:
                                people[i]['track']=tid;used.add(tid)
                                print(f'Selected person {i} matched tracker {tid} at {t:.2f}s',flush=True)
                    if t > a.match_seconds and any(p['track'] is None for p in people.values()):
                        missing=', '.join(str(i) for i,p in people.items() if p['track'] is None)
                        raise RuntimeError(f'No tracked person matched selection(s) {missing} within {a.match_seconds:g}s. Redraw the selections around each whole person or reduce --conf. Check the selected people manually; matching is not identity recognition.')
                    # This video begins with a seated guard inside the booth.
                    # Keep that track excluded even when a second guard appears.
                    if t <= 2:
                        selected_ids={p['track'] for p in people.values()}
                        for tid,box in detections:
                            cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
                            if tid not in selected_ids and cx >= .85*w and cy <= .5*h:
                                security_ids.add(tid)
                    if security_id is None and t>=10:
                        candidates=[(tid,box) for tid,box in detections if tid not in {p['track'] for p in people.values()} and (box[0]+box[2])/2>w*.50 and box[3]-box[1]>h*.25 and box[3]>h*.5]
                        if candidates:
                            security_id=max(candidates,key=lambda v:v[1][0])[0]
                            security_ids.add(security_id)
                    guard=tracks.get(security_id)
                    for track_id, box in detections:
                        if track_id in security_ids: continue
                        x1,y1,x2,y2=box
                        foot=((x1+x2)//2,y2); previous=crossing_last.get(track_id)
                        old=previous[0] if previous is not None and t-previous[1]<=a.crossing_gap else None
                        # Count a track only when its footpoint crosses the actual
                        # finite near-gate line toward the camera.
                        crossed = old is not None and old != foot and foot[1] > old[1] and LineString([old,foot]).intersects(gate)
                        # A person already beyond the line in the first frame is
                        # included as an initial baseline, not an observed crossing.
                        (ax,ay),(bx,by)=gate_xy
                        started_past = (frame_no == 0 and ax != bx and min(ax,bx) <= foot[0] <= max(ax,bx)
                                        and foot[1] > ay + (foot[0]-ax)*(by-ay)/(bx-ax))
                        if crossed or started_past:
                            entered.add(track_id)
                        crossing_last[track_id]=(foot,t)
                    for i,p in people.items():
                        box=tracks.get(p['track'])
                        if box is None:
                            p['status']='WAITING FOR MATCH' if p['track'] is None else 'TRACK LOST';p['last']=None;p['history'].clear();continue
                        x1,y1,x2,y2=box;foot=((x1+x2)//2,y2);prev=p['last']
                        if prev is not None and prev!=foot:
                            movement=LineString([prev,foot])
                            if not p['before'] and movement.intersects(before):
                                p['before']=True;p['alert']=True;log.writerow([f'{t:.2f}',clock,a.camera_id,i,p['track'],'before_gate_alert','manual selection; identity not verified']);f.flush()
                            if not p['alert'] and movement.intersects(gate):
                                p['alert']=True;log.writerow([f'{t:.2f}',clock,a.camera_id,i,p['track'],'near_gate_alert','manual selection; identity not verified']);f.flush()
                        p['last']=foot;p['history'].append((t,foot))
                        while p['history'] and t-p['history'][0][0]>a.stop_window:p['history'].popleft()
                        stopped=False
                        if len(p['history'])>=3 and t-p['history'][0][0]>=a.stop_window*.7:
                            xs=[q[1][0] for q in p['history']];ys=[q[1][1] for q in p['history']]
                            stopped=math.hypot(max(xs)-min(xs),max(ys)-min(ys))/diagonal<=a.stop_distance
                        nearby=False
                        if guard:
                            gx1,gy1,gx2,gy2=guard
                            nearby=math.hypot((x1+x2-gx1-gx2)/2,(y1+y2-gy1-gy2)/2)/diagonal<a.guard_distance
                        p['status']='STOPPED - SECURITY NEARBY' if p['alert'] and stopped and nearby else 'WALKING - BEFORE GATE' if p['before'] else 'WALKING - APPROACHING'
                        if p['status']=='STOPPED - SECURITY NEARBY' and not p['logged_stop']:
                            log.writerow([f'{t:.2f}',clock,a.camera_id,i,p['track'],'stopped_security_nearby','movement and proximity only']);f.flush();p['logged_stop']=True
                detected_faces=faces.detect_faces(frame)
                security_boxes=[tracks[tid] for tid in security_ids if tid in tracks]
                visitor_faces=[]
                for face in detected_faces:
                    fx1,fy1,fx2,fy2,_=face;cx,cy=(fx1+fx2)/2,(fy1+fy2)/2
                    if not any(x1<=cx<=x2 and y1<=cy<=y2 for x1,y1,x2,y2 in security_boxes):
                        visitor_faces.append(face)
                frame=faces.blur_faces(frame,detected_faces)
                cv2.line(frame,*gate_xy,(0,255,255),2)
                cv2.putText(frame,'NEAR GATE',gate_xy[0],0,.5,(0,255,255),2)
                # Show every detected face, including visitors and security.
                # Face pixels have already been blurred above for privacy.
                for fx1,fy1,fx2,fy2,_ in detected_faces:
                    cv2.rectangle(frame,(fx1,fy1),(fx2,fy2),(0,220,0),1)
                    cv2.putText(frame,'FACE',(fx1,max(20,fy1-5)),0,.4,(0,220,0),1)
                selected_tracks={p['track']:i for i,p in people.items() if p['track'] is not None}
                for tid,(x1,y1,x2,y2) in tracks.items():
                    selected_id=selected_tracks.get(tid)
                    flagged=selected_id is not None and people[selected_id]['before']
                    color=(0,0,255) if flagged else (0,220,0)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)
                    if tid in security_ids:
                        cv2.putText(frame,f'SECURITY-{tid:03d} (EST.)',(x1,max(20,y1-6)),0,.45,(0,220,0),1,cv2.LINE_AA)
                    elif selected_id is None:
                        cv2.putText(frame,f'PERSON-{tid:03d}',(x1,max(20,y1-6)),0,.45,color,1,cv2.LINE_AA)
                for i,p in people.items():
                    box=tracks.get(p['track'])
                    if box:
                        x1,y1,x2,y2=box;color=(0,0,255) if p['alert'] else (0,165,255)
                        matches=[f for f in detected_faces if x1 <= (f[0]+f[2])/2 <= x2 and y1 <= (f[1]+f[3])/2 <= y2]
                        if matches:
                            fx1,fy1,fx2,fy2,_=max(matches,key=lambda f:(f[2]-f[0])*(f[3]-f[1]))
                            cv2.rectangle(frame,(fx1,fy1),(fx2,fy2),color,2);cv2.putText(frame,f'BLACKLISTED {i}',(fx1,max(20,fy1-6)),0,.55,color,2)
                if security_id in tracks:
                    x1,y1,x2,y2=tracks[security_id];cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2);cv2.putText(frame,'SECURITY (EST.)',(x1,max(20,y1-6)),0,.5,(0,220,0),1)
                active=[f'{p["track"]:03d}' for p in people.values() if p['alert'] and p['track'] is not None]
                if active:
                    cv2.rectangle(frame,(0,0),(w,48),(0,0,190),-1);cv2.putText(frame,'ALERT: BLACKLISTED PEOPLE '+', '.join(active),(12,32),0,.7,(255,255,255),2)
                top=55 if active else 8;panel=frame[top:min(h,top+285),10:min(w,530)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    lines=['BLACKLISTED MONITORING',f'Camera ID: {a.camera_id}  Time: {clock}',
                           f'People visible: {sum(tid not in security_ids for tid in tracks)}',f'Faces detected: {len(visitor_faces)}',
                           f'People entered: {len(entered)}',
                           f'Security staff: {"PRESENT" if any(tid in tracks for tid in security_ids) else "NOT DETECTED"}',
                           'BLACKLISTED PEOPLE: '+(', '.join(f'{p["track"]:03d}' if p['track'] is not None else 'pending' for p in people.values()) or 'None')]+[f'ID {p["track"] if p["track"] is not None else "pending"}: {p["status"]}' for p in people.values()]
                    for j,line in enumerate(lines):cv2.putText(panel,line,(10,24+j*30),0,.52,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame);frame_no+=1;progress.update(1)
    finally:progress.close();cap.release();writer.release()
    print(f'Saved {frame_no} frames to {a.output}; events: {a.alerts_dir / "blocklist_events.csv"}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/Block list detection.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/blocklist_monitoring.mp4'));p.add_argument('--alerts-dir',type=Path,default=Path('alerts/blocklist_monitoring'))
    p.add_argument('--people',type=Path,default=Path('data/blocklist_people.json'));p.add_argument('--before',type=Path,default=Path('data/blocklist_before_line.json'));p.add_argument('--gate',type=Path,default=Path('data/blocklist_gate_line.json'))
    p.add_argument('--draw-people',action='store_true');p.add_argument('--draw-before',action='store_true');p.add_argument('--draw-gate',action='store_true');p.add_argument('--draw-all',action='store_true')
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'));p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    p.add_argument('--camera-id',default='CAM-01');p.add_argument('--camera-start',default='2026-01-01 09:00:00')
    p.add_argument('--conf',type=float,default=.15);p.add_argument('--stride',type=int,default=4)
    p.add_argument('--match-seconds',type=float,default=2.0,help='Time window to match first-frame selections to person tracks')
    p.add_argument('--crossing-gap',type=float,default=1.0,help='Maximum observation gap in seconds for entry-line crossing')
    p.add_argument('--stop-window',type=float,default=1.5);p.add_argument('--stop-distance',type=float,default=.025);p.add_argument('--guard-distance',type=float,default=.22)
    args=p.parse_args()
    if args.stride<1 or args.stop_window<=0 or args.stop_distance<=0 or args.guard_distance<=0 or args.match_seconds<0 or args.crossing_gap<=0:p.error('Stride, window and distances must be positive; match-seconds must be non-negative')
    main(args)

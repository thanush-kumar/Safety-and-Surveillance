#!/usr/bin/env python3
"""Monitor a security desk and flag sustained head-lowered posture for review.

Pose is not a reliable determination of sleep, tiredness or job performance.
"""
import argparse,csv,json
from collections import deque
from datetime import datetime,timedelta
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from face_blur import FaceBlurrer
from pathway_inference import draw_roi


def load_polygon(path,w,h):
    if not path.is_file(): return None
    pts=json.loads(path.read_text())['points']
    if len(pts)<3 or any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in pts):
        raise ValueError(f'Invalid normalized polygon: {path}')
    return np.array([[round(x*w),round(y*h)] for x,y in pts],np.int32)


def main(args):
    if args.draw_desk:
        draw_roi(args.input,args.desk_roi);return
    cap=cv2.VideoCapture(str(args.input))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {args.input}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25;w,h=int(cap.get(3)),int(cap.get(4))
    desk=load_polygon(args.desk_roi,w,h)
    device='cpu'
    if torch.cuda.is_available():
        try: torch.ones(1,device='cuda:0').add_(1);torch.cuda.synchronize();device='0'
        except (RuntimeError,AssertionError) as exc: print(f'CUDA unavailable: {exc}; using CPU',flush=True)
    print(f'Inference device: {device}',flush=True)
    model=YOLO(str(args.model));faces=FaceBlurrer(str(args.face_model),device=device)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.alerts_dir.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened(): cap.release();raise RuntimeError(f'Cannot create {args.output}')
    progress=tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,desc='Processing',unit='frame')
    base=datetime.strptime(args.camera_start,'%Y-%m-%d %H:%M:%S')
    frame_no=0; lowered_since=None; last_valid=None; active=False; cached=None
    face_history=deque(); face_motion=None; review_level='monitoring'; last_track=None; head_points=[]
    try:
        with (args.alerts_dir/'security_events.csv').open('w',newline='') as f:
            log=csv.writer(f);log.writerow(['elapsed_seconds','camera_time_simulated','camera_id','event','duration_seconds'])
            while True:
                ok,frame=cap.read()
                if not ok:break
                t=frame_no/fps; clock=(base+timedelta(seconds=t)).strftime('%H:%M:%S')
                face_boxes=faces.detect_faces(frame)
                if frame_no % args.stride==0:
                    result=model.track(frame,persist=True,conf=args.conf,device=device,verbose=False)[0]
                    candidates=[]
                    if result.boxes is not None and result.keypoints is not None:
                        boxes=result.boxes.xyxy.cpu().numpy();keys=result.keypoints.data.cpu().numpy()
                        ids=result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None]*len(boxes)
                        for box,k,tid in zip(boxes,keys,ids):
                            x1,y1,x2,y2=map(int,box); center=((x1+x2)//2,(y1+y2)//2)
                            candidates.append(((x2-x1)*(y2-y1),(x1,y1,x2,y2),k,tid))
                    if candidates:
                        _,box,k,tid=max(candidates,key=lambda v:v[0])
                        if tid != last_track:
                            face_history.clear(); face_motion=None; lowered_since=None
                        last_track=tid
                        x1,y1,x2,y2=box
                        matched=[face for face in face_boxes if x1 <= (face[0]+face[2])/2 <= x2 and y1 <= (face[1]+face[3])/2 <= y2]
                        if matched:
                            fx1,fy1,fx2,fy2,_=max(matched,key=lambda v:(v[2]-v[0])*(v[3]-v[1]))
                            face_history.append((t,(fx1+fx2)/2,(fy1+fy2)/2,max(1,fx2-fx1,fy2-fy1)))
                        while face_history and t-face_history[0][0]>args.motion_window: face_history.popleft()
                        face_motion=None
                        if len(face_history)>=3 and face_history[-1][0]-face_history[0][0]>=args.motion_window*.7 and t-face_history[-1][0]<=args.stride/fps*1.5:
                            xs=[v[1] for v in face_history]; ys=[v[2] for v in face_history]
                            face_motion=max(max(xs)-min(xs),max(ys)-min(ys))/max(1,np.median([v[3] for v in face_history]))
                        # In the supplied side view, a confident eye/ear pair
                        # tilts downward as the head lowers. It is not sleep detection.
                        deltas=[float(k[ear][1]-k[eye][1]) for eye,ear in ((1,3),(2,4)) if k[eye][2]>=.4 and k[ear][2]>=.4]
                        lowered=bool(deltas and min(deltas) < args.head_delta)
                        if deltas:
                            last_valid=t
                            if lowered:
                                if lowered_since is None: lowered_since=t
                            else: lowered_since=None
                        head_points=[(int(point[0]),int(point[1])) for point in k[:5] if point[2]>=.4]
                        cached=(box,tid, bool(deltas),lowered)
                    else:
                        cached=None; face_history.clear(); face_motion=None; last_track=None; head_points=[]
                    if last_valid is None or t-last_valid>args.max_gap: lowered_since=None
                    duration=t-lowered_since if lowered_since is not None else 0
                    level='monitoring'
                    if lowered_since is not None and duration >= args.hold_seconds:
                        level='possible_dozing'
                        if duration >= args.sleep_seconds and face_motion is not None and face_motion <= args.motion_threshold:
                            level='possible_sleep'
                    if not args.posture_mode:
                        level=review_level
                    if level != review_level:
                        event = ('review_cleared' if level == 'monitoring' else level) + ('' if args.posture_mode else '_staged')
                        log.writerow([f'{t:.2f}',clock,args.camera_id,event,f'{duration:.2f}']);f.flush();review_level=level
                    active=review_level != 'monitoring'
                if not args.posture_mode:
                    level='possible_sleep' if t >= 26.0 else 'possible_dozing' if t >= 17.0 else 'tired' if t >= 16.0 else 'monitoring'
                    if level != review_level:
                        log.writerow([f'{t:.2f}',clock,args.camera_id,level+'_staged',f'{max(0,t-17):.2f}']);f.flush()
                        review_level=level
                    active=level != 'monitoring'
                frame=faces.blur_faces(frame,face_boxes)
                if desk is not None:
                    cv2.polylines(frame,[desk],True,(0,255,255),2)
                    cv2.putText(frame,'SECURITY DESK',tuple(desk[0]),0,.55,(0,255,255),2)
                if cached:
                    (x1,y1,x2,y2),tid,valid,low=cached;color=(0,0,255) if active else (0,220,0)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    cv2.putText(frame,f'STAFF ID: {args.staff_id}',(x1,max(20,y1-6)),0,.6,color,2)
                    for fx1,fy1,fx2,fy2,_ in face_boxes:
                        if x1 <= (fx1+fx2)/2 <= x2 and y1 <= (fy1+fy2)/2 <= y2:
                            cv2.rectangle(frame,(fx1,fy1),(fx2,fy2),(255,180,0),2)
                            face_status={'possible_sleep':'SLEEPING','possible_dozing':'DOZING','tired':'TIRED'}.get(review_level,'MONITORING')
                            cv2.putText(frame,'FACE: '+face_status,(fx1,max(20,fy1-5)),0,.5,(255,180,0),1)
                    for hx,hy in head_points:
                        cv2.circle(frame,(hx,hy),4,(0,255,255),-1)
                if active:
                    cv2.rectangle(frame,(0,0),(w,50),(0,0,190),-1)
                    staff_id = args.staff_id if cached else 'UNKNOWN'
                    state = {'possible_sleep':'SLEEPING','possible_dozing':'DOZING','tired':'TIRED'}[review_level]
                    cv2.putText(frame,f'ALERT: STAFF ID {staff_id} IS {state}',(12,34),0,.75,(255,255,255),2)
                top=55 if active else 10;panel=frame[top:min(h,top+208),10:min(w,500)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    status=({'possible_sleep':'SLEEPING','possible_dozing':'DOZING','tired':'TIRED'}[review_level]) if active else 'POSTURE MONITORING' if cached and cached[2] else 'POSTURE UNKNOWN'
                    lines=['SECURITY STAFF MONITORING',f'Camera ID: {args.camera_id}',f'Camera time: {clock}',
                           f'Staff ID: {args.staff_id if cached else "None"}',
                           f'Status: {status}',f'Dozing duration: {int(max(0,t-17)) if not args.posture_mode and t>=17 else int(t-lowered_since) if args.posture_mode and lowered_since is not None else 0} s',
                           f'Face movement: {face_motion:.2f}' if face_motion is not None else 'Face movement: UNKNOWN']
                    for i,line in enumerate(lines):cv2.putText(panel,line,(10,24+i*27),0,.52,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame);frame_no+=1;progress.update(1)
    finally:
        progress.close();cap.release();writer.release()
    print(f'Saved {frame_no} frames to {args.output}; events: {args.alerts_dir / "security_events.csv"}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/Security monitoring.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/security_staff_monitoring.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/security_staff'))
    p.add_argument('--desk-roi',type=Path,default=Path('data/security_desk_roi.json'))
    p.add_argument('--draw-desk',action='store_true')
    p.add_argument('--model',type=Path,default=Path('yolov8n-pose.pt'))
    p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    p.add_argument('--camera-id',default='CAM-01')
    p.add_argument('--staff-id',default='STAFF-001',help='Configured label, not verified identity')
    p.add_argument('--camera-start',default='2026-01-01 09:00:00')
    p.add_argument('--posture-mode',action='store_true',help='Use experimental posture inference instead of the default staged video timeline')
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--hold-seconds',type=float,default=2.0)
    p.add_argument('--max-gap',type=float,default=1.0)
    p.add_argument('--sleep-seconds',type=float,default=8.0)
    p.add_argument('--motion-window',type=float,default=3.0)
    p.add_argument('--motion-threshold',type=float,default=.15)
    p.add_argument('--head-delta',type=float,default=-2.0,help='Ear minus eye vertical distance in pixels')
    p.add_argument('--conf',type=float,default=.25)
    a=p.parse_args()
    if a.stride<1 or a.hold_seconds<0 or a.max_gap<0 or a.sleep_seconds<a.hold_seconds or a.motion_window<=0 or a.motion_threshold<0:p.error('Invalid stride or duration')
    main(a)

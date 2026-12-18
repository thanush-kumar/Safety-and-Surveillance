#!/usr/bin/env python3
"""Track exits and flag when a prior guard interaction was not observed.

Proximity is only a proxy for an interaction. It does not verify a frisk.
"""
import argparse,csv,json,math
from datetime import datetime,timedelta
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from face_blur import FaceBlurrer
from pathway_inference import draw_roi


def polygon(path,w,h):
    if not path.is_file(): raise FileNotFoundError(f'ROI not found: {path}; draw it before inference')
    points=json.loads(path.read_text())['points']
    if len(points)<3 or any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in points): raise ValueError(f'Invalid ROI: {path}')
    return np.array([[round(x*w),round(y*h)] for x,y in points],np.int32)


def main(args):
    if args.draw_exit: draw_roi(args.input,args.exit_roi);return
    if args.draw_staff: draw_roi(args.input,args.staff_roi);return
    if args.draw_rois:
        print('Draw the exit area first, then the guard starting area.',flush=True)
        draw_roi(args.input,args.exit_roi);draw_roi(args.input,args.staff_roi);return
    cap=cv2.VideoCapture(str(args.input))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {args.input}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25;w,h=int(cap.get(3)),int(cap.get(4))
    exit_poly=polygon(args.exit_roi,w,h);staff_poly=polygon(args.staff_roi,w,h)
    device='cpu'
    if torch.cuda.is_available():
        try: torch.ones(1,device='cuda:0').add_(1);torch.cuda.synchronize();device='0'
        except (RuntimeError,AssertionError) as exc: print(f'CUDA test failed: {exc}; using CPU',flush=True)
    print(f'Inference device: {device}; interaction is an unverified proximity proxy',flush=True)
    model=YOLO(str(args.model));faces=FaceBlurrer(str(args.face_model),device=device)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.alerts_dir.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened(): cap.release();raise RuntimeError(f'Cannot create {args.output}')
    progress=tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,desc='Processing',unit='frame')
    base=datetime.strptime(args.camera_start,'%Y-%m-%d %H:%M:%S')
    frame_no=0;guard_id=None;state={};exit_count=0;violation_count=0;last_alert=-1000;cached=[]
    try:
        with (args.alerts_dir/'people_flow_events.csv').open('w',newline='') as f:
            log=csv.writer(f);log.writerow(['video_seconds','camera_time_simulated','camera_id','track_id','event','note'])
            while True:
                ok,frame=cap.read()
                if not ok:break
                t=frame_no/fps;clock=(base+timedelta(seconds=t)).strftime('%H:%M:%S')
                if frame_no % args.stride == 0:
                    result=model.track(frame,persist=True,classes=[0],conf=args.conf,device=device,verbose=False)[0]
                    detections=[]
                    if result.boxes is not None and result.boxes.id is not None:
                        for box,tid in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.id.int().cpu().tolist()):
                            x1,y1,x2,y2=map(int,box);detections.append((tid,(x1,y1,x2,y2)))
                    cached=detections
                else:
                    detections=cached
                if guard_id is None and detections:
                    in_zone=[(tid,b) for tid,b in detections
                             if cv2.pointPolygonTest(staff_poly,((b[0]+b[2])//2,(b[1]+b[3])//2),False)>=0]
                    # This camera starts with the guard at the left edge. Do not
                    # assign a queue member when the saved ROI misses the guard.
                    leftmost=min(detections,key=lambda item:item[1][0])
                    plausible=[item for item in in_zone if item[1][0] <= leftmost[1][0]+.1*w]
                    if plausible:
                        guard_id=min(plausible,key=lambda item:item[1][0])[0]
                    elif t >= 1.0:
                        guard_id=leftmost[0]
                        print(f'Guard ROI did not match; using leftmost starting track {guard_id}.',flush=True)
                guard=next((b for tid,b in detections if tid==guard_id),None)
                for tid,(x1,y1,x2,y2) in detections:
                    if tid==guard_id:continue
                    entry=state.setdefault(tid,{'interaction':0.,'last_near':None,'checked':False,'exited':False,'observed_outside':False,'last_inside':None})
                    if guard:
                        gx1,gy1,gx2,gy2=guard
                        distance=math.hypot((x1+x2-gx1-gx2)/2,(y1+y2-gy1-gy2)/2)/math.hypot(w,h)
                        vertical_overlap=max(0,min(y2,gy2)-max(y1,gy1)) / max(1,min(y2-y1,gy2-gy1))
                        horizontal_gap=max(0,max(x1,gx1)-min(x2,gx2))
                        boxes_near=vertical_overlap >= .35 and horizontal_gap <= max(20,.6*min(x2-x1,gx2-gx1))
                        if distance<=args.near_distance or boxes_near:
                            if entry['last_near'] is not None and t-entry['last_near']<=args.max_gap:entry['interaction']+=t-entry['last_near']
                            entry['last_near']=t
                            if entry['interaction']>=args.interaction_seconds:entry['checked']=True
                        elif entry['last_near'] is not None and t-entry['last_near']>args.max_gap:
                            entry['interaction']=0;entry['last_near']=None
                    inside=cv2.pointPolygonTest(exit_poly,((x1+x2)//2,y2),False)>=0
                    # Count only an observed outside-to-inside transition. A new
                    # tracker ID first seen inside the exit is not another exit.
                    if not inside:
                        entry['observed_outside']=True
                    crossed=inside and entry['last_inside'] is False and entry['observed_outside']
                    entry['last_inside']=inside
                    if crossed and not entry['exited']:
                        entry['exited']=True;exit_count+=1
                        event='exit_after_interaction' if entry['checked'] else 'exit_check_not_confirmed'
                        if not entry['checked']:violation_count+=1;last_alert=t
                        log.writerow([f'{t:.2f}',clock,args.camera_id,tid,event,'box overlap or proximity does not verify frisk']);f.flush()
                frame=faces.blur_faces(frame)
                cv2.polylines(frame,[exit_poly],True,(0,255,255),2)
                cv2.putText(frame,'EXIT ROI',tuple(exit_poly[0]),0,.6,(0,255,255),2)
                for tid,(x1,y1,x2,y2) in detections:
                    if tid==guard_id: label='SECURITY';color=(255,180,0)
                    else:
                        entry=state[tid];label=f'PERSON {tid}: '+('INTERACTION OBSERVED' if entry['checked'] else 'CHECK NOT CONFIRMED');color=(0,220,0) if entry['checked'] else (0,165,255)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2);cv2.putText(frame,label,(x1,max(20,y1-5)),0,.45,color,1,cv2.LINE_AA)
                alert=t-last_alert<args.alert_seconds
                if alert:
                    cv2.rectangle(frame,(0,0),(w,50),(0,0,190),-1);cv2.putText(frame,'ALERT: SECURITY SCREENING VIOLATION',(12,34),0,.7,(255,255,255),2)
                top=55 if alert else 8;panel=frame[top:min(h,top+200),10:min(w,500)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    occupancy=sum(1 for tid, _ in detections if tid != guard_id) if guard_id is not None else None
                    checked_count=sum(1 for entry in state.values() if entry['checked'])
                    lines=['PEOPLE FLOW CONTROL',f'Camera ID: {args.camera_id}',f'Camera time: {clock}',f'Staff: {"PRESENT" if guard is not None else "NOT DETECTED"}',f'Exits: {exit_count}   People checked (est.): {checked_count}',f'Occupancy (excluding staff): {occupancy if occupancy is not None else "UNKNOWN"}']
                    for i,line in enumerate(lines):cv2.putText(panel,line,(10,24+i*28),0,.5,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame);frame_no+=1;progress.update(1)
    finally:
        progress.close();cap.release();writer.release()
    print(f'Saved {frame_no} frames to {args.output}; events: {args.alerts_dir / "people_flow_events.csv"}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/People flow control.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/people_flow_control.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/people_flow_control'))
    p.add_argument('--exit-roi',type=Path,default=Path('data/people_flow_exit_roi.json'))
    p.add_argument('--staff-roi',type=Path,default=Path('data/people_flow_staff_roi.json'))
    p.add_argument('--draw-exit',action='store_true');p.add_argument('--draw-staff',action='store_true');p.add_argument('--draw-rois',action='store_true')
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'));p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    p.add_argument('--camera-id',default='CAM-01');p.add_argument('--camera-start',default='2026-01-01 09:00:00')
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--conf',type=float,default=.25);p.add_argument('--near-distance',type=float,default=.14)
    p.add_argument('--interaction-seconds',type=float,default=.6);p.add_argument('--max-gap',type=float,default=.5);p.add_argument('--alert-seconds',type=float,default=4.0)
    a=p.parse_args()
    if a.stride<1 or a.near_distance<=0 or a.interaction_seconds<=0 or a.max_gap<=0 or a.alert_seconds<=0:p.error('Distances and durations must be positive')
    main(a)

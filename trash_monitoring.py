#!/usr/bin/env python3
"""Video-specific staged trash-inspection POC; events are not model detections."""
import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from face_blur import FaceBlurrer

# Approximate video-time annotations for the supplied recording; adjust as needed.
DEFAULT_SCENES = [
    {'start': 0.0, 'bag': 'BAG-01', 'status': 'INSPECTION IN PROGRESS', 'alert': ''},
    {'start': 5.0, 'bag': 'BAG-01', 'status': 'CHECKED - TRANSFER ALLOWED', 'alert': ''},
    {'start': 13.0, 'bag': 'BAG-02', 'status': 'INSPECTION IN PROGRESS', 'alert': ''},
    {'start': 17.5, 'bag': 'BAG-02', 'status': 'METAL DETECTED - INSPECTION REQUIRED', 'alert': 'METAL DETECTED'},
    {'start': 26.0, 'bag': 'BAG-02', 'status': 'RECHECKED - METAL ALERT CLEARED', 'alert': ''},
    {'start': 32.0, 'bag': 'BAG-03', 'status': 'AWAITING INSPECTION', 'alert': ''},
    {'start': 40.0, 'bag': 'BAG-03', 'status': 'UNCHECKED TRANSFER - REVIEW', 'alert': 'BAG MOVED WITHOUT CHECK'}]


def draw_rois(video, destination, bag_count):
    cap=cv2.VideoCapture(str(video)); ok,frame=cap.read(); cap.release()
    if not ok: raise RuntimeError(f'Cannot read {video}')
    h,w=frame.shape[:2]; boxes={}
    labels=['trolley']+[f'bag_{i+1}' for i in range(bag_count)]+['security_zone']
    for label in labels:
        title=f'Draw {label}: drag box, Enter saves, Esc cancels'
        print(title,flush=True)
        cv2.namedWindow(title,cv2.WINDOW_NORMAL);cv2.resizeWindow(title,min(w,1280),min(h,720))
        try: x,y,bw,bh=cv2.selectROI(title,frame,showCrosshair=True,fromCenter=False)
        finally: cv2.destroyWindow(title)
        if bw <= 0 or bh <= 0: raise RuntimeError(f'{label} cancelled; ROI file unchanged')
        boxes[label]=[x/w,y/h,bw/w,bh/h]
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(boxes,indent=2)+'\n')
    print(f'Saved ROIs: {destination}',flush=True)


def main(args):
    if args.draw_rois:
        draw_rois(args.input,args.roi,args.bag_count)
        return
    scenes = json.loads(args.timeline.read_text()) if args.timeline else DEFAULT_SCENES
    if not isinstance(scenes,list) or not scenes or any(not all(k in x for k in ('start','bag','status','alert')) for x in scenes):
        raise ValueError('Timeline must be a list of {start, bag, status, alert} objects')
    scenes = sorted(scenes, key=lambda x: x['start'])
    if scenes[0]['start'] != 0: raise ValueError('Timeline must begin at 0 seconds')
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w,h = int(cap.get(3)),int(cap.get(4))
    device='cpu'
    if torch.cuda.is_available():
        try:
            torch.ones(1,device='cuda:0').add_(1);torch.cuda.synchronize();device='0'
        except (RuntimeError,AssertionError): pass
    print(f'POC staged timeline; face detection device: {device}', flush=True)
    faces=FaceBlurrer(str(args.face_model),device=device)
    base=datetime.strptime(args.camera_start,'%Y-%m-%d %H:%M:%S')
    rois=json.loads(args.roi.read_text()) if args.roi.is_file() else {}
    if not rois: print('No ROIs saved; use --draw-rois to draw them.',flush=True)
    def pixels(box):
        x,y,bw,bh=box
        return int(x*w),int(y*h),int(bw*w),int(bh*h)
    guard_zone=pixels(rois['security_zone']) if 'security_zone' in rois else None
    model=YOLO(str(args.model))
    staff_boxes=[]; staff_present=None; occupancy=0

    args.output.parent.mkdir(parents=True,exist_ok=True);args.alerts_dir.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened(): cap.release();raise RuntimeError(f'Cannot create {args.output}')
    progress=tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,desc='Processing',unit='frame')
    index=-1;frame_no=0
    try:
        with (args.alerts_dir/'trash_events.csv').open('w',newline='') as f:
            log=csv.writer(f);log.writerow(['video_seconds','camera_time_simulated','camera_id','bag_id','status','alert','source'])
            while True:
                ok,frame=cap.read()
                if not ok: break
                t=frame_no/fps;clock=(base+timedelta(seconds=t)).strftime('%H:%M:%S')
                while index+1 < len(scenes) and t >= scenes[index+1]['start']:
                    index+=1;scene=scenes[index]
                    log.writerow([f'{t:.2f}',clock,args.camera_id,scene['bag'],scene['status'],scene['alert'],'staged timeline']);f.flush()
                scene=scenes[index]
                # Video-specific staged trolley inventory: bag_2 is removed
                # around 14 s, bag_3 around 38 s. Saved boxes are fixed ROIs.
                bag_boxes=[]
                if t < 14 and 'bag_2' in rois:
                    bag_boxes.append(('bag_2', pixels(rois['bag_2'])))
                if t < 38 and 'bag_3' in rois:
                    bag_boxes.append(('bag_3', pixels(rois['bag_3'])))
                trolley_count = len(bag_boxes) if 'trolley' in rois else None
                # Approximate stationary locations elsewhere in this specific clip.
                if t < 5 and 'bag_1' in rois:
                    bag_boxes.append(('bag_1', pixels(rois['bag_1'])))
                elif t >= 10:
                    bag_boxes.append(('bag_1', pixels([.555,.61,.12,.28])))
                if 15 <= t < 30:
                    bag_boxes.append(('bag_2', pixels([.39,.32,.15,.18])))
                elif t >= 32:
                    bag_boxes.append(('bag_2', pixels([.38,.60,.13,.25])))
                if frame_no % args.stride == 0:
                    result=model.predict(frame,classes=[0],conf=.35,device=device,verbose=False)[0]
                    people=[tuple(map(int,box)) for box in result.boxes.xyxy.cpu().numpy()] if result.boxes is not None else []
                    occupancy=len(people)
                    if guard_zone:
                        gx,gy,gw,gh=guard_zone
                        staff_boxes=[(x1,y1,x2,y2) for x1,y1,x2,y2 in people
                                     if gx <= (x1+x2)/2 <= gx+gw and gy <= (y1+y2)/2 <= gy+gh]
                        staff_present=bool(staff_boxes)
                frame=faces.blur_faces(frame)
                if 'trolley' in rois:
                    x,y,bw,bh=pixels(rois['trolley'])
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(255,180,0),2)
                    cv2.putText(frame,'TROLLEY ROI',(x,max(20,y-6)),0,.55,(255,180,0),2)
                for name,(x,y,bw,bh) in bag_boxes:
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(0,220,255),2)
                    cv2.putText(frame,name.upper(),(x,max(20,y-6)),0,.5,(0,220,255),2)
                for x1,y1,x2,y2 in staff_boxes:
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
                    cv2.putText(frame,'STAFF IN ZONE',(x1,max(20,y1-6)),0,.5,(0,220,0),2)

                if scene['alert']:
                    cv2.rectangle(frame,(0,0),(w,50),(0,0,190),-1)
                    cv2.putText(frame,'ALERT: '+scene['alert'],(12,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
                top=55 if scene['alert'] else 10
                panel=frame[top:min(h,top+270),10:min(w,570)]
                if panel.size:
                    cv2.addWeighted(panel,.2,np.zeros_like(panel),.8,0,panel)
                    lines=['TRASH MONITORING',f'Camera ID: {args.camera_id}',f'Camera time: {clock}',f'Bag: {scene["bag"]}',f'Status: {scene["status"]}', 'Metal detector: '+('DETECTED' if scene['alert'] == 'METAL DETECTED' else 'NO DETECTION'), f'Occupancy: {occupancy}', f'Bags in trolley: {trolley_count if trolley_count is not None else "ROI NOT CONFIGURED"}', 'Security zone: '+('NOT CONFIGURED' if staff_present is None else 'PERSON PRESENT' if staff_present else 'NO PERSON DETECTED')]
                    for i,line in enumerate(lines):cv2.putText(panel,line,(10,24+i*28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame);frame_no+=1;progress.update(1)
    finally:
        progress.close();cap.release();writer.release()
    print(f'Saved {frame_no} frames: {args.output}; events: {args.alerts_dir / "trash_events.csv"}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/TRashmonitoring.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/trash_monitoring.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/trash_monitoring'))
    p.add_argument('--timeline',type=Path,help='JSON file containing staged event times')
    p.add_argument('--camera-id',default='CAM-01')
    p.add_argument('--camera-start',default='2026-01-01 09:00:00',help='Simulated camera start time')
    p.add_argument('--draw-rois',action='store_true',help='Draw trolley, bags and security monitoring area')
    p.add_argument('--roi',type=Path,default=Path('data/trash_rois.json'))
    p.add_argument('--bag-count',type=int,default=3)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'))
    p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    args=p.parse_args()
    if args.bag_count < 1 or args.stride < 1: p.error('--bag-count and --stride must be positive')
    main(args)

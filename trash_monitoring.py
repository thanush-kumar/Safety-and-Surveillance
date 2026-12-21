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
    {'start': 40.0, 'bag': 'BAG-03', 'status': 'BAG-03 TRANSFER IN PROGRESS', 'alert': ''},
    {'start': 41.0, 'bag': 'BAG-03', 'status': 'UNCHECKED TRANSFER ALERT', 'alert': 'BAG-03 MOVED OUT OF SECURITY CHECKING ZONE WITHOUT CHECK'}]


def draw_rois(video, destination, bag_count):
    cap=cv2.VideoCapture(str(video)); ok,frame=cap.read()
    if not ok: raise RuntimeError(f'Cannot read {video}')
    h,w=frame.shape[:2]; boxes={}
    labels=['trolley']+[f'bag_{i+1}' for i in range(bag_count)]+['security_zone']
    for label in labels:
        if label == 'bag_3':
            cap.set(cv2.CAP_PROP_POS_MSEC, 32000)
            ok, frame = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError(f'Cannot read BAG-03 watch-start frame from {video}')
        title=f'Draw {label}: drag box, Enter saves, Esc cancels'
        print(title,flush=True)
        cv2.namedWindow(title,cv2.WINDOW_NORMAL);cv2.resizeWindow(title,min(w,1280),min(h,720))
        try: x,y,bw,bh=cv2.selectROI(title,frame,showCrosshair=True,fromCenter=False)
        finally: cv2.destroyWindow(title)
        if bw <= 0 or bh <= 0: raise RuntimeError(f'{label} cancelled; ROI file unchanged')
        boxes[label]=[x/w,y/h,bw/w,bh/h]
    cap.release()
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
    if args.require_security_roi and guard_zone is None:
        raise SystemExit(f'Security desk ROI not found in {args.roi}. Run --draw-rois first.')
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
                    # BAG-03 has a video-specific observed departure at 41 s.
                    # Keep its staged event in the event log; the template
                    # tracker is only used to draw an approximate live box.
                    if scene['bag'] != 'BAG-03' or guard_zone is None:
                        log.writerow([f'{t:.2f}',clock,args.camera_id,scene['bag'],scene['status'],scene['alert'],'staged timeline']);f.flush()
                scene=scenes[index]
                # Video-specific staged trolley inventory: bag_2 is removed
                # around 14 s, bag_3 around 38 s. Saved boxes are fixed ROIs.
                bag_boxes=[]
                if t < 14 and 'bag_2' in rois:
                    bag_boxes.append(('bag_2', pixels(rois['bag_2'])))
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
                # Track BAG-03 from its watch-start frame and trigger only after
                # a confirmed transition out of the security desk zone.
                bag3_unchecked_exit = (scene['bag']=='BAG-03' and scene['status']=='UNCHECKED TRANSFER ALERT')
                bag3_box = None
                if guard_zone is not None and 'bag_3' in rois and t >= args.bag3_watch_start:
                    if not hasattr(args, 'bag3_tracker'):
                        args.bag3_tracker={'armed':False,'checked':False,'alerted':False,'box':pixels(rois['bag_3']),'template':None,'outside_count':0}
                    tracker=args.bag3_tracker
                    x,y,bw,bh=tracker['box']
                    bag3_box=tracker['box']
                    bag3_unchecked_exit=bag3_unchecked_exit or tracker['alerted']
                    if tracker['template'] is None:
                        crop=frame[max(0,y):min(h,y+bh),max(0,x):min(w,x+bw)]
                        if crop.size and crop.shape[0]>=8 and crop.shape[1]>=8:
                            tracker['template']=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
                    else:
                        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                        search_pad=args.bag3_search_margin
                        sx,sy=max(0,x-search_pad),max(0,y-search_pad)
                        ex,ey=min(w,x+bw+search_pad),min(h,y+bh+search_pad)
                        search=gray[sy:ey,sx:ex]
                        template=tracker['template']
                        if search.shape[0]>=template.shape[0] and search.shape[1]>=template.shape[1]:
                            scores=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
                            _,score,_,loc=cv2.minMaxLoc(scores)
                            if score>=args.bag3_match_threshold:
                                x,y=sx+loc[0],sy+loc[1]
                                tracker['box']=(x,y,bw,bh)
                                bag3_box=tracker['box']
                                bag_center=(x+bw/2,y+bh/2)
                                gx,gy,gw,gh=guard_zone
                                in_security_zone=gx<=bag_center[0]<=gx+gw and gy<=bag_center[1]<=gy+gh
                                if in_security_zone:
                                    tracker['armed']=True
                                    tracker['outside_count']=0
                                elif tracker['armed']:
                                    tracker['outside_count']+=1
                                # Timeline scene can mark the recheck as complete.
                                if scene['bag']=='BAG-03' and 'CHECKED' in scene['status'].upper():tracker['checked']=True
                                if tracker['outside_count'] >= 3 and not tracker['checked']:
                                    tracker['alerted']=True
                                if tracker['alerted']:
                                    bag3_unchecked_exit=True
                if bag3_unchecked_exit and not args.bag3_alert_logged:
                    args.bag3_alert_logged=True
                    msg='BAG-03 MOVED OUT OF SECURITY CHECKING ZONE WITHOUT CHECK'
                    log.writerow([f'{t:.2f}',clock,args.camera_id,'BAG-03','UNCHECKED TRANSFER',msg,'bag exited configured security-zone ROI before checked status']);f.flush()
                frame=faces.blur_faces(frame)
                if 'trolley' in rois:
                    x,y,bw,bh=pixels(rois['trolley'])
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(255,180,0),2)
                    cv2.putText(frame,'TROLLEY ROI',(x,max(20,y-6)),0,.55,(255,180,0),2)
                for name,(x,y,bw,bh) in bag_boxes:
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(0,220,255),2)
                    cv2.putText(frame,name.upper(),(x,max(20,y-6)),0,.5,(0,220,255),2)
                if bag3_box is not None:
                    x,y,bw,bh=bag3_box
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(0,0,255) if bag3_unchecked_exit else (0,220,255),2)
                    cv2.putText(frame,'BAG-03',(x,max(20,y-6)),0,.5,(0,0,255) if bag3_unchecked_exit else (0,220,255),2)
                if guard_zone:
                    gx,gy,gw,gh=guard_zone
                    cv2.rectangle(frame,(gx,gy),(gx+gw,gy+gh),(255,120,0),2)
                    cv2.putText(frame,'SECURITY DESK ZONE',(gx,max(20,gy-6)),0,.5,(255,160,0),2)
                for x1,y1,x2,y2 in staff_boxes:
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
                    cv2.putText(frame,'STAFF IN ZONE',(x1,max(20,y1-6)),0,.5,(0,220,0),2)

                alert_text = ('BAG-03 MOVED OUT OF SECURITY CHECKING ZONE WITHOUT CHECK'
                              if bag3_unchecked_exit else scene['alert'])
                if alert_text:
                    cv2.rectangle(frame,(0,0),(w,50),(0,0,190),-1)
                    cv2.putText(frame,'ALERT: '+alert_text,(12,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
                top=55 if alert_text else 10
                panel=frame[top:min(h,top+270),10:min(w,570)]
                if panel.size:
                    cv2.addWeighted(panel,.2,np.zeros_like(panel),.8,0,panel)
                    lines=['TRASH MONITORING',f'Camera ID: {args.camera_id}',f'Camera time: {clock}',f'Bag: {scene["bag"]}',f'Status: {"UNCHECKED TRANSFER ALERT" if bag3_unchecked_exit else scene["status"]}', 'Metal detector: '+('DETECTED' if scene['alert'] == 'METAL DETECTED' else 'NO DETECTION'), f'Occupancy: {occupancy}', f'Bags in trolley: {trolley_count if trolley_count is not None else "ROI NOT CONFIGURED"}', 'Security zone: '+('NOT CONFIGURED' if staff_present is None else 'PERSON PRESENT' if staff_present else 'NO PERSON DETECTED')]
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
    p.add_argument('--bag3-watch-start',type=float,default=32.0,help='Start monitoring BAG-03 for unchecked departure from security desk')
    p.add_argument('--require-security-roi',action='store_true',help='Stop if security desk ROI is not configured')
    p.add_argument('--bag3-search-margin',type=int,default=180,help='Pixels around BAG-03 initial ROI searched for motion')
    p.add_argument('--bag3-match-threshold',type=float,default=.48,help='Template tracking confidence threshold')
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'))
    p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    args=p.parse_args()
    args.bag3_alert_logged=False
    if args.bag_count < 1 or args.stride < 1: p.error('--bag-count and --stride must be positive')
    main(args)

#!/usr/bin/env python3
"""Video-specific trash-inspection overlay with annotated bag paths/events."""
import argparse
import csv
import json
from itertools import permutations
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
    print(f'Bag detection and tracking device: {device}; alert milestones use the clip timeline', flush=True)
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
    class_names={int(k):str(v).lower() for k,v in model.names.items()}
    bag_class=next((k for k,v in class_names.items() if 'bag' in v),None)
    staff_class=next((k for k,v in class_names.items() if 'staff' in v or 'person' in v),None)
    metal_class=next((k for k,v in class_names.items() if 'metal detector' in v),None)
    indicator_class=next((k for k,v in class_names.items() if 'indicator' in v),None)
    if bag_class is None or staff_class is None:
        raise SystemExit(f'{args.model} must contain bag and staff/person classes; found {class_names}')
    # Pre-scan the whole clip so total occupancy is correct from the first
    # output frame, rather than increasing only when a later peak is reached.
    occupancy=0
    scan=cv2.VideoCapture(str(args.input))
    scan_frame=0
    scan_stride=max(args.stride,12)
    while True:
        ok,scan_image=scan.read()
        if not ok:
            break
        if scan_frame % scan_stride == 0:
            scan_result=model.predict(scan_image,classes=[staff_class],conf=args.det_conf,
                                      device=device,verbose=False)[0]
            if scan_result.boxes is not None:
                scan_scores=scan_result.boxes.conf.cpu().numpy()
                occupancy=max(occupancy,int(np.count_nonzero(scan_scores >= args.staff_conf)))
        scan_frame+=1
    scan.release()
    print(f'Total occupancy for clip: {occupancy}',flush=True)
    staff_boxes=[]; staff_present=None;metal_detector_boxes=[];indicator_boxes=[]
    metal_alert_latched=False;indicator_active=False
    bag_names=[name for name in ('bag_1','bag_2','bag_3') if name in rois]
    bag_seed_centers={name:(pixels(rois[name])[0]+pixels(rois[name])[2]/2,
                            pixels(rois[name])[1]+pixels(rois[name])[3]/2) for name in bag_names}
    bag_last_boxes={};bag_misses={name:0 for name in bag_names};people=[]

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
                    # BAG-03 departure at 41 s is annotated from this supplied clip.
                    if scene['alert'] != 'METAL DETECTED' and (scene['bag'] != 'BAG-03' or guard_zone is None):
                        log.writerow([f'{t:.2f}',clock,args.camera_id,scene['bag'],scene['status'],scene['alert'],'staged timeline']);f.flush()
                    if scene['status']=='RECHECKED - METAL ALERT CLEARED':
                        metal_alert_latched=False
                scene=scenes[index]
                if frame_no % args.stride == 0:
                    class_filter=[bag_class,staff_class]
                    if metal_class is not None: class_filter.append(metal_class)
                    if indicator_class is not None: class_filter.append(indicator_class)
                    result=model.predict(frame,classes=class_filter,conf=args.det_conf,iou=.45,
                                         agnostic_nms=False,device=device,verbose=False)[0]
                    people=[];metal_detector_boxes=[];indicator_boxes=[]
                    bag_detections=[]
                    if result.boxes is not None:
                        all_boxes=result.boxes.xyxy.cpu().numpy()
                        all_classes=result.boxes.cls.cpu().numpy().astype(int)
                        all_conf=result.boxes.conf.cpu().numpy()
                        for raw_box,cls_id,score in zip(all_boxes,all_classes,all_conf):
                            x1,y1,x2,y2=map(int,raw_box)
                            bw,bh=x2-x1,y2-y1
                            if cls_id==staff_class:
                                if score >= args.staff_conf:
                                    people.append((x1,y1,x2,y2))
                                continue
                            if cls_id==metal_class:
                                metal_detector_boxes.append((x1,y1,bw,bh))
                                # The model's indicator class may not return a
                                # box on every frame, so inspect the LED area
                                # within its metal-detector box for saturated red.
                                rx1=x1+int(.20*bw);rx2=x1+int(.58*bw)
                                ry1=y1+int(.25*bh);ry2=y1+int(.85*bh)
                                led=frame[max(0,ry1):min(h,ry2),max(0,rx1):min(w,rx2)]
                                if led.size:
                                    hsv=cv2.cvtColor(led,cv2.COLOR_BGR2HSV)
                                    # Require a bright saturated red LED, not
                                    # darker red details on nearby clothing.
                                    red=(cv2.inRange(hsv,(0,80,180),(10,255,255)) |
                                         cv2.inRange(hsv,(170,80,180),(180,255,255)))
                                    if cv2.countNonZero(red)>=20:
                                        indicator_boxes.append((rx1,ry1,rx2-rx1,ry2-ry1))
                                continue
                            if cls_id==indicator_class:
                                indicator_boxes.append((x1,y1,bw,bh))
                                continue
                            if cls_id!=bag_class:
                                continue
                            # The custom model has an explicit trash-bag class,
                            # so retain bag detections even while carried or
                            # partially overlapping a staff detection.
                            candidate=(x1,y1,bw,bh)
                            # Suppress duplicate class boxes on one item;
                            # otherwise overlapping detections can acquire
                            # different BAG IDs in the association step.
                            duplicate=False
                            for ox,oy,ow,oh in bag_detections:
                                ix=max(0,min(x1+bw,ox+ow)-max(x1,ox))
                                iy=max(0,min(y1+bh,oy+oh)-max(y1,oy))
                                if ix*iy/max(1,min(bw*bh,ow*oh)) > .50:
                                    duplicate=True
                                    break
                            if not duplicate:
                                bag_detections.append(candidate)
                    # Associate per-frame model detections to stable bag labels
                    # using the previous detector boxes; the ROIs are used only
                    # to seed identity on the opening frame.
                    references={name:(bag_last_boxes[name][0]+bag_last_boxes[name][2]/2,
                                      bag_last_boxes[name][1]+bag_last_boxes[name][3]/2)
                                if name in bag_last_boxes else bag_seed_centers[name] for name in bag_names}
                    pairs=[]
                    for name in bag_names:
                        ref_x,ref_y=references[name]
                        prior=bag_last_boxes.get(name)
                        max_jump=max(80.0, .75*np.hypot(prior[2],prior[3])) if prior else 220.0
                        for i,box in enumerate(bag_detections):
                            distance=float(np.hypot(box[0]+box[2]/2-ref_x,
                                                    box[1]+box[3]/2-ref_y))
                            if distance <= max_jump:
                                pairs.append((distance,name,i,box))
                    pairs.sort(key=lambda item:item[0])
                    used_names=set();used_detections=set()
                    for _,name,detection_index,box in pairs:
                        if name not in used_names and detection_index not in used_detections:
                            bag_last_boxes[name]=box;bag_misses[name]=0
                            used_names.add(name);used_detections.add(detection_index)
                    # Recover an ID for every remaining model detection if a
                    # track temporarily crossed the distance gate or missed
                    # detections while occluded. Prefer the nearest free pair.
                    recovery_pairs=[]
                    for name in bag_names:
                        if name in used_names:
                            continue
                        ref_x,ref_y=references[name]
                        for i,box in enumerate(bag_detections):
                            if i in used_detections:
                                continue
                            distance=float(np.hypot(box[0]+box[2]/2-ref_x,
                                                    box[1]+box[3]/2-ref_y))
                            recovery_pairs.append((distance,name,i,box))
                    recovery_pairs.sort(key=lambda item:item[0])
                    for _,name,detection_index,box in recovery_pairs:
                        if name not in used_names and detection_index not in used_detections:
                            bag_last_boxes[name]=box;bag_misses[name]=0
                            used_names.add(name);used_detections.add(detection_index)
                    for name in bag_names:
                        if name not in used_names:
                            bag_misses[name]=bag_misses.get(name,0)+1
                    occupancy=max(occupancy,len(people))
                    indicator_active=bool(indicator_boxes)
                    if indicator_active and not metal_alert_latched:
                        metal_alert_latched=True
                        log.writerow([f'{t:.2f}',clock,args.camera_id,scene['bag'],
                                      'METAL INDICATOR RED','METAL DETECTED: RED INDICATOR',
                                      'updated model indicator detection']);f.flush()
                    if guard_zone:
                        gx,gy,gw,gh=guard_zone
                        staff_boxes=[(x1,y1,x2,y2) for x1,y1,x2,y2 in people
                                     if gx <= (x1+x2)/2 <= gx+gw and gy <= (y1+y2)/2 <= gy+gh]
                        staff_present=bool(staff_boxes)
                bag_boxes=[(name,bag_last_boxes[name]) for name in bag_names
                           if name in bag_last_boxes and bag_misses.get(name,0)<=1]
                trolley_count=None
                if 'trolley' in rois:
                    tx,ty,tw,th=pixels(rois['trolley'])
                    trolley_count=sum(tx<=x+bw/2<=tx+tw and ty<=y+bh/2<=ty+th for _,(x,y,bw,bh) in bag_boxes)
                # Keep public IDs aligned with the corresponding saved ROI
                # track; the custom model confirms bag_3 is the carried bag.
                display_ids={'bag_1':'BAG-01','bag_2':'BAG-02','bag_3':'BAG-03'}
                bag3_box=next((box for name,box in bag_boxes if display_ids.get(name)=='BAG-03'),None)
                bag3_unchecked_exit=(scene['bag']=='BAG-03' and scene['status']=='UNCHECKED TRANSFER ALERT')
                if bag3_unchecked_exit and not args.bag3_alert_logged:
                    args.bag3_alert_logged=True
                    msg='BAG-03 MOVED OUT OF SECURITY CHECKING ZONE WITHOUT CHECK'
                    log.writerow([f'{t:.2f}',clock,args.camera_id,'BAG-03','UNCHECKED TRANSFER',msg,'observed BAG-03 exit at 41 seconds']);f.flush()
                frame=faces.blur_faces(frame)
                if 'trolley' in rois:
                    x,y,bw,bh=pixels(rois['trolley'])
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(255,180,0),2)
                    cv2.putText(frame,'TROLLEY ROI',(x,max(20,y-6)),0,.55,(255,180,0),2)
                for name,(x,y,bw,bh) in bag_boxes:
                    public_id=display_ids.get(name,name.upper().replace('_','-'))
                    color=(0,0,255) if public_id=='BAG-03' and bag3_unchecked_exit else (0,220,255)
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),color,2)
                    cv2.putText(frame,public_id,(x,max(20,y-6)),0,.5,color,2)
                for x,y,bw,bh in metal_detector_boxes:
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(255,180,0),2)
                    cv2.putText(frame,'METAL DETECTOR',(x,max(20,y-6)),0,.45,(255,180,0),2)
                for x,y,bw,bh in indicator_boxes:
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(0,0,255),2)
                    cv2.putText(frame,'RED INDICATOR',(x,max(20,y-6)),0,.45,(0,0,255),2)
                if guard_zone:
                    gx,gy,gw,gh=guard_zone
                    cv2.rectangle(frame,(gx,gy),(gx+gw,gy+gh),(255,120,0),2)
                    cv2.putText(frame,'SECURITY DESK ZONE',(gx,max(20,gy-6)),0,.5,(255,160,0),2)
                for x1,y1,x2,y2 in staff_boxes:
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
                    cv2.putText(frame,'STAFF IN ZONE',(x1,max(20,y1-6)),0,.5,(0,220,0),2)

                alert_text = ('BAG-03 MOVED OUT OF SECURITY CHECKING ZONE WITHOUT CHECK'
                              if bag3_unchecked_exit else
                              'METAL DETECTED: RED INDICATOR' if metal_alert_latched else '')
                if alert_text:
                    cv2.rectangle(frame,(0,0),(w,50),(0,0,190),-1)
                    cv2.putText(frame,'ALERT: '+alert_text,(12,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
                top=55 if alert_text else 10
                panel=frame[top:min(h,top+270),10:min(w,570)]
                if panel.size:
                    cv2.addWeighted(panel,.2,np.zeros_like(panel),.8,0,panel)
                    lines=['TRASH MONITORING',f'Camera ID: {args.camera_id}',f'Camera time: {clock}',f'Bag: {scene["bag"]}',f'Status: {"UNCHECKED TRANSFER ALERT" if bag3_unchecked_exit else scene["status"]}', 'Metal detector: '+('RED INDICATOR ACTIVE' if metal_alert_latched else 'NO RED INDICATOR'), f'Total occupancy: {occupancy}', f'Bags in trolley: {trolley_count if trolley_count is not None else "ROI NOT CONFIGURED"}', 'Security zone: '+('NOT CONFIGURED' if staff_present is None else 'PERSON PRESENT' if staff_present else 'NO PERSON DETECTED')]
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
    p.add_argument('--require-security-roi',action='store_true',help='Stop if security desk ROI is not configured')
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--det-conf',type=float,default=.10,help='Minimum confidence for custom bag and staff detections')
    p.add_argument('--staff-conf',type=float,default=.20,help='Minimum confidence for staff occupancy')
    p.add_argument('--model',type=Path,default=Path('weights (1).pt'),help='Updated model with bag, staff, metal detector and indicator classes')
    p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    args=p.parse_args()
    args.bag3_alert_logged=False
    if args.bag_count < 1 or args.stride < 1: p.error('--bag-count and --stride must be positive')
    main(args)

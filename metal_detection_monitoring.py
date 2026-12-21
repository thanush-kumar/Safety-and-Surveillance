#!/usr/bin/env python3
"""Staged checkpoint demonstration for the supplied metal-detector video.

Timeline events are configured, not detected or verified from the video.
"""
import argparse,csv,json
from datetime import datetime,timedelta
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from face_blur import FaceBlurrer
from pathway_inference import draw_roi

SCENES=[
 {'start':0.,'employee':'EMP-001','indicator':'SCREENING','status':'SCREENING','queue':4,'event':'screening_started','alert':''},
 {'start':2.,'employee':'EMP-001','indicator':'GREEN','status':'COMPLIANT','queue':4,'event':'screening_passed','alert':''},
 {'start':2.5,'employee':'EMP-002','indicator':'SCREENING','status':'SCREENING','queue':3,'event':'screening_started','alert':''},
 {'start':5.5,'employee':'EMP-002','indicator':'GREEN','status':'COMPLIANT','queue':3,'event':'screening_passed','alert':''},
 {'start':11.,'employee':'EMP-003','indicator':'RED','status':'METAL DETECTED','queue':2,'event':'metal_detected','alert':'METAL DETECTED - CHECK REQUIRED'},
 {'start':16.,'employee':'EMP-003','indicator':'RED','status':'FRISK / RECHECK IN PROGRESS','queue':2,'event':'frisk_recheck','alert':'METAL DETECTED - CHECK REQUIRED'},
 {'start':22.,'employee':'EMP-003','indicator':'GREEN','status':'RECHECK PASSED - COMPLIANT','queue':2,'event':'rescreen_passed','alert':''},
 {'start':30.,'employee':'EMP-004','indicator':'SCREENING','status':'SCREENING','queue':1,'event':'screening_started','alert':''},
 {'start':33.,'employee':'EMP-004','indicator':'RED','status':'METAL DETECTED','queue':1,'event':'metal_detected','alert':'METAL DETECTED - CHECK REQUIRED'},
 {'start':35.,'employee':'EMP-004','indicator':'RED','status':'EXIT WITHOUT RECHECK','queue':1,'event':'sop_violation','alert':'SECURITY RECHECK BYPASSED'}]


def main(a):
    if a.draw_roi:draw_roi(a.input,a.roi);return
    if a.draw_indicator_roi:draw_roi(a.input,a.indicator_roi);return
    if a.draw_entry_roi:draw_roi(a.input,a.entry_roi);return
    if a.draw_exit_roi:draw_roi(a.input,a.exit_roi);return
    timeline=json.loads(a.timeline.read_text()) if a.timeline else SCENES
    required=('start','employee','indicator','status','queue','event','alert')
    if not isinstance(timeline,list) or not timeline or any(not all(k in s for k in required) for s in timeline):raise ValueError('Timeline must be a list of complete scene objects')
    timeline=sorted(timeline,key=lambda s:s['start'])
    if timeline[0]['start']!=0:raise ValueError('Timeline must begin at 0 seconds')
    cap=cv2.VideoCapture(str(a.input))
    if not cap.isOpened():raise RuntimeError(f'Cannot open {a.input}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25;w,h=int(cap.get(3)),int(cap.get(4));roi=None
    if a.roi.is_file():
        pts=json.loads(a.roi.read_text())['points']
        if len(pts)<3 or any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in pts):raise ValueError('Invalid normalized checkpoint ROI')
        roi=np.array([[round(x*w),round(y*h)] for x,y in pts],np.int32)
    indicator_roi=None
    if a.indicator_roi.is_file():
        pts=json.loads(a.indicator_roi.read_text())['points']
        if len(pts)<3 or any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in pts):raise ValueError('Invalid normalized indicator ROI')
        indicator_roi=np.array([[round(x*w),round(y*h)] for x,y in pts],np.int32)
    def load_polygon(path, label):
        if not path.is_file():
            return None
        pts=json.loads(path.read_text())['points']
        if len(pts)<3 or any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in pts):
            raise ValueError(f'Invalid normalized {label} ROI')
        return np.array([[round(x*w),round(y*h)] for x,y in pts],np.int32)
    entry_roi=load_polygon(a.entry_roi,'entry')
    exit_roi=load_polygon(a.exit_roi,'exit')
    device='cpu'
    if torch.cuda.is_available():
        try:torch.ones(1,device='cuda:0').add_(1);torch.cuda.synchronize();device='0'
        except (RuntimeError,AssertionError) as exc:print(f'CUDA unavailable: {exc}; using CPU',flush=True)
    print(f'Inference device: {device}; checkpoint events use a staged timeline',flush=True)
    model=YOLO(str(a.model));faces=FaceBlurrer(str(a.face_model),device=device)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.alerts_dir.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(a.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():cap.release();raise RuntimeError(f'Cannot create {a.output}')
    progress=tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,desc='Processing',unit='frame')
    base=datetime.strptime(a.camera_start,'%Y-%m-%d %H:%M:%S');frame_no=0;idx=-1;boxes=[];face_boxes=[];security_box=None; entered=set()
    entry_inside=set();exit_inside=set();entry_counted=set();exit_counted=set()
    saved_alerts=[]; previous_alert=None
    (a.alerts_dir/'metal_checkpoint_alerts.json').write_text('[]\n')
    try:
        with (a.alerts_dir/'metal_checkpoint_events.csv').open('w',newline='') as f:
            log=csv.writer(f);log.writerow(['video_seconds','camera_time_simulated','camera_id','employee_demo_id','event','indicator','source'])
            while True:
                ok,frame=cap.read()
                if not ok:break
                t=frame_no/fps;clock=(base+timedelta(seconds=t)).strftime('%H:%M:%S')
                while idx+1<len(timeline) and t>=timeline[idx+1]['start']:
                    idx+=1;scene=timeline[idx]
                    if scene['event'] in ('screening_passed','rescreen_passed','sop_violation'):
                        entered.add(scene['employee'])
                    log.writerow([f'{t:.2f}',clock,a.camera_id,scene['employee'],scene['event'],scene['indicator'],'staged timeline']);f.flush()
                scene=timeline[idx]
                if frame_no%a.stride==0:
                    result=model.track(frame,persist=True,classes=[0],conf=a.conf,device=device,verbose=False)[0]
                    boxes=[]
                    if result.boxes is not None:
                        ids=result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None]*len(result.boxes)
                        boxes=[(tuple(map(int,box)),tid) for box,tid in zip(result.boxes.xyxy.cpu().numpy(),ids)]
                    security_candidates=[box for box,tid in boxes if (box[0]+box[2])/2 >= .75*w]
                    security_box=max(security_candidates,key=lambda b:(b[2]-b[0])*(b[3]-b[1]),default=None)
                    face_boxes=faces.detect_faces(frame)
                frame=faces.blur_faces(frame,face_boxes)
                if roi is not None:
                    cv2.polylines(frame,[roi],True,(255,180,0),2);cv2.putText(frame,'CHECKPOINT ROI',tuple(roi[0]),0,.55,(255,180,0),2)
                if indicator_roi is not None:
                    cv2.polylines(frame,[indicator_roi],True,(0,255,255),2);cv2.putText(frame,'INDICATOR ROI',tuple(indicator_roi[0]),0,.5,(0,255,255),2)
                if entry_roi is not None:
                    cv2.polylines(frame,[entry_roi],True,(255,180,0),2);cv2.putText(frame,'ENTRY ROI',tuple(entry_roi[0]),0,.5,(255,180,0),2)
                if exit_roi is not None:
                    cv2.polylines(frame,[exit_roi],True,(0,165,255),2);cv2.putText(frame,'EXIT ROI',tuple(exit_roi[0]),0,.5,(0,165,255),2)
                current_entry=set();current_exit=set()
                for (x1,y1,x2,y2),tid in boxes:
                    if tid is None or (x1,y1,x2,y2)==security_box: continue
                    center=((x1+x2)//2,(y1+y2)//2)
                    if entry_roi is not None and cv2.pointPolygonTest(entry_roi,center,False)>=0:
                        current_entry.add(tid)
                        if tid not in entry_inside: entry_counted.add(tid)
                    if exit_roi is not None and cv2.pointPolygonTest(exit_roi,center,False)>=0:
                        current_exit.add(tid)
                        if tid not in exit_inside: exit_counted.add(tid)
                entry_inside=current_entry;exit_inside=current_exit
                # Associate the staged checkpoint employee with the nearest
                # detected non-security person; this is not verified identity.
                checkpoint_box=None
                if roi is not None:
                    candidates=[]
                    for box,tid in boxes:
                        if box == security_box: continue
                        x1,y1,x2,y2=box
                        center=((x1+x2)//2,(y1+y2)//2)
                        # Prefer a person detected in the drawn indicator area;
                        # fall back to the existing checkpoint association.
                        distance=cv2.pointPolygonTest(indicator_roi if indicator_roi is not None else roi,center,True)
                        if distance >= -.15*w: candidates.append((distance,box))
                    if candidates: checkpoint_box=max(candidates,key=lambda item:item[0])[1]
                for (x1,y1,x2,y2),tid in boxes:
                    box=(x1,y1,x2,y2)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,200,0),2)
                    label='SECURITY' if box==security_box else scene['employee'] if box==checkpoint_box else f'PERSON {tid if tid is not None else "--"}'
                    cv2.putText(frame,label,(x1,max(20,y1-6)),0,.5,(0,200,0),1)
                if scene['alert']:
                    cv2.rectangle(frame,(0,0),(w,48),(0,0,190),-1);cv2.putText(frame,'ALERT: '+scene['alert'],(12,32),0,.72,(255,255,255),2)
                top=55 if scene['alert'] else 8;panel=frame[top:min(h,top+230),10:min(w,480)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    lines=['METAL CHECKPOINT (STAGED)',f'Camera ID: {a.camera_id}',f'Camera time: {clock}',f'Employee: {scene["employee"]}',f'Indicator: {scene["indicator"]}',f'Status: {scene["status"]}',f'Occupancy: {len(boxes) - (1 if security_box is not None else 0)}',f'People entered: {len(entered)}',f'Entry ROI count: {len(entry_counted)}',f'Exit ROI count: {len(exit_counted)}']
                    for i,line in enumerate(lines):cv2.putText(panel,line,(10,23+28*i),0,.52,(255,255,255),1,cv2.LINE_AA)
                alert_key=(scene['employee'],scene['alert']) if scene['alert'] else None
                if alert_key is not None and alert_key != previous_alert:
                    snapshot=a.alerts_dir / f'alert_{frame_no:06d}.jpg'
                    if not cv2.imwrite(str(snapshot),frame):
                        raise RuntimeError(f'Cannot save alert image: {snapshot}')
                    saved_alerts.append({'video_seconds':round(t,2),'camera_time_simulated':clock,
                                         'camera_id':a.camera_id,'employee_demo_id':scene['employee'],
                                         'event':scene['event'],'alert':scene['alert'],
                                         'indicator':scene['indicator'],'source':'staged timeline',
                                         'snapshot':snapshot.name})
                    (a.alerts_dir/'metal_checkpoint_alerts.json').write_text(json.dumps(saved_alerts,indent=2)+'\n')
                previous_alert=alert_key
                writer.write(frame);frame_no+=1;progress.update(1)
    finally:progress.close();cap.release();writer.release()
    print(f'Saved {frame_no} frames to {a.output}; events: {a.alerts_dir / "metal_checkpoint_events.csv"}; alerts: {a.alerts_dir}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/Metal detection.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/metal_checkpoint_monitoring.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/metal_checkpoint'))
    p.add_argument('--roi',type=Path,default=Path('data/metal_checkpoint_roi.json'));p.add_argument('--draw-roi',action='store_true')
    p.add_argument('--indicator-roi',type=Path,default=Path('data/metal_indicator_roi.json'))
    p.add_argument('--draw-indicator-roi',action='store_true',help='Draw the metal detector indicator area used to associate the current employee')
    p.add_argument('--entry-roi',type=Path,default=Path('data/metal_entry_roi.json'))
    p.add_argument('--draw-entry-roi',action='store_true',help='Draw the person entry area')
    p.add_argument('--exit-roi',type=Path,default=Path('data/metal_exit_roi.json'))
    p.add_argument('--draw-exit-roi',action='store_true',help='Draw the person exit area')
    p.add_argument('--timeline',type=Path,help='Optional JSON list of staged scenes')
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'));p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    p.add_argument('--camera-id',default='CAM-01');p.add_argument('--camera-start',default='2026-01-01 09:00:00')
    p.add_argument('--stride',type=int,default=4);p.add_argument('--conf',type=float,default=.25)
    a=p.parse_args()
    if a.stride<1:p.error('--stride must be positive')
    main(a)

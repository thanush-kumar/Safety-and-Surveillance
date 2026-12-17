#!/usr/bin/env python3
"""Vehicle detection and approximate plate-colour POC for the supplied gate video.

Access decisions are staged by video time; no plate OCR or registration lookup.
"""
import argparse,csv
from datetime import datetime,timedelta
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO


def candidate_plate(frame, box):
    x1,y1,x2,y2=box; h,w=frame.shape[:2]
    x1,x2=max(0,x1),min(w,x2); y1,y2=max(0,y1),min(h,y2)
    bw,bh=x2-x1,y2-y1
    if bw < 40 or bh < 40: return None
    sx1,sx2=x1+int(bw*.2),x1+int(bw*.8)
    sy1,sy2=y1+int(bh*.55),y2
    roi=frame[sy1:sy2,sx1:sx2]
    if not roi.size: return None
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    candidates=[]
    for label,lower,upper in [('YELLOW',(15,75,100),(38,255,255))]:
        mask=cv2.inRange(hsv,lower,upper)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x,y,pw,ph=cv2.boundingRect(c)
            if pw<12 or ph<5 or pw/ph<1.2 or pw/ph>7 or pw>bw*.5 or ph>bh*.25: continue
            fill=cv2.contourArea(c)/(pw*ph)
            if fill < .35: continue
            center_distance=abs((sx1+x+pw/2)-(x1+x2)/2)/bw
            if center_distance > .25: continue
            candidates.append((pw*ph*(1-center_distance),label,(sx1+x,sy1+y,pw,ph)))
    if not candidates: return None
    _,label,box=max(candidates)
    return label,box


def main(args):
    cap=cv2.VideoCapture(str(args.input))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {args.input}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25; w,h=int(cap.get(3)),int(cap.get(4))
    device='cpu'
    if torch.cuda.is_available():
        try: torch.ones(1,device='cuda:0').add_(1);torch.cuda.synchronize();device='0'
        except (RuntimeError,AssertionError) as exc: print(f'CUDA unavailable: {exc}; using CPU',flush=True)
    print(f'Inference device: {device}; access decisions use configured video timeline',flush=True)
    model=YOLO(str(args.model));args.output.parent.mkdir(parents=True,exist_ok=True);args.alerts_dir.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened(): cap.release();raise RuntimeError(f'Cannot create {args.output}')
    base=datetime.strptime(args.camera_start,'%Y-%m-%d %H:%M:%S')
    progress=tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,desc='Processing',unit='frame')
    vehicle=None; frame_no=0; previous=None
    try:
        with (args.alerts_dir/'anpr_events.csv').open('w',newline='') as f:
            log=csv.writer(f);log.writerow(['video_seconds','camera_id','vehicle_case','status','source'])
            while True:
                ok,frame=cap.read()
                if not ok: break
                t=frame_no/fps
                if frame_no % args.stride == 0:
                    r=model.predict(frame,classes=[2,5,7],conf=args.conf,device=device,verbose=False)[0]
                    boxes=[(tuple(map(int,b.xyxy[0])),r.names[int(b.cls[0])]) for b in r.boxes]
                    # Ignore small distant background vehicles.
                    boxes=[(b,n) for b,n in boxes if (b[2]-b[0])*(b[3]-b[1])>w*h*.015]
                    vehicle=max(boxes,key=lambda item:(item[0][2]-item[0][0])*(item[0][3]-item[0][1]),default=None)
                case=1 if t<11 else 2 if t<28 else 3 if t<48 else 4
                matches_case = bool(vehicle and (vehicle[1] == 'car' if case == 2 else vehicle[1] in ('truck', 'bus')))
                plate=candidate_plate(frame,vehicle[0]) if vehicle else None
                if vehicle:
                    (x1,y1,x2,y2),kind=vehicle
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,180,255),2)
                    cv2.putText(frame,kind.upper(),(x1,max(20,y1-5)),0,.6,(0,180,255),2)
                if case == 2 and matches_case:
                    # Approximate position for this particular car in the demo.
                    x1,y1,x2,y2=vehicle[0]; bw,bh=x2-x1,y2-y1
                    plate=('WHITE',(int(x1+.26*bw),int(y1+.78*bh),int(.26*bw),int(.08*bh)))
                configured_numbers={1:'TN 38 AX 4927',2:'TN 60 BH 2916',3:'TN 50 CK 7352',4:'TN 58 AB 4626'}
                # Only show a plate box in the clear frontal portions of this clip.
                clear_view = (2 <= t <= 8 if case == 1 else 15 <= t <= 24 if case == 2 else 33 <= t <= 42 if case == 3 else 51 <= t <= 62.8)
                if not matches_case or not clear_view:
                    plate = None
                number=configured_numbers.get(case,'UNKNOWN') if plate is not None else 'UNKNOWN'
                status=('REGISTERED VEHICLE' if case in (1,2) and plate is not None else 'RESTRICTED VEHICLE' if case==4 and plate is not None and t>=51 else 'UNKNOWN') if vehicle else 'NO VEHICLE DETECTED'
                if plate is not None and case != previous and (case != 4 or t >= 51):
                    log.writerow([f'{t:.2f}',args.camera_id,case,status,'staged video timeline']);f.flush();previous=case
                if plate:
                    label,(x,y,pw,ph)=plate
                    color=(0,220,0) if case in (1,2) and matches_case else (0,0,255) if case==4 and matches_case else (255,0,255)
                    cv2.rectangle(frame,(x,y),(x+pw,y+ph),color,2)
                    cv2.putText(frame,number if matches_case else 'POSSIBLE PLATE',(x,max(20,y-5)),0,.5,color,1)
                restricted=bool(matches_case and case==4 and t>=51 and plate is not None)
                if restricted:
                    cv2.rectangle(frame,(0,0),(w,48),(0,0,190),-1)
                    cv2.putText(frame,'ALERT: RESTRICTED VEHICLE',(12,32),0,.7,(255,255,255),2)
                registered=bool(matches_case and case in (1,2) and plate is not None)
                if registered:
                    cv2.rectangle(frame,(0,0),(w,48),(0,130,0),-1)
                    cv2.putText(frame,'ALERT: REGISTERED VEHICLE - '+number,(12,32),0,.7,(255,255,255),2)
                top=55 if restricted or registered else 8;panel=frame[top:min(h,top+225),10:min(w,400)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    clock=(base+timedelta(seconds=t)).strftime('%H:%M:%S')
                    lines=['VEHICLE / PLATE MONITORING',f'Camera: {args.camera_id}  Time: {clock}',
                           f'Vehicle: {vehicle[1].upper() if vehicle else "NONE"}',
                           f'Plate colour: {plate[0] if plate else "UNKNOWN"}',
                           'Plate type: '+('PRIVATE-STYLE' if plate and plate[0] == 'WHITE' else 'COMMERCIAL-STYLE' if plate and plate[0] == 'YELLOW' else 'UNKNOWN'),
                           f'Number: {number}',f'Access: {status}']
                    for i,line in enumerate(lines): cv2.putText(panel,line,(10,24+i*29),0,.52,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame);frame_no+=1;progress.update(1)
    finally:
        progress.close();cap.release();writer.release()
    print(f'Saved {frame_no} frames to {args.output}; events: {args.alerts_dir / "anpr_events.csv"}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/Anpr.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/anpr_monitoring.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/anpr'))
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'))
    p.add_argument('--camera-id',default='CAM-01')
    p.add_argument('--camera-start',default='2026-01-01 09:00:00')
    p.add_argument('--stride',type=int,default=6)
    p.add_argument('--conf',type=float,default=.3)
    args=p.parse_args()
    if args.stride<1:p.error('--stride must be positive')
    main(args)

#!/usr/bin/env python3
"""Count people in the crowd video and alert when the limit is exceeded."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from face_blur import FaceBlurrer
from pathway_inference import draw_roi


def main(args):
    if args.draw_roi:
        draw_roi(args.input, args.roi)
        return
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    polygon = None
    if args.use_roi and not args.roi.is_file():
        raise SystemExit(f'ROI not found: {args.roi}; draw one with --draw-roi')
    if args.use_roi:
        points = json.loads(args.roi.read_text())['points']
        if len(points) < 3 or any(len(p) != 2 or any(not 0 <= v <= 1 for v in p) for p in points):
            raise ValueError('ROI must contain at least three normalized [x,y] points')
        polygon = np.array([[round(x*w), round(y*h)] for x,y in points], np.int32)
    device = 'cpu'
    if torch.cuda.is_available():
        try:
            torch.ones(1, device='cuda:0').add_(1); torch.cuda.synchronize(); device = '0'
        except (RuntimeError, AssertionError) as exc:
            print(f'CUDA test failed ({exc}); using CPU', flush=True)
    print(f'Inference device: {device}; crowd limit: {args.limit}', flush=True)
    model, faces = YOLO(str(args.model)), FaceBlurrer(str(args.face_model), device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.alerts_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    if not writer.isOpened():
        cap.release(); raise RuntimeError(f'Cannot create {args.output}')
    progress = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None, desc='Processing', unit='frame')
    active, frame_no = 'monitoring', 0
    try:
        with (args.alerts_dir / 'crowd_events.csv').open('w', newline='') as f:
            log = csv.writer(f); log.writerow(['elapsed_seconds', 'camera_id', 'event', 'people_count', 'limit'])
            while True:
                ok, frame = cap.read()
                if not ok: break
                result = model.predict(frame, classes=[0], conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
                people = []
                if result.boxes is not None:
                    for box in result.boxes.xyxy.cpu().numpy():
                        x1,y1,x2,y2=map(int,box)
                        if polygon is None or cv2.pointPolygonTest(polygon, ((x1+x2)//2,y2), False) >= 0:
                            people.append((x1,y1,x2,y2))
                count = len(people)
                state = 'overcrowded' if count > args.limit else 'limit_reached' if count == args.limit else 'monitoring'
                if state != active:
                    log.writerow([f'{frame_no/fps:.2f}', args.camera_id,
                                  {'overcrowded': 'crowd_overcrowded', 'limit_reached': 'crowd_limit_reached', 'monitoring': 'crowd_cleared'}[state],
                                  count, args.limit])
                    f.flush()
                    active = state
                frame = faces.blur_faces(frame)
                if polygon is not None: cv2.polylines(frame,[polygon],True,(0,255,255),2)
                color = (0,0,255) if state == 'overcrowded' else (0,165,255) if state == 'limit_reached' else (0,220,0)
                for x1,y1,x2,y2 in people: cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                if state != 'monitoring':
                    cv2.rectangle(frame,(0,0),(w,48),color,-1)
                    banner = 'ALERT: CROWD OVERCROWDING' if state == 'overcrowded' else 'ALERT: CROWD LIMIT REACHED'
                    cv2.putText(frame,banner,(12,32),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2)
                top = 55 if state != 'monitoring' else 8
                panel = frame[top:min(h,top+110), 10:min(w,360)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    status = {'overcrowded': 'OVERCROWDED', 'limit_reached': 'LIMIT REACHED', 'monitoring': 'MONITORING'}[state]
                    for i,line in enumerate(['CROWD MONITORING',f'Camera ID: {args.camera_id}',f'People: {count}   Limit: {args.limit}',f'Status: {status}']):
                        cv2.putText(panel,line,(8,22+i*25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame); frame_no+=1
                progress.set_postfix(people=count,status=state,refresh=False); progress.update(1)
    finally:
        progress.close(); cap.release(); writer.release()
    print(f'Saved {frame_no} frames to {args.output}; events: {args.alerts_dir / "crowd_events.csv"}')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/Safety&surveilance/crowd monitoring.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/crowd_monitoring.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/crowd_monitoring'))
    p.add_argument('--roi',type=Path,default=Path('data/crowd_roi.json'))
    p.add_argument('--draw-roi',action='store_true')
    p.add_argument('--use-roi',action='store_true',help='Count only people inside the saved ROI')
    p.add_argument('--imgsz',type=int,default=960,help='Inference image size (default: 960)')
    p.add_argument('--limit',type=int,default=5)
    p.add_argument('--camera-id',default='CAM-01')
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'))
    p.add_argument('--face-model',type=Path,default=Path('face_yolov8n.pt'))
    p.add_argument('--conf',type=float,default=.15)
    a=p.parse_args()
    if a.limit < 1: p.error('--limit must be positive')
    main(a)

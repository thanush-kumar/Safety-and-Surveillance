#!/usr/bin/env python3
"""Fixed-camera pathway obstruction inference using a user-drawn polygon.

The model learns the initial scene as background. Objects already present during
the learning period, occlusion, camera movement, and lighting changes can cause
misses or false alarms. Review output and tune thresholds before deployment.
"""
import argparse
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from face_blur import FaceBlurrer
from pathway_inference import draw_roi


def select_device(requested):
    if requested == 'auto':
        return '0' if torch.cuda.is_available() else 'cpu'
    if requested != 'cpu':
        index = int(requested)
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f'NVIDIA GPU {index} is unavailable to PyTorch; use --device cpu or install CUDA-enabled PyTorch.')
    return requested


def draw_obstacle(video, destination, seconds):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'Cannot read video at {seconds:g} seconds')
    title = 'Draw obstacle box, then Enter to save or Esc to cancel'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, min(frame.shape[1], 1280), min(frame.shape[0], 720))
    print('Drag a rectangle around the obstacle with the mouse; press Enter or Space to save, or Esc to cancel.', flush=True)
    try:
        x, y, bw, bh = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(title)
    if bw <= 0 or bh <= 0:
        raise RuntimeError('No obstacle selected; existing ROI was not changed')
    h, w = frame.shape[:2]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({'box': [x/w, y/h, bw/w, bh/h], 'reference_seconds': seconds}, indent=2))
    print(f'Saved obstacle ROI: {destination}')


def main(args):
    if args.draw_all_rois:
        print('First draw the pathway polygon; then draw the obstacle box.', flush=True)
        draw_roi(args.input, args.roi)
        draw_obstacle(args.input, args.obstacle_roi, args.obstacle_frame_seconds)
        return
    if args.draw_obstacle:
        draw_obstacle(args.input, args.obstacle_roi, args.obstacle_frame_seconds)
        return
    if args.draw_roi:
        draw_roi(args.input, args.roi)
        return
    if not args.roi.exists():
        raise SystemExit(f'ROI not found: {args.roi}. Run with --draw-roi first.')
    pts = json.loads(args.roi.read_text())['points']
    if len(pts) < 3 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in pts):
        raise ValueError('ROI requires at least three normalized [x, y] points')
    if args.stride < 1 or args.hold_seconds <= 0 or args.warmup <= 0:
        raise ValueError('Stride, hold time and warmup must be positive')
    if args.scenario:
        print(f'Timed demonstration: obstacle box at {args.scenario_box_start:g}s, alert at {args.scenario_start:g}s (video time).', flush=True)
    else:
        print('Automatic obstacle detection enabled.', flush=True)
    if args.scenario and not args.obstacle_roi.is_file():
        raise SystemExit(f'Obstacle ROI not found: {args.obstacle_roi}. Run --draw-obstacle first.')
    obstacle_box = None
    if args.scenario:
        obstacle_box = json.loads(args.obstacle_roi.read_text())['box']
        if len(obstacle_box) != 4 or not all(0 <= v <= 1 for v in obstacle_box):
            raise ValueError('Obstacle ROI must contain normalized [x, y, width, height]')
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    poly = np.array([[round(x * w), round(y * h)] for x, y in pts], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    device = select_device(args.device)
    print(f'Inference device: {"CPU" if device == "cpu" else "NVIDIA GPU " + device}', flush=True)
    model, face = YOLO(str(args.model)), FaceBlurrer(str(args.face_model), device=device)
    background = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40, detectShadows=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.alerts_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot create {args.output}')
    base = datetime.strptime(args.camera_start, '%Y-%m-%d %H:%M:%S')
    tracks, next_id, last_people, last_faces, last_employee_ids = {}, 1, [], [], []
    frame_no = 0
    last_time = 0.0
    scenario_logged = False
    log_path = args.alerts_dir / 'obstacle_events.csv'
    with log_path.open('w', newline='') as output:
        log = csv.writer(output)
        log.writerow(['elapsed_seconds', 'camera_time_simulated', 'obstacle_id', 'event', 'stationary_seconds', 'camera_id'])
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = frame_no / fps
                clock = (base + timedelta(seconds=t)).strftime('%H:%M:%S')
                # Freeze the initial background after warmup to keep stationary
                # foreground visible, including after the alert has triggered.
                fg = background.apply(frame, learningRate=-1 if t < args.warmup else 0)
                if frame_no % args.stride == 0:
                    result = model.track(frame, persist=True, tracker='bytetrack.yaml',
                                         classes=[0], conf=args.conf, device=device, verbose=False)[0]
                    last_people = [tuple(map(int, box.xyxy[0].tolist())) for box in result.boxes]
                    last_employee_ids = (result.boxes.id.int().cpu().tolist()
                                         if result.boxes.id is not None else [None] * len(last_people))
                    last_faces = face.detect_faces(frame)
                    if t >= args.warmup:
                        fg = cv2.bitwise_and(fg, mask)
                        for x1, y1, x2, y2 in last_people:
                            cv2.rectangle(fg, (max(0, x1-10), max(0, y1-10)),
                                          (min(w-1, x2+10), min(h-1, y2+10)), 0, -1)
                        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
                        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((13,13), np.uint8))
                        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        candidates = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= args.min_area]
                        matched = set()
                        for x,y,bw,bh in sorted(candidates, key=lambda b: b[2]*b[3], reverse=True):
                            center = (x+bw/2, y+bh/2)
                            options = [(math.dist(center, tr['center']), tid) for tid,tr in tracks.items()
                                       if tid not in matched and t-tr['last'] <= args.max_gap]
                            dist, tid = min(options, default=(float('inf'), None))
                            if dist > args.match_distance:
                                tid = next_id
                                next_id += 1
                                tracks[tid] = {'anchor': center, 'since': t, 'alerted': False}
                            tr = tracks[tid]
                            if math.dist(center, tr['anchor']) > args.stationary_pixels:
                                tr.update(anchor=center, since=t, alerted=False)
                            tr.update(center=center, box=(x,y,bw,bh), last=t)
                            matched.add(tid)
                        for tid in list(tracks):
                            if t-tracks[tid]['last'] > args.max_gap:
                                del tracks[tid]
                        for tid in matched:
                            tr = tracks[tid]
                            if not args.scenario and not tr['alerted'] and t-tr['since'] >= args.hold_seconds:
                                tr['alerted'] = True
                                log.writerow([f'{t:.2f}', clock, f'OBS-{tid:03d}', 'stationary_pathway_obstacle', f"{t-tr['since']:.2f}", args.camera_id])
                                output.flush()
                frame = face.blur_faces(frame, last_faces)
                for x1,y1,x2,y2 in last_people:
                    x1,x2 = max(0,x1), min(w,x2)
                    y1,y2 = max(0,y1), min(h, y1+max(1,int((y2-y1)*.27)))
                    if x2>x1 and y2>y1:
                        frame[y1:y2,x1:x2] = cv2.GaussianBlur(frame[y1:y2,x1:x2], (51,51), 25)
                cv2.polylines(frame, [poly], True, (0,255,255), 2)
                for (x1, y1, x2, y2), employee in zip(last_people, last_employee_ids):
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    label = f'EMP-{employee:03d}' if employee is not None else 'EMP-unassigned'
                    cv2.putText(frame, label, (x1, max(20, y1-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0,220,0), 1, cv2.LINE_AA)
                active = [(tid,tr) for tid,tr in tracks.items() if tr['alerted'] and t-tr['last'] <= args.max_gap]
                for tid,tr in ([] if args.scenario else tracks.items()):
                    x,y,bw,bh = tr['box']
                    color = (0,0,255) if tr['alerted'] else (0,190,255)
                    cv2.rectangle(frame, (x,y), (x+bw,y+bh), color, 2)
                    cv2.putText(frame, f'OBS-{tid:03d}', (x,max(20,y-6)), cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
                scenario_not_ended = args.scenario_duration is None or t < args.scenario_start + args.scenario_duration
                scenario_active = args.scenario and args.scenario_start <= t and scenario_not_ended
                scenario_box_visible = args.scenario and args.scenario_box_start <= t and scenario_not_ended
                if scenario_box_visible:
                    x, y, bw, bh = obstacle_box
                    x, y, bw, bh = round(x*w), round(y*h), round(bw*w), round(bh*h)
                    color = (0, 0, 255)
                    cv2.rectangle(frame, (max(0,x),max(0,y)),
                                  (min(w-1,x+bw),min(h-1,y+bh)), color, 1, cv2.LINE_AA)
                    cv2.putText(frame, 'OBS-001 | OBSTACLE DETECTED', (x,max(20,y-6)),
                                cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
                if scenario_active:
                    if not scenario_logged:
                        log.writerow([f'{t:.2f}', clock, 'OBS-001', 'scenario_obstacle_alert', '', args.camera_id])
                        output.flush()
                        scenario_logged = True
                alert_active = bool(active) or scenario_active
                if alert_active:
                    cv2.rectangle(frame,(0,0),(w-1,52),(0,0,200),-1)
                    cv2.putText(frame,'ALERT: OBSTACLE ON THE PATHWAY DETECTED',(18,36),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA)
                panel_top = 58 if alert_active else 10
                panel = frame[panel_top:min(h,panel_top+208), 10:min(w,390 if args.scenario else 345)]
                if panel.size:
                    cv2.addWeighted(np.full_like(panel,18),.78,panel,.22,0,panel)
                    status = 'OBSTRUCTED' if alert_active else 'MONITORING'
                    lines = ['UC5: PATHWAY OBSTACLES', f'Camera ID: {args.camera_id}  Time: {clock}',
                             f'Status: {status}', f'Occupancy: {len(last_people)}',
                             f'Active obstacles: {1 if scenario_box_visible else len(active)}',
                             'Obstacle IDs: '+('OBS-001' if scenario_box_visible else (', '.join(f'OBS-{tid:03d}' for tid,_ in active) or 'None'))]
                    if args.scenario:
                        duration = int(max(0, t - args.scenario_box_start)) if scenario_box_visible else 0
                        lines.append(f'Alert duration: {max(0, args.scenario_start - args.scenario_box_start):g} sec    Obstacle duration: {duration} sec')
                    for i,line in enumerate(lines):
                        cv2.putText(panel,line,(10,24+i*27),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame)
                frame_no += 1
                last_time = t
        finally:
            cap.release()
            writer.release()
    print(f'Saved {frame_no} frames ({last_time:.2f}s) to {args.output}; events: {log_path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/Safety&surveilance/Obstacles on Pathway.mp4'))
    p.add_argument('--roi', type=Path, default=Path('data/obstacle_pathway_roi.json'))
    p.add_argument('--draw-roi', action='store_true')
    p.add_argument('--draw-all-rois', action='store_true', help='Draw the pathway polygon and obstacle box in sequence')
    p.add_argument('--draw-obstacle', action='store_true', help='Draw a box around the obstacle on a reference frame')
    p.add_argument('--obstacle-roi', type=Path, default=Path('data/obstacle_box_roi.json'))
    p.add_argument('--obstacle-frame-seconds', type=float, default=15.0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--scenario', action='store_true', help='Use the drawn obstacle box and timed demonstration alert')
    mode.add_argument('--automatic', action='store_true', help='Use background-based automatic obstacle detection')
    p.add_argument('--scenario-start', type=float, default=13.0)
    p.add_argument('--scenario-box-start', type=float, default=3.0)
    p.add_argument('--scenario-duration', type=float, default=None,
                   help='Optional alert duration; by default it continues to the video end')
    p.add_argument('--output', type=Path, default=Path('outputs/UC5_pathway_obstacles.mp4'))
    p.add_argument('--alerts-dir', type=Path, default=Path('alerts/uc5_pathway_obstacles'))
    p.add_argument('--model', type=Path, default=Path('yolov9c.pt'))
    p.add_argument('--face-model', type=Path, default=Path('face_yolov8n.pt'))
    p.add_argument('--camera-id', default='CAM-01')
    p.add_argument('--camera-start', default='2026-01-01 09:00:00')
    p.add_argument('--warmup', type=float, default=2.0)
    p.add_argument('--hold-seconds', type=float, default=4.0)
    p.add_argument('--min-area', type=float, default=1200)
    p.add_argument('--stationary-pixels', type=float, default=18)
    p.add_argument('--match-distance', type=float, default=80)
    p.add_argument('--max-gap', type=float, default=1.0)
    p.add_argument('--stride', type=int, default=4)
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--device', default='auto', choices=['auto', 'cpu', '0', '1', '2', '3'],
                   help='auto selects an available NVIDIA GPU, otherwise CPU; choose cpu or a GPU index explicitly')
    args = p.parse_args()
    if not args.automatic and args.obstacle_roi.is_file():
        args.scenario = True
    main(args)

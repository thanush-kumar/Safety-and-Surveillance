#!/usr/bin/env python3
"""Detect people outside a drawn pathway polygon.

Employee-style IDs are session labels, not verified employee identities.
"""
import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from shapely.geometry import LineString, box as geometry_box
from face_blur import FaceBlurrer


def employee_id(track_id):
    return f'EMP-{track_id:03d}'


def draw_roi(video, destination):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read {video}")
    h, w = frame.shape[:2]
    points = []
    name = "Draw pathway: click corners, Enter saves, U undo, Esc cancel"
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(name, click)
    try:
        while True:
            view = frame.copy()
            for point in points:
                cv2.circle(view, point, 4, (0, 255, 255), -1)
            if len(points) >= 2:
                cv2.polylines(view, [np.array(points, np.int32)], len(points) >= 3, (0, 255, 255), 2)
            cv2.imshow(name, view)
            key = cv2.waitKey(20) & 255
            if key in (13, 10) and len(points) >= 3:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps({'points': [[x/w, y/h] for x, y in points]}, indent=2))
                print(f"Saved pathway ROI to {destination}")
                return
            if key == ord('u') and points:
                points.pop()
            if key == 27:
                raise RuntimeError("ROI drawing cancelled")
    finally:
        cv2.destroyAllWindows()


def draw_exit_line(video, destination):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'Cannot read {video}')
    h, w = frame.shape[:2]
    points = []
    name = 'Draw permitted exit: click 2 endpoints, Enter saves, U undo, Esc cancel'
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(name, click)
    try:
        while True:
            view = frame.copy()
            for point in points:
                cv2.circle(view, point, 5, (255, 255, 0), -1)
            if len(points) == 2:
                cv2.line(view, points[0], points[1], (255, 255, 0), 2)
            cv2.imshow(name, view)
            key = cv2.waitKey(20) & 255
            if key in (10, 13) and len(points) == 2 and points[0] != points[1]:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps({'points': [[x / w, y / h] for x, y in points]}, indent=2))
                print(f'Saved permitted exit line to {destination}')
                return
            if key == ord('u') and points:
                points.pop()
            if key == 27:
                raise RuntimeError('Exit line drawing cancelled')
    finally:
        cv2.destroyAllWindows()


def run(args):
    roi = json.loads(args.roi.read_text())['points']
    if len(roi) < 3 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in roi):
        raise ValueError('ROI must contain at least three normalized [x,y] points')
    model, faces = YOLO(str(args.model)), FaceBlurrer(str(args.face_model))
    device = 'cpu'
    if torch.cuda.is_available():
        try:
            # Availability alone does not mean this build supports the GPU.
            torch.ones(1, device='cuda:0').add_(1)
            torch.cuda.synchronize()
            device = 'cuda:0'
        except (RuntimeError, AssertionError) as exc:
            print(f'CUDA test failed ({exc}); using CPU. Install a PyTorch build compatible with your GPU.', flush=True)
    model.to(device)
    faces.model.to(device)
    print(f'Inference device: {device}', flush=True)
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    polygon = np.array([[round(x*w), round(y*h)] for x,y in roi], np.int32)
    exit_line = None
    if args.exit_line.is_file():
        line_points = json.loads(args.exit_line.read_text())['points']
        if (len(line_points) != 2 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in line_points)
                or line_points[0] == line_points[1]):
            raise ValueError('Exit line must contain two distinct normalized [x,y] points')
        exit_line = LineString([(x*w, y*h) for x, y in line_points])
        print(f'Using hidden permitted exit line: {args.exit_line}', flush=True)
    else:
        print(f'No permitted exit line found at {args.exit_line}; draw one with --draw-exit-line.', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.alerts_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {args.output}")
    try:
        camera_start = datetime.strptime(args.camera_start, '%H:%M:%S')
    except ValueError:
        camera_start = datetime.strptime(args.camera_start, '%Y-%m-%d %H:%M:%S')
    previous = set()
    last_positions = {}
    permitted = set()
    frame_no = 0
    with (args.alerts_dir / 'pathway_events.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['elapsed_seconds', 'camera_time_simulated', 'employee_id_session', 'event', 'camera_id'])
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = frame_no / fps
                camera_time = (camera_start + timedelta(seconds=t)).strftime('%H:%M:%S')
                result = model.track(frame, persist=True, classes=[0], conf=args.conf,
                                     tracker='bytetrack.yaml', verbose=False)[0]
                detections = []
                if result.boxes is not None and result.boxes.id is not None:
                    for box, tid in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.id.int().cpu().tolist()):
                        x1,y1,x2,y2 = map(int, box)
                        foot = ((x1+x2)//2, y2)
                        outside = cv2.pointPolygonTest(polygon, foot, True) < -args.pathway_tolerance
                        last = last_positions.get(tid)
                        # Touching the exit with any part of the tracked person
                        # counts as reaching it, even if their footpoint skips over
                        # the line or is already just outside the pathway.
                        reaches_exit = False
                        if exit_line is not None:
                            person_box = geometry_box(x1, y1, x2, y2)
                            reaches_exit = exit_line.distance(person_box) <= args.exit_tolerance
                            if last is not None and last[0] != foot:
                                reaches_exit |= LineString([last[0], foot]).distance(exit_line) <= args.exit_tolerance
                        if reaches_exit:
                            permitted.add(tid)
                        last_positions[tid] = (foot, outside)
                        violation = outside and tid not in permitted
                        detections.append((tid, (x1,y1,x2,y2), foot, violation))
                frame = faces.blur_faces(frame)
                # Fallback: obscure head region if the face detector misses it.
                for _, (x1,y1,x2,y2), _, _ in detections:
                    x1,x2 = max(0,x1), min(w,x2)
                    y1,y2 = max(0,y1), min(h, y1 + max(1, int((y2-y1)*.27)))
                    if x2>x1 and y2>y1:
                        frame[y1:y2,x1:x2] = cv2.GaussianBlur(frame[y1:y2,x1:x2], (51,51), 25)
                cv2.polylines(frame, [polygon], True, (0, 255, 255), 2)
                outside_ids = {tid for tid, _, _, outside in detections if outside}
                for tid, (x1,y1,x2,y2), foot, outside in detections:
                    color = (0,0,255) if outside else (0,220,0)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.circle(frame, foot, 4, color, -1)
                    cv2.putText(frame, employee_id(tid), (x1,max(20,y1-6)), cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
                for tid in sorted(outside_ids - previous):
                    log.writerow([f'{t:.2f}',camera_time,employee_id(tid),'outside_pathway',args.camera_id])
                    f.flush()
                previous = outside_ids
                if outside_ids:
                    cv2.rectangle(frame,(0,0),(w-1,52),(0,0,200),-1)
                    cv2.putText(frame,'ALERT: WALKING OUTSIDE PATHWAY',(18,36),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA)
                panel = frame[58:min(h,250),10:min(w,450)]
                if panel.size:
                    overlay = np.full_like(panel,18)
                    cv2.addWeighted(overlay,.78,panel,.22,0,panel)
                    inside_count = sum(cv2.pointPolygonTest(polygon, foot, True) >= -args.pathway_tolerance for _, _, foot, _ in detections)
                    lines = ['UC3: PATHWAY MONITORING', f'Camera ID: {args.camera_id}  Time: {camera_time}',
                             'Employee ID: '+(', '.join(employee_id(tid) for tid in sorted(outside_ids)) if outside_ids else 'None'),
                             f'Occupancy: {len(detections)}   On pathway: {inside_count}',
                             f'Violations: {len(outside_ids)}',
                             'Status: '+('VIOLATION DETECTED' if outside_ids else 'NO OUTSIDE DETECTION')]
                    for i,line in enumerate(lines):
                        cv2.putText(panel,line,(10,24+i*28),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame)
                frame_no += 1
        finally:
            cap.release()
            writer.release()
    print(f'Saved {frame_no} frames to {args.output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/Safety&surveilance/Walk outside the pathway.mp4'))
    p.add_argument('--roi', type=Path, default=Path('data/pathway_roi.json'))
    p.add_argument('--draw-roi', action='store_true')
    p.add_argument('--exit-line', type=Path, default=Path('data/pathway_exit_line.json'))
    p.add_argument('--draw-exit-line', action='store_true', help='Draw the hidden permitted exit line')
    p.add_argument('--pathway-tolerance', type=float, default=12.0, help='Pixel tolerance for footpoints near the pathway edge')
    p.add_argument('--exit-tolerance', type=float, default=8.0, help='Pixel tolerance when a person reaches the exit line')
    p.add_argument('--output', type=Path, default=Path('outputs/UC3_pathway.mp4'))
    p.add_argument('--alerts-dir', type=Path, default=Path('alerts/uc3_pathway'))
    p.add_argument('--model', type=Path, default=Path('yolov9c.pt'))
    p.add_argument('--face-model', type=Path, default=Path('face_yolov8n.pt'))
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--camera-id', default='CAM-01')
    p.add_argument('--camera-start', default='09:00:00', help='Simulated camera start time: HH:MM:SS')
    args = p.parse_args()
    if args.exit_tolerance < 0 or args.pathway_tolerance < 0: p.error('Tolerances must be non-negative')
    if args.draw_roi:
        draw_roi(args.input, args.roi)
    elif args.draw_exit_line:
        draw_exit_line(args.input, args.exit_line)
    else:
        run(args)

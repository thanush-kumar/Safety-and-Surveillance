#!/usr/bin/env python3
"""Restricted-zone monitoring for a fixed camera and a user-drawn polygon.

All detected people entering the polygon are treated as unauthorized. EMP IDs
are tracker-session labels, not verified identities. Output video has no audio.
"""
import argparse
import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from face_blur import FaceBlurrer


def remove_nested_person_boxes(boxes, ids, scores, overlap_threshold=0.7):
    """Suppress a smaller person box largely contained by another person box."""
    candidates = sorted(zip(boxes, ids, scores), key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)
    kept = []
    for box, tid, score in candidates:
        x1, y1, x2, y2 = box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if not area:
            continue
        duplicate = False
        for other, _, _ in kept:
            ox1, oy1, ox2, oy2 = other
            intersection = max(0, min(x2, ox2) - max(x1, ox1)) * max(0, min(y2, oy2) - max(y1, oy1))
            if intersection / area >= overlap_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append((box, tid, score))
    return kept


def draw_roi(video, destination, frame_number):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'Cannot read frame {frame_number} from {video}')
    h, w = frame.shape[:2]
    points = []
    title = 'Restricted zone: click corners | Enter save | U undo | Esc cancel'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, min(w, 1280), min(h, 720))
    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            preview = frame.copy()
            for point in points:
                cv2.circle(preview, point, 4, (0, 255, 255), -1)
            if len(points) >= 2:
                cv2.polylines(preview, [np.array(points, np.int32)], len(points) >= 3, (0, 255, 255), 2)
            cv2.imshow(title, preview)
            key = cv2.waitKey(20) & 255
            if key in (10, 13) and len(points) >= 3:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps({'points': [[x/w, y/h] for x, y in points]}, indent=2))
                print(f'Saved restricted-zone ROI: {destination}')
                return
            if key == ord('u') and points:
                points.pop()
            if key == 27:
                raise RuntimeError('ROI drawing cancelled')
    finally:
        cv2.destroyAllWindows()


def run(args):
    if not args.roi.is_file():
        raise SystemExit(f'ROI not found: {args.roi}. First run with --draw-roi.')
    points = json.loads(args.roi.read_text())['points']
    if len(points) < 3 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in points):
        raise ValueError('ROI requires at least three normalized [x, y] points')
    if args.min_duration < 0 or args.max_gap < 0:
        raise ValueError('min-duration and max-gap must be non-negative')
    try:
        camera_start = datetime.strptime(args.camera_start, '%H:%M:%S')
    except ValueError:
        camera_start = datetime.strptime(args.camera_start, '%Y-%m-%d %H:%M:%S')
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    polygon = np.array([[round(x * width), round(y * height)] for x, y in points], np.int32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.alerts_dir.mkdir(parents=True, exist_ok=True)
    device = 'cpu'
    if torch.cuda.is_available():
        try:
            torch.ones(1, device='cuda:0').add_(1)
            torch.cuda.synchronize()
            device = '0'
        except (RuntimeError, AssertionError) as exc:
            print(f'CUDA test failed ({exc}); using CPU.', flush=True)
    print(f'Inference device: {"NVIDIA GPU 0" if device == "0" else "CPU"}', flush=True)
    model, blurrer = YOLO(str(args.model)), FaceBlurrer(str(args.face_model), device=device)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot create video: {args.output}')
    events = args.alerts_dir / 'restricted_area_events.csv'
    episodes = {}
    count, alert_count, start = 0, 0, time.monotonic()
    with events.open('w', newline='') as file:
        log = csv.writer(file)
        log.writerow(['elapsed_seconds', 'camera_time_simulated', 'employee_id_session', 'event', 'duration_seconds', 'camera_id'])
        try:
            while True:
                ok, original = cap.read()
                if not ok:
                    break
                t = count / fps
                clock = (camera_start + timedelta(seconds=t)).strftime('%H:%M:%S') if camera_start else f'{int(t//3600):02}:{int(t//60)%60:02}:{int(t)%60:02}'
                result = model.track(original, persist=True, tracker='bytetrack.yaml', classes=[0], conf=args.conf, device=device, verbose=False)[0]
                detections = []
                if result.boxes is not None:
                    ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None] * len(result.boxes)
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    for box, tid, _ in remove_nested_person_boxes(boxes, ids, scores):
                        x1, y1, x2, y2 = map(int, box)
                        foot = ((x1+x2)//2, y2)
                        inside = cv2.pointPolygonTest(polygon, foot, False) >= 0
                        detections.append((tid, (x1,y1,x2,y2), foot, inside))
                frame = blurrer.blur_faces(original)
                # Also mask the upper person region if the face model misses it.
                for _, (x1,y1,x2,y2), _, _ in detections:
                    xa, xb = max(0,x1), min(width,x2)
                    ya, yb = max(0,y1), min(height, y1+int((y2-y1)*.27))
                    if xb > xa and yb > ya:
                        frame[ya:yb, xa:xb] = cv2.GaussianBlur(frame[ya:yb, xa:xb], (51,51), 25)
                cv2.polylines(frame, [polygon], True, (0,255,255), 2)
                inside_ids = set()
                unassigned_inside = 0
                for tid, (x1,y1,x2,y2), foot, inside in detections:
                    color = (0,0,255) if inside else (0,220,0)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    label = f'EMP-{tid:03d}' if tid is not None else 'EMP-unassigned'
                    cv2.putText(frame, label, (x1,max(20,y1-6)), cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
                    cv2.circle(frame, foot, 4, color, -1)
                    if inside and tid is not None:
                        inside_ids.add(tid)
                        ep = episodes.setdefault(tid, {'start': t, 'last': t, 'alerted': False})
                        ep['last'] = t
                        cv2.putText(frame, f'{int(t - ep["start"])} s', (x1, min(height - 5, y2 + 18)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
                        if not ep['alerted'] and t-ep['start'] >= args.min_duration:
                            ep['alerted'] = True
                            alert_count += 1
                            log.writerow([f'{t:.2f}', clock, label, 'restricted_area_entry', f"{t-ep['start']:.2f}", args.camera_id])
                            file.flush()
                    elif inside:
                        unassigned_inside += 1
                for tid in list(episodes):
                    if tid not in inside_ids and t-episodes[tid]['last'] > args.max_gap:
                        ep = episodes.pop(tid)
                        end_time = ep['last']
                        end_clock = ((camera_start + timedelta(seconds=end_time)).strftime('%H:%M:%S')
                                     if camera_start else f'{int(end_time//3600):02}:{int(end_time//60)%60:02}:{int(end_time)%60:02}')
                        log.writerow([f'{end_time:.2f}', end_clock, f'EMP-{tid:03d}',
                                      'restricted_area_exit', f'{end_time - ep["start"]:.2f}', args.camera_id])
                        file.flush()
                violating = sorted(tid for tid in inside_ids if episodes[tid]['alerted'])
                # Unassigned detections are included in occupancy but not attributed alerts.
                zone_count = len(inside_ids) + unassigned_inside
                if violating:
                    cv2.rectangle(frame, (0,0), (width-1,52), (0,0,200), -1)
                    cv2.putText(frame, 'ALERT: RESTRICTED AREA ENTRY', (18,36), cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA)
                panel = frame[58:min(height,270), 10:min(width,460)]
                if panel.size:
                    cv2.addWeighted(np.full_like(panel,18), .78, panel, .22, 0, panel)
                    lines = ['UC4: RESTRICTED AREA MONITORING',
                             f'Camera ID: {args.camera_id}   Camera time: {clock}',
                             f'Occupancy: {len(detections)}   In restricted area: {zone_count}',
                             'Employee ID: ' + (', '.join(f'EMP-{tid:03d}' for tid in violating[:3]) or 'None'),
                             'Status: ' + ('VIOLATION DETECTED' if violating else ('ENTRY PENDING' if zone_count else 'NO ENTRY DETECTED')),
                             f'Alerts raised: {alert_count}',
                             'Inside zone duration: ' + (', '.join(f'{int(t - episodes[tid]["start"])} s' for tid in sorted(inside_ids)[:2]) or 'None')]
                    for i, line in enumerate(lines):
                        cv2.putText(panel,line,(10,24+i*27),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame)
                count += 1
                if count == 1 or count % args.progress_every == 0 or (total and count == total):
                    percent = f' ({100*count/total:.1f}%)' if total else ''
                    rate = count/max(time.monotonic()-start, 0.001)
                    print(f'Processed {count}/{total if total else "?"} frames{percent} | {rate:.1f} fps | alerts {alert_count}', flush=True)
        finally:
            cap.release()
            writer.release()
    print(f'Finished: {count} frames. Video: {args.output}\nEvents: {events}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/Safety&surveilance/restricted zone.mp4'))
    p.add_argument('--roi', type=Path, default=Path('data/restricted_area_roi.json'))
    p.add_argument('--draw-roi', action='store_true')
    p.add_argument('--roi-frame', type=int, default=0)
    p.add_argument('--output', type=Path, default=Path('outputs/UC4_restricted_area.mp4'))
    p.add_argument('--alerts-dir', type=Path, default=Path('alerts/uc4_restricted_area'))
    p.add_argument('--model', type=Path, default=Path('yolov9c.pt'))
    p.add_argument('--face-model', type=Path, default=Path('face_yolov8n.pt'))
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--min-duration', type=float, default=0.0, help='Seconds inside before alert')
    p.add_argument('--max-gap', type=float, default=1.0, help='Seconds to retain a lost entry episode')
    p.add_argument('--camera-id', default='CAM-01')
    p.add_argument('--camera-start', default='09:00:00', help='Simulated camera start time: HH:MM:SS')
    p.add_argument('--progress-every', type=int, default=24)
    args = p.parse_args()
    if args.progress_every < 1:
        p.error('--progress-every must be positive')
    if args.draw_roi:
        draw_roi(args.input, args.roi, args.roi_frame)
    else:
        run(args)

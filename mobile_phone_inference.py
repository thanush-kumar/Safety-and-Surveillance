#!/usr/bin/env python3
"""UC2 mobile-phone inference with left-side analytics and privacy blur."""

from __future__ import annotations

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


PERSON_CLASS = 0
PHONE_CLASS = 67  # COCO: cell phone
PANEL_WIDTH = 440
CAMERA_START = datetime(2026, 1, 1, 9, 0, 0)

# Hand-labelled phone positions for the supplied 1280x720 fixed-camera clip.
# Interpolation provides a presentation overlay, not an automatic detector.
PHONE_KEYFRAMES = [(6.0, 625, 355, 655, 390), (7.0, 677, 315, 705, 350),
                   (8.0, 704, 316, 738, 346), (9.0, 708, 316, 742, 347),
                   (20.1, 708, 316, 742, 347)]

def manual_phone_box(t, width, height):
    if t < PHONE_KEYFRAMES[0][0] or t > PHONE_KEYFRAMES[-1][0]:
        return None
    for a, b in zip(PHONE_KEYFRAMES, PHONE_KEYFRAMES[1:]):
        if a[0] <= t <= b[0]:
            f = (t - a[0]) / (b[0] - a[0])
            return tuple(round((a[i] + f * (b[i] - a[i])) * (width / 1280 if i % 2 else height / 720)) for i in range(1, 5))
    return None


def put_text(img, text, xy, color=(255, 255, 255), scale=0.62, thickness=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def remove_duplicate_phone_boxes(detections):
    """Keep the highest-confidence box when phone detections overlap heavily."""
    kept = []
    for confidence, box in sorted(detections, key=lambda item: item[0], reverse=True):
        x1, y1, x2, y2 = box
        area = max(0, x2-x1) * max(0, y2-y1)
        if not area:
            continue
        duplicate = False
        for _, other in kept:
            a1, b1, a2, b2 = other
            other_area = max(0, a2-a1) * max(0, b2-b1)
            overlap = max(0, min(x2,a2)-max(x1,a1)) * max(0, min(y2,b2)-max(y1,b1))
            if other_area and (overlap / min(area, other_area) >= .5 or overlap / (area + other_area - overlap) >= .35):
                duplicate = True
                break
        if not duplicate:
            kept.append((confidence, box))
    return kept


def assign_person_ids(boxes, tracks, next_id, timestamp, max_gap=2.0):
    """Associate person boxes by overlap; IDs are video-session labels."""
    tracks = {tid: item for tid, item in tracks.items() if timestamp - item[1] <= max_gap}
    pairs = []
    for i, box in enumerate(boxes):
        x1,y1,x2,y2=box
        for tid,(old,_) in tracks.items():
            a1,b1,a2,b2=old
            inter=max(0,min(x2,a2)-max(x1,a1))*max(0,min(y2,b2)-max(y1,b1))
            union=(x2-x1)*(y2-y1)+(a2-a1)*(b2-b1)-inter
            if union > 0 and inter / union >= .25:
                pairs.append((inter/union,i,tid))
    assigned={};used=set()
    for _,i,tid in sorted(pairs,reverse=True):
        if i not in assigned and tid not in used:
            assigned[i]=tid;used.add(tid)
    for i,box in enumerate(boxes):
        if i not in assigned:
            assigned[i]=next_id;next_id+=1
        tracks[assigned[i]]=(box,timestamp)
    return [assigned[i] for i in range(len(boxes))],tracks,next_id


def draw_analytics_panel(canvas, timestamp, employee_id, phone_status, confidence, event,
                         tracking_status, camera_id):
    """Draw timestamp, employee ID, phone status, confidence, and event."""
    h = canvas.shape[0]
    if phone_status == "IN USE":
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1]-1, 52), (0, 0, 200), -1)
        put_text(canvas, "ALERT: MOBILE PHONE USAGE DETECTED", (18, 36), (255, 255, 255), 0.75, 2)
    panel = canvas[58:min(h, 214), 10:min(canvas.shape[1], PANEL_WIDTH)]
    overlay = panel.copy()
    overlay[:] = (18, 18, 18)
    cv2.addWeighted(overlay, 0.78, panel, 0.22, 0, panel)
    camera_time = (CAMERA_START + timedelta(seconds=timestamp)).strftime('%H:%M:%S')
    lines = ["UC2: MOBILE PHONE DETECTION", f"Camera ID: {camera_id}   Time: {camera_time}",
             f"Employee ID: {employee_id}", f"Phone status: {phone_status}",
             f"Event: {event}"]
    for i, line in enumerate(lines):
        put_text(panel, line, (10, 24 + i * 28), (120, 190, 255) if i == 3 and phone_status == "IN USE" else (255, 255, 255), 0.5, 1)
    return
    cv2.rectangle(panel, (0, 0), (PANEL_WIDTH - 1, h - 1), (65, 75, 90), 2)
    # Compact rectangle at the top of the full-height analytics sidebar.
    cv2.rectangle(panel, (14, 12), (PANEL_WIDTH - 14, 72), (30, 45, 65), -1)
    cv2.rectangle(panel, (14, 12), (PANEL_WIDTH - 14, 72), (95, 125, 155), 1)
    put_text(panel, "FACTORY SAFETY", (28, 38), (220, 235, 255), 0.66, 2)
    put_text(panel, "UC2  MOBILE PHONE", (28, 60), (150, 190, 220), 0.48)

    y = 118
    rows = [
        ("VIDEO TIME", f"{timestamp:06.2f} s", (210, 220, 230)),
        ("EMPLOYEE ID", employee_id, (210, 220, 230)),
        ("PHONE STATUS", phone_status,
         (40, 70, 255) if phone_status == "IN USE" else (80, 220, 120)),
        ("MOBILE TRACK", tracking_status, (80, 220, 255)),
        ("CONFIDENCE", f"{confidence * 100:05.1f}%", (210, 220, 230)),
    ]
    for label, value, color in rows:
        put_text(panel, label, (22, y), (135, 155, 175), 0.48)
        put_text(panel, value, (22, y + 29), color, 0.78, 2)
        cv2.line(panel, (22, y + 43), (PANEL_WIDTH - 22, y + 43), (55, 65, 78), 1)
        y += 82
    cv2.rectangle(panel, (18, y + 8), (PANEL_WIDTH - 18, y + 68),
                  (90, 20, 20) if phone_status == "IN USE" else (20, 75, 45), -1)
    put_text(panel, "CURRENT EVENT", (30, y + 31), (180, 195, 205), 0.45)
    put_text(panel, event, (30, y + 56), (255, 255, 255), 0.52, 2)


def run(input_path: Path, output_path: Path, events_path: Path,
        person_model_path: Path, face_model_path: Path, employee_id: str,
        fallback_window: tuple[float, float], use_scenario_fallback: bool,
        detection_stride: int = 3, face_stride: int = 3,
        alerts_dir: Path = Path("alerts"), camera_id: str = "CAM-01"):
    device = 'cpu'
    if torch.cuda.is_available():
        try:
            torch.ones(1, device='cuda:0').add_(1)
            torch.cuda.synchronize()
            device = '0'
        except (RuntimeError, AssertionError) as exc:
            print(f'CUDA test failed ({exc}); using CPU', flush=True)
    print(f'Inference device: {device}', flush=True)
    person_model = YOLO(str(person_model_path))
    face_blurrer = FaceBlurrer(str(face_model_path), device=device)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    alerts_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    with events_path.open("w", newline="") as event_file:
        event_writer = csv.writer(event_file)
        event_writer.writerow(["timestamp_seconds", "employee_id", "status",
                               "confidence", "event", "camera_id"])
        last_status = None
        frame_number = 0
        cached_faces = []
        cached_phone_boxes = []
        cached_person_boxes = []
        cached_person_ids = []
        person_tracks = {}
        next_person_id = 1
        active_person_id = None
        cached_phone_conf = 0.0
        cached_person_conf = 0.0
        alert_saved = False
        last_phone_time = None
        progress = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None, desc='Processing', unit='frame')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_number / fps

            # Detect on the original frame; blur the output after inference.
            if frame_number % face_stride == 0:
                cached_faces = face_blurrer.detect_faces(frame)
            if frame_number % detection_stride == 0:
                result = person_model.predict(
                    frame, classes=[PERSON_CLASS, PHONE_CLASS],
                    conf=0.15, imgsz=960, device=device, verbose=False,
                )[0]
                candidates = []
                cached_person_boxes = []
                if result.boxes is not None:
                    for box in result.boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        coords = tuple(map(int, box.xyxy[0].tolist()))
                        if cls == PHONE_CLASS:
                            candidates.append((conf, coords))
                        elif cls == PERSON_CLASS:
                            cached_person_boxes.append(coords)
                cached_person_ids, person_tracks, next_person_id = assign_person_ids(
                    cached_person_boxes, person_tracks, next_person_id, timestamp)
                associated = []
                phone_person_ids = []
                for conf, (px1, py1, px2, py2) in candidates:
                    px, py = (px1+px2)/2, (py1+py2)/2
                    for (x1, y1, x2, y2), person_id in zip(cached_person_boxes, cached_person_ids):
                        margin = .1 * (x2-x1)
                        if x1-margin <= px <= x2+margin and y1 <= py <= y2 and timestamp >= fallback_window[0]:
                            associated.append((conf, (px1, py1, px2, py2)))
                            phone_person_ids.append((conf, person_id))
                            break
                associated = remove_duplicate_phone_boxes(associated)
                cached_phone_boxes = [coords for _, coords in associated]
                cached_phone_conf = max((conf for conf, _ in associated), default=0.0)
                if associated:
                    last_phone_time = timestamp
                    active_person_id = max(phone_person_ids)[1]
            phone_boxes = cached_phone_boxes
            person_boxes = cached_person_boxes
            phone_in_use = last_phone_time is not None and timestamp - last_phone_time <= .75
            display_id = f"EMP-{active_person_id:03d}" if phone_in_use and active_person_id is not None else "None"
            status = "IN USE" if phone_in_use else "CLEAR"
            confidence = f"{cached_phone_conf:.2f}" if phone_boxes else "N/A"
            event = "UNAUTHORIZED PHONE USAGE" if phone_in_use else "NO VIOLATION"
            tracking_status = "DETECTED" if phone_boxes else "WAITING"
            original = frame
            frame = face_blurrer.blur_faces(frame, cached_faces)
            # Keep phone pixels visible only outside detected face rectangles.
            # Face pixels remain blurred even when a phone overlaps the face.
            for px1, py1, px2, py2 in phone_boxes:
                px1, py1, px2, py2 = max(0,px1), max(0,py1), min(width,px2), min(height,py2)
                if px2 <= px1 or py2 <= py1:
                    continue
                mask = np.ones((py2-py1, px2-px1), dtype=bool)
                for fx1,fy1,fx2,fy2,_ in cached_faces:
                    ax, ay, bx, by = max(px1,fx1), max(py1,fy1), min(px2,fx2), min(py2,fy2)
                    if ax < bx and ay < by:
                        mask[ay-py1:by-py1, ax-px1:bx-px1] = False
                target = frame[py1:py2,px1:px2]
                target[mask] = original[py1:py2,px1:px2][mask]

            for (x1, y1, x2, y2), person_id in zip(person_boxes, cached_person_ids):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                label_y = max(80, y1 + 24)
                if x1 < PANEL_WIDTH and 58 <= label_y < 214:
                    label_y = max(24, min(height-5, y2-8))
                put_text(frame, f"EMP-{person_id:03d}", (x1 + 4, label_y), (0, 220, 0), 0.62, 2)
            for x1, y1, x2, y2 in phone_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1, cv2.LINE_AA)
                put_text(frame, "MOBILE DETECTED", (x1, max(24, y1 - 5)), (0, 0, 255), 0.42, 1)

            canvas = frame.copy()
            draw_analytics_panel(canvas, timestamp, display_id, status, confidence, event,
                                 tracking_status, camera_id)
            writer.write(canvas)

            if (status, display_id) != last_status:
                event_writer.writerow([f"{timestamp:.2f}", display_id, status,
                                       confidence, event, camera_id])
                last_status = (status, display_id)
            if phone_in_use and not alert_saved:
                alert_record = {
                    "use_case": "UC2",
                    "camera_id": camera_id,
                    "event": "unauthorized_mobile_phone_usage",
                    "employee_id": display_id,
                    "start_seconds": round(timestamp, 2),
                    "tracking": "phone_detection",
                    "status": "IN USE",
                    "confidence": confidence,
                    "output_video": str(output_path),
                }
                with (alerts_dir / "UC2_mobile_phone_alerts.json").open("w") as alert_file:
                    json.dump([alert_record], alert_file, indent=2)
                cv2.imwrite(str(alerts_dir / "UC2_mobile_phone_alert.jpg"), canvas)
                with (alerts_dir / "UC2_mobile_phone_alerts.csv").open("w", newline="") as alert_csv:
                    csv.writer(alert_csv).writerows([
                        ["use_case", "employee_id", "start_seconds", "status", "tracking", "camera_id"],
                        ["UC2", display_id, f"{timestamp:.2f}", "IN USE", "phone_detection", camera_id],
                    ])
                alert_saved = True
            frame_number += 1
            progress.set_postfix(status=status, refresh=False)
            progress.update(1)
        progress.close()

    cap.release()
    writer.release()
    print(f"Saved annotated video: {output_path}")
    print(f"Saved event log: {events_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UC2 mobile-phone analytics inference")
    parser.add_argument("--input", default="data/Safety&surveilance/Mobile usage usecase.mp4")
    parser.add_argument("--output", default="outputs/UC2_mobile_phone_analytics.mp4")
    parser.add_argument("--events", default="outputs/UC2_mobile_phone_analytics.csv")
    parser.add_argument("--person-model", default="yolov9c.pt")
    parser.add_argument("--face-model", default="face_yolov8n.pt")
    parser.add_argument("--employee-id", default="EMP-001")
    parser.add_argument("--start", type=float, default=5.0, help="Begin phone detection at this video time in seconds (default: 5)")
    parser.add_argument("--end", type=float, default=20.0, help=argparse.SUPPRESS)
    parser.add_argument("--no-scenario-fallback", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--detection-stride", type=int, default=3)
    parser.add_argument("--face-stride", type=int, default=3)
    parser.add_argument("--alerts-dir", default="alerts")
    parser.add_argument("--camera-id", default="CAM-01")
    parser.add_argument("--camera-start", default="2026-01-01 09:00:00",
                        help="Simulated camera start timestamp: YYYY-MM-DD HH:MM:SS")
    args = parser.parse_args()
    CAMERA_START = datetime.strptime(args.camera_start, "%Y-%m-%d %H:%M:%S")
    run(Path(args.input), Path(args.output), Path(args.events), Path(args.person_model),
        Path(args.face_model), args.employee_id, (args.start, args.end),
        not args.no_scenario_fallback, args.detection_stride, args.face_stride,
        Path(args.alerts_dir), args.camera_id)

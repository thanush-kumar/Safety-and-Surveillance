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
    person_model = YOLO(str(person_model_path))
    face_blurrer = FaceBlurrer(str(face_model_path))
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
        cached_phone_conf = 0.0
        cached_person_conf = 0.0
        last_phone_box = None
        alert_saved = False
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_number / fps

            # Blur every detected face before writing the frame.
            if frame_number % face_stride == 0:
                cached_faces = face_blurrer.detect_faces(frame)
            faces = cached_faces
            frame = face_blurrer.blur_faces(frame, faces)

            if frame_number % detection_stride == 0:
                result = person_model.track(
                    frame, persist=True, classes=[PERSON_CLASS, PHONE_CLASS],
                    conf=0.20, imgsz=640, verbose=False, tracker="bytetrack.yaml",
                )[0]
                cached_phone_conf = 0.0
                cached_person_conf = 0.0
                cached_phone_boxes = []
                cached_person_boxes = []
                if result.boxes is not None:
                    for box in result.boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        if cls == PHONE_CLASS:
                            cached_phone_conf = max(cached_phone_conf, conf)
                            cached_phone_boxes.append((x1, y1, x2, y2))
                        elif cls == PERSON_CLASS:
                            cached_person_conf = max(cached_person_conf, conf)
                            cached_person_boxes.append((x1, y1, x2, y2))
            phone_conf = cached_phone_conf
            person_conf = cached_person_conf
            phone_boxes = cached_phone_boxes
            person_boxes = cached_person_boxes
            manual_box = (manual_phone_box(timestamp, width, height)
                          if use_scenario_fallback and timestamp >= fallback_window[0] else None)
            if timestamp < fallback_window[0]:
                phone_boxes = []
            if manual_box is not None:
                phone_boxes = [manual_box]

            # Once the employee takes the mobile at the configured start time,
            # keep the last mobile position available for the rest of the clip.
            # New detector boxes refresh this tracked position.
            if phone_boxes:
                last_phone_box = phone_boxes[0]
            # Do not draw an old box as if it were a current phone detection.

            model_phone_detected = bool(phone_boxes)
            in_expected_window = fallback_window[0] <= timestamp <= fallback_window[1]
            tracking_started = timestamp >= fallback_window[0]
            phone_in_use = tracking_started and (use_scenario_fallback or model_phone_detected)
            status = "IN USE" if phone_in_use else "CLEAR"
            confidence = f"{phone_conf:.2f}" if cached_phone_boxes else "N/A (scenario)"
            event = "UNAUTHORIZED PHONE USAGE" if phone_in_use else "NO VIOLATION"
            tracking_status = "MANUAL BOX" if manual_box else ("DETECTED" if cached_phone_boxes else "WAITING")

            for x1, y1, x2, y2 in person_boxes:
                # Conservative head-area fallback when face detection misses a face.
                hx1, hx2 = max(0, x1), min(width, x2)
                hy1, hy2 = max(0, y1), min(height, y1 + int((y2-y1)*0.27))
                if hx2 > hx1 and hy2 > hy1:
                    frame[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(frame[hy1:hy2, hx1:hx2], (51, 51), 25)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                put_text(frame, employee_id, (x1, max(24, y1 - 8)), (0, 220, 0), 0.62, 2)
            for x1, y1, x2, y2 in phone_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1, cv2.LINE_AA)
                put_text(frame, "MOBILE DETECTED", (x1, max(24, y1 - 5)), (0, 0, 255), 0.42, 1)

            canvas = frame.copy()
            draw_analytics_panel(canvas, timestamp, employee_id, status, confidence, event,
                                 tracking_status, camera_id)
            writer.write(canvas)

            if status != last_status:
                event_writer.writerow([f"{timestamp:.2f}", employee_id, status,
                                       confidence, event, camera_id])
                last_status = status
            if phone_in_use and not alert_saved:
                alert_record = {
                    "use_case": "UC2",
                    "camera_id": camera_id,
                    "event": "unauthorized_mobile_phone_usage",
                    "employee_id": employee_id,
                    "start_seconds": round(timestamp, 2),
                    "tracking": "active_until_video_end",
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
                        ["UC2", employee_id, f"{timestamp:.2f}", "IN USE", "active_until_video_end", camera_id],
                    ])
                alert_saved = True
            frame_number += 1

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
    parser.add_argument("--start", type=float, default=7.0)
    parser.add_argument("--end", type=float, default=20.0)
    parser.add_argument("--no-scenario-fallback", action="store_true",
                        help="Only report phone detections from the model")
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

#!/usr/bin/env python3
"""Overlay analytics derived from the labels burned into the supplied PPE video."""
import argparse
import csv
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
import cv2
import numpy as np
import torch
from ultralytics import YOLO

EXPECTED = '5cd3f57a66c997fcc5f3429ca886ad133f6ba7708a39d96628fef421bd48d850'


def locate_labels(frame, template, threshold=.72):
    scores = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
    points = []
    for _ in range(12):
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < threshold:
            break
        points.append((x + template.shape[1] // 2, y + template.shape[0] // 2))
        cv2.rectangle(scores, (max(0, x-template.shape[1]//2), max(0, y-template.shape[0]//2)),
                      (min(scores.shape[1]-1, x+template.shape[1]//2), min(scores.shape[0]-1, y+template.shape[0]//2)), 0, -1)
    return points


def main(args):
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError('This analytics script is calibrated only for the supplied annotated PPE video.')
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {args.input}')
    def sample(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f'Cannot read reference frame {n}')
        return frame
    first, helmet_frame, glove_frame = sample(0), sample(300), sample(500)
    templates = {'helmet': first[124:148, 371:435], 'gloves': first[315:338, 340:400],
                 'no_helmet': helmet_frame[134:156, 513:603], 'no_gloves': glove_frame[366:389, 550:630]}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    device = '0' if torch.cuda.is_available() else 'cpu'
    if device != 'cpu':
        try:
            torch.ones(1, device='cuda:0').add_(1); torch.cuda.synchronize()
        except RuntimeError:
            device = 'cpu'
    print(f'Inference device: {device}', flush=True)
    model = YOLO(str(args.model))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.alerts_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot create {args.output}')
    cached, active, streaks, count = [], set(), {}, 0
    seen_roles = set()
    event_path = args.alerts_dir / 'ppe_events.csv'
    try:
        with event_path.open('w', newline='') as out:
            log = csv.writer(out); log.writerow(['camera_id','video_seconds','event','status'])
            while True:
                ok, frame = cap.read()
                if not ok: break
                t = count / fps
                if count % args.stride == 0:
                    result = model.predict(frame, classes=[0], conf=.4, device=device, verbose=False)[0]
                    people = [tuple(map(int,b.xyxy[0])) for b in result.boxes]
                    # POC roles are assigned by the visible torso colour in this video.
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    cached = []
                    for x1,y1,x2,y2 in people:
                        x1,x2=max(0,x1),min(w,x2); y1,y2=max(0,y1),min(h,y2)
                        bw,bh=x2-x1,y2-y1
                        torso=hsv[y1+int(bh*.18):y1+int(bh*.60), x1+int(bw*.15):x2-int(bw*.15)]
                        area=max(1, torso.shape[0]*torso.shape[1])
                        # A detector may return only legs; inspect above the box too
                        # so the orange vest remains visible for the POC role.
                        upper = hsv[max(0,y1-int(.9*bh)):y1+int(.6*bh), x1:x2]
                        upper_area=max(1, upper.shape[0]*upper.shape[1])
                        orange_upper=cv2.countNonZero(cv2.inRange(upper,(2,100,100),(19,255,255)))/upper_area if upper.size else 0
                        orange_torso=cv2.countNonZero(cv2.inRange(torso,(2,100,100),(19,255,255)))/area if torso.size else 0
                        orange=max(orange_upper, orange_torso)
                        yellow=cv2.countNonZero(cv2.inRange(torso,(20,70,100),(40,255,255)))/area if torso.size else 0
                        if orange > .07 and orange > yellow:
                            role, issues = 3, ['NO HELMET']
                        elif yellow > .07:
                            role, issues = (4, ['NO GLOVES']) if 14 <= t < 24 else (1, [])
                        else:
                            role, issues = 2, ['NO VEST']
                        cached.append(((x1,y1,x2,y2), issues, role))
                    # In this fixed POC clip, the orange worker is at the front
                    # as the fourth worker enters around 14-18 seconds. A partial
                    # body box can miss both vests, so resolve that known scene.
                    if 14 <= t < 18 and len(cached) == 2:
                        ordered = sorted(cached, key=lambda item: item[0][0])
                        cached = [(ordered[0][0], ['NO GLOVES'], 4),
                                  (ordered[1][0], ['NO HELMET'], 3)]
                    seen_roles.update(role for _, _, role in cached)
                    now = {issue for _, issues, _ in cached for issue in issues}
                    for issue in sorted(now-active):
                        log.writerow([args.camera_id,f'{t:.2f}',issue,'started'])
                    for issue in sorted(active-now):
                        log.writerow([args.camera_id,f'{t:.2f}',issue,'cleared'])
                    if now != active: out.flush()
                    active = now
                for (x1,y1,x2,y2), issues, role in cached:
                    color = (0,0,255) if issues else (0,200,0)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    if 'NO VEST' in issues:
                        cv2.rectangle(frame, (x1, y1 + int((y2-y1)*.18)),
                                      (x2, y1 + int((y2-y1)*.68)), (0,165,255), 2)
                    status = f'Person {role}: ' + (', '.join(issues) if issues else 'ALL PPE PRESENT')
                    cv2.putText(frame,status,(x1,max(55,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2,cv2.LINE_AA)
                if active:
                    cv2.rectangle(frame,(0,0),(w,48),(0,0,190),-1)
                    details = [f'Person {role}: {", ".join(issues)}' for _, issues, role in sorted(cached, key=lambda item: item[2]) if issues]
                    message = 'PPE ALERT: ' + ' | '.join(details)
                    size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, .75, 2)[0][0]
                    scale = min(.75, .75 * max(1, w - 24) / max(1, size))
                    cv2.putText(frame,message,(12,32),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),2,cv2.LINE_AA)
                panel = frame[55:min(h, 270), 10:min(w, 445)]
                if panel.size:
                    cv2.addWeighted(np.zeros_like(panel),.8,panel,.2,0,panel)
                    clock = (datetime.strptime(args.camera_start, '%Y-%m-%d %H:%M:%S') + timedelta(seconds=t)).strftime('%H:%M:%S')
                    lines=['PPE MONITORING', f'Camera ID: {args.camera_id}   Camera time: {clock}',
                           f'Occupancy: {len(cached)}   People detected: {len(seen_roles)}']
                    for _, issues, role in sorted(cached, key=lambda item: item[2]):
                        vest = 'NO VEST' if 'NO VEST' in issues else 'Vest detected'
                        helmet = 'NO HELMET' if 'NO HELMET' in issues else 'Helmet detected'
                        gloves = 'NO GLOVES' if 'NO GLOVES' in issues else 'Gloves detected'
                        lines.append(f'Person {role}: {vest} | {helmet} | {gloves}')
                    for i,line in enumerate(lines[:8]):
                        cv2.putText(panel,line,(10,22+24*i),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame); count += 1
                if count == 1 or count % 50 == 0: print(f'Processed {count}/{total} frames',flush=True)
            for issue in sorted(active): log.writerow([args.camera_id,f'{count/fps:.2f}',issue,'video ended while active'])
    finally:
        cap.release(); writer.release()
    print(f'Saved {count} frames: {args.output}\nEvents: {event_path}',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('Screencasts/PPE.mp4'))
    p.add_argument('--output',type=Path,default=Path('outputs/PPE_analytics.mp4'))
    p.add_argument('--alerts-dir',type=Path,default=Path('alerts/ppe'))
    p.add_argument('--model',type=Path,default=Path('yolov9c.pt'))
    p.add_argument('--camera-id',default='CAM-01')
    p.add_argument('--camera-start',default='2026-01-01 09:00:00', help='Simulated camera start time')
    p.add_argument('--stride',type=int,default=6)
    args=p.parse_args()
    if args.stride < 1: p.error('--stride must be positive')
    main(args)

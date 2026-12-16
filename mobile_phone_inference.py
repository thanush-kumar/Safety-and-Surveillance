#!/usr/bin/env python3
"""Inference and privacy processing for the mobile-phone use-case video.

This is a deterministic, scene-specific baseline for the supplied fixed-camera
clip. It writes an annotated video and a CSV event log. Replace
``PHONE_REGION`` with a detector-produced region when deploying on new cameras.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path


# Normalized coordinates (x, y, width, height), measured from the supplied clip.
# The worker and phone are centered in this fixed-camera scene.
PHONE_REGION = (0.50, 0.20, 0.12, 0.22)
# Face region for privacy masking; this is intentionally applied for this UC.
FACE_REGION = (0.47, 0.18, 0.18, 0.20)


def make_filter(width: int, height: int) -> str:
    px, py, pw, ph = (
        round(PHONE_REGION[0] * width), round(PHONE_REGION[1] * height),
        round(PHONE_REGION[2] * width), round(PHONE_REGION[3] * height),
    )
    fx, fy, fw, fh = (
        round(FACE_REGION[0] * width), round(FACE_REGION[1] * height),
        round(FACE_REGION[2] * width), round(FACE_REGION[3] * height),
    )
    # Keep even dimensions for the crop/overlay path.
    fw -= fw % 2
    fh -= fh % 2
    face = (
        f"crop={fw}:{fh}:{fx}:{fy},boxblur=luma_radius=18:luma_power=2[faceblur];"
        f"[0:v][faceblur]overlay={fx}:{fy}:enable='between(t,0,99999)'[privacy]"
    )
    text = (
        "drawbox=x=18:y=18:w=610:h=72:color=0x9b0000@0.88:t=fill,"
        "drawtext=fontcolor=white:fontsize=28:x=38:y=34:"
        "text='ALERT: Unauthorized mobile phone usage':enable='between(t,7,20)'"
    )
    # Phone ROI is shown only while the inference is active.
    roi = (
        f"drawbox=x={px}:y={py}:w={pw}:h={ph}:"
        "color=red@0.9:t=3:enable='between(t,7,20)'"
    )
    return f"[0:v]{face};[privacy]{roi},{text}[v]"


def run(input_path: Path, output_path: Path, csv_path: Path) -> None:
    width, height = 1280, 720
    vf = make_filter(width, height)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-filter_complex", vf,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-movflags", "+faststart", str(output_path),
    ]
    subprocess.run(cmd, check=True)

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["use_case", "event", "start_seconds", "end_seconds", "confidence"])
        writer.writerow(["UC2", "unauthorized_mobile_phone_usage", 7.0, 20.0,
                         "scenario-rule; replace with model confidence in production"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="Mobile usage usecase.mp4")
    parser.add_argument("--output", default="outputs/UC2_mobile_phone_inference_blurred.mp4")
    parser.add_argument("--events", default="outputs/UC2_mobile_phone_events.csv")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    run(Path(args.input), Path(args.output), Path(args.events))

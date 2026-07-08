#!/usr/bin/env python3
"""Populate input/ with ESP character images and 10-second sample videos."""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "input"
WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
ESP_IMAGES_DIR = Path(
    "/Users/alex/Documents/vscode/esp/04_datasets/URCDD.v2i.yolov11/valid/images"
)

FPS = 30
DURATION_SEC = 10
FRAMES_PER_VIDEO = FPS * DURATION_SEC
NUM_IMAGES = 10
NUM_VIDEOS = 10
DETECT_CONF = 0.15
DETECT_IMGSZ = 960


def _detectable_images() -> list[Path]:
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    good: list[Path] = []
    for path in sorted(ESP_IMAGES_DIR.glob("*.jpg")):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        result = model.predict(
            frame, conf=DETECT_CONF, imgsz=DETECT_IMGSZ, verbose=False
        )[0]
        if result.boxes is not None and len(result.boxes) > 0:
            good.append(path)
    if len(good) < NUM_IMAGES + NUM_VIDEOS:
        raise RuntimeError(
            f"Only {len(good)} detectable images found; "
            f"need {NUM_IMAGES + NUM_VIDEOS}."
        )
    return good


def _motion_frame(base: cv2.Mat, frame_idx: int) -> cv2.Mat:
    h, w = base.shape[:2]
    cx, cy = w // 2, h // 2
    scale = 1.0 + 0.04 * math.sin(frame_idx * 0.07)
    dx = int(25 * math.sin(frame_idx * 0.05))
    dy = int(15 * math.cos(frame_idx * 0.06))
    angle = 2.0 * math.sin(frame_idx * 0.04)
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    return cv2.warpAffine(base, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _write_video(path: Path, base: cv2.Mat) -> None:
    h, w = base.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, FPS, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {path}")
    for i in range(FRAMES_PER_VIDEO):
        writer.write(_motion_frame(base, i))
    writer.release()


def main() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in INPUT_DIR.iterdir():
        if old.is_file():
            old.unlink()

    random.seed(42)
    pool = _detectable_images()
    picked = random.sample(pool, NUM_IMAGES + NUM_VIDEOS)

    for i, src in enumerate(picked[:NUM_IMAGES], start=1):
        dst = INPUT_DIR / f"character_{i:02d}.jpg"
        shutil.copy2(src, dst)
        print(f"image  -> {dst.name}")

    for i, src in enumerate(picked[NUM_IMAGES : NUM_IMAGES + NUM_VIDEOS], start=1):
        base = cv2.imread(str(src))
        if base is None:
            continue
        dst = INPUT_DIR / f"character_{i:02d}.mp4"
        _write_video(dst, base)
        print(f"video  -> {dst.name} ({DURATION_SEC}s @ {FPS}fps)")

    print(f"\nDone: {NUM_IMAGES} images + {NUM_VIDEOS} videos in {INPUT_DIR}")


if __name__ == "__main__":
    main()

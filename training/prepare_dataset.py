#!/usr/bin/env python3
"""
Dataset preparation for fine-tuning the person detector.

Takes your own photos and/or videos, auto-labels people with a LARGE pretrained
model (pseudo-labeling), and writes a ready-to-train YOLO dataset:

    dataset/
    ├── images/train  images/val
    ├── labels/train  labels/val      # one .txt per image: "0 cx cy w h" (normalized)
    └── dataset.yaml

Workflow
--------
1. Collect representative images from the REAL environment you'll deploy in
   (same camera, angle, lighting). 200-1000 images is a sensible start.
2. Auto-label:      python training/prepare_dataset.py --images photos/input --out dataset
3. (Recommended) Spot-check/fix labels in a tool like LabelImg or CVAT —
   pseudo-labels are only as good as the labeling model.
4. Train:           python training/train.py --data dataset/dataset.yaml

Notes
-----
* Labeling quality matters more than quantity: the default labeler is yolo11l
  (accurate, slower). Don't label with the same small model you plan to train.
* Images where nothing is found are kept as "background" negatives by default —
  they teach the model to not hallucinate people. Use --skip-empty to drop them.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from peoplecount.detector import PersonDetector  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def collect_images(images_dir: Path | None, video: Path | None,
                   every_n: int, work_dir: Path) -> list[Path]:
    """Gather source images; extract frames from video if given."""
    files: list[Path] = []
    if images_dir:
        files += sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if video:
        frames_dir = work_dir / "_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        i = saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every_n == 0:
                out = frames_dir / f"{video.stem}_f{i:06d}.jpg"
                cv2.imwrite(str(out), frame)
                files.append(out)
                saved += 1
            i += 1
        cap.release()
        print(f">>> Extracted {saved} frames from {video.name} (every {every_n}th)")
    return files


def to_yolo_line(det, w: int, h: int) -> str:
    cx = (det.x1 + det.x2) / 2 / w
    cy = (det.y1 + det.y2) / 2 / h
    bw = (det.x2 - det.x1) / w
    bh = (det.y2 - det.y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main() -> int:
    p = argparse.ArgumentParser(description="Auto-label photos/video into a YOLO person dataset.")
    p.add_argument("--images", type=Path, default=None, help="Folder with source images.")
    p.add_argument("--video", type=Path, default=None, help="Video to extract frames from.")
    p.add_argument("--every-n", type=int, default=15, help="Take every Nth video frame.")
    p.add_argument("--out", type=Path, default=Path("dataset"), help="Output dataset folder.")
    p.add_argument("--labeler", default="yolo11l.pt",
                   help="Weights used for auto-labeling (use a LARGE model).")
    p.add_argument("--conf", type=float, default=0.35, help="Labeling confidence threshold.")
    p.add_argument("--imgsz", type=int, default=1280, help="Labeling inference size.")
    p.add_argument("--val-split", type=float, default=0.2, help="Fraction of images for validation.")
    p.add_argument("--skip-empty", action="store_true",
                   help="Drop images with no people instead of keeping them as negatives.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not args.images and not args.video:
        p.error("Provide --images and/or --video.")

    files = collect_images(args.images, args.video, args.every_n, args.out)
    if not files:
        print("[error] No source images found.", file=sys.stderr)
        return 2
    print(f">>> {len(files)} source images")

    detector = PersonDetector(weights=args.labeler, conf=args.conf, imgsz=args.imgsz)
    detector.warmup()

    labeled: list[tuple[Path, list[str]]] = []
    n_boxes = 0
    for i, f in enumerate(files, 1):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        dets = detector.detect(img)
        if not dets and args.skip_empty:
            continue
        lines = [to_yolo_line(d, w, h) for d in dets]
        labeled.append((f, lines))
        n_boxes += len(dets)
        if i % 25 == 0 or i == len(files):
            print(f"    labeled {i}/{len(files)} images, {n_boxes} boxes so far")

    if not labeled:
        print("[error] Nothing labeled — check --conf or your images.", file=sys.stderr)
        return 2

    # Split and write.
    random.Random(args.seed).shuffle(labeled)
    n_val = max(1, int(len(labeled) * args.val_split)) if len(labeled) > 4 else 1
    splits = {"val": labeled[:n_val], "train": labeled[n_val:]}

    for split, items in splits.items():
        img_dir = args.out / "images" / split
        lbl_dir = args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for src, lines in items:
            shutil.copy2(src, img_dir / src.name)
            (lbl_dir / (src.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))

    yaml_path = args.out / "dataset.yaml"
    yaml_path.write_text(
        f"# Person-only dataset (auto-labeled with {args.labeler}; spot-check before serious training)\n"
        f"path: {args.out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n"
    )

    empty = sum(1 for _, lines in labeled if not lines)
    print("\n================ DATASET READY ================")
    print(f"  Images   : {len(labeled)}  (train {len(splits['train'])} / val {len(splits['val'])})")
    print(f"  Boxes    : {n_boxes}")
    print(f"  Negatives: {empty} images without people")
    print(f"  Config   : {yaml_path}")
    print("===============================================")
    print("\nRecommended: spot-check labels (LabelImg / CVAT), then run:")
    print(f"    python training/train.py --data {yaml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Counting-oriented evaluation: sweep the confidence threshold and measure
per-image counting error (MAE / RMSE) against ground-truth labels.

mAP tells you how good the boxes are; a counting product is sold on how good
the NUMBER is. The confidence threshold that minimizes count MAE is usually not
the default — this script finds it, so you can ship `--conf` with evidence.

    python training/evaluate_counting.py --weights models/person_best.pt \
        --data dataset/dataset.yaml
    python training/evaluate_counting.py --weights yolo11l.pt \
        --data crowdhuman_yolo/dataset.yaml --imgsz 960
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_val_set(yaml_path: Path) -> list[tuple[Path, int]]:
    """Read dataset.yaml, return [(image_path, true_person_count), ...] for val."""
    root = None
    val_rel = None
    for line in yaml_path.read_text().splitlines():
        line = line.strip()
        if line.startswith("path:"):
            root = Path(line.split(":", 1)[1].strip())
        elif line.startswith("val:"):
            val_rel = line.split(":", 1)[1].strip()
    if root is None or val_rel is None:
        raise ValueError("dataset.yaml must contain 'path:' and 'val:' entries")

    img_dir = root / val_rel
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    items = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        lbl = lbl_dir / (img.stem + ".txt")
        n = 0
        if lbl.exists():
            n = sum(1 for ln in lbl.read_text().splitlines() if ln.strip())
        items.append((img, n))
    if not items:
        raise FileNotFoundError(f"No val images found in {img_dir}")
    return items


def main() -> int:
    p = argparse.ArgumentParser(description="Sweep conf threshold vs counting MAE/RMSE.")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True, type=Path, help="dataset.yaml")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU (0.7-0.8 for crowds).")
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--confs", default="0.10,0.15,0.20,0.25,0.30,0.40,0.50",
                   help="Comma-separated thresholds to test.")
    p.add_argument("--limit", type=int, default=0, help="Evaluate at most N images (0 = all).")
    args = p.parse_args()

    from ultralytics import YOLO

    items = load_val_set(args.data)
    if args.limit:
        items = items[: args.limit]
    confs = [float(c) for c in args.confs.split(",")]
    print(f">>> {len(items)} val images, thresholds: {confs}")

    model = YOLO(args.weights)
    min_conf = min(confs)

    # Predict once at the lowest threshold; re-threshold in memory.
    per_image: list[tuple[int, list[float]]] = []  # (true_count, sorted det confs)
    for i, (img_path, true_n) in enumerate(items, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        res = model.predict(img, conf=min_conf, iou=args.iou, imgsz=args.imgsz,
                            classes=[0], max_det=args.max_det, verbose=False)
        det_confs = [float(b.conf[0]) for b in res[0].boxes] if res and res[0].boxes is not None else []
        per_image.append((true_n, det_confs))
        if i % 50 == 0 or i == len(items):
            print(f"    inference {i}/{len(items)}")

    print(f"\n{'conf':>6} {'MAE':>8} {'RMSE':>8} {'bias':>8}   (bias>0 = overcounting)")
    best = (None, float("inf"))
    for c in confs:
        errs = [(sum(1 for dc in det if dc >= c) - true_n) for true_n, det in per_image]
        mae = sum(abs(e) for e in errs) / len(errs)
        rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        bias = sum(errs) / len(errs)
        marker = ""
        if mae < best[1]:
            best = (c, mae)
            marker = "  <-- best so far"
        print(f"{c:>6.2f} {mae:>8.2f} {rmse:>8.2f} {bias:>+8.2f}{marker}")

    print(f"\n>>> Best threshold for counting: conf={best[0]} (MAE={best[1]:.2f})")
    print(f">>> Use it: python cli.py --source ... --weights {args.weights} --conf {best[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

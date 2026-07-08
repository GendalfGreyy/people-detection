#!/usr/bin/env python3
"""
Download CrowdHuman and convert it to YOLO format.

CrowdHuman is the gold-standard dataset for detecting people in crowds:
15,000 train + 4,370 val images, ~470k person instances (~23 per image),
each annotated with full-body box, visible box AND head box.

    python training/get_crowdhuman.py --out crowdhuman_yolo                 # full body boxes
    python training/get_crowdhuman.py --out crowdhuman_yolo --box-type head # head boxes (dense crowds)
    python training/get_crowdhuman.py --out crowdhuman_yolo --box-type visible

Then train:

    python training/train.py --data crowdhuman_yolo/dataset.yaml --model yolo11s.pt \
        --epochs 60 --imgsz 960

!!! LICENSE WARNING !!!
CrowdHuman is licensed for NON-COMMERCIAL research and education only
(https://www.crowdhuman.org). Use it to prototype and to benchmark, but a model
you SELL must be trained on commercially usable data (Open Images/MIAP, COCO,
your own labeled footage) or you must obtain a commercial license from Megvii.

Download is ~15 GB from the HuggingFace mirror (sshao0516/CrowdHuman).
Requires: pip install huggingface_hub
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2

BOX_KEYS = {"full": "fbox", "visible": "vbox", "head": "hbox"}
HF_REPO = "sshao0516/CrowdHuman"
ZIPS = {
    "train": ["CrowdHuman_train01.zip", "CrowdHuman_train02.zip", "CrowdHuman_train03.zip"],
    "val": ["CrowdHuman_val.zip"],
}
ODGT = {"train": "annotation_train.odgt", "val": "annotation_val.odgt"}


def download(cache_dir: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[error] pip install huggingface_hub", file=sys.stderr)
        raise SystemExit(2)
    print(f">>> Downloading CrowdHuman from hf.co/{HF_REPO} (~15 GB, resumable)...")
    path = snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        local_dir=cache_dir,
        allow_patterns=["*.zip", "*.odgt"],
    )
    return Path(path)


def extract(cache: Path, split: str, out_images: Path) -> None:
    out_images.mkdir(parents=True, exist_ok=True)
    for zname in ZIPS[split]:
        zpath = next(cache.rglob(zname), None)
        if zpath is None:
            print(f"[warn] {zname} not found, skipping")
            continue
        print(f">>> Extracting {zname}...")
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                if member.lower().endswith(".jpg"):
                    target = out_images / Path(member).name
                    if not target.exists():
                        target.write_bytes(zf.read(member))


def convert_split(cache: Path, split: str, out: Path, box_key: str) -> tuple[int, int]:
    odgt = next(cache.rglob(ODGT[split]), None)
    if odgt is None:
        print(f"[error] {ODGT[split]} not found", file=sys.stderr)
        raise SystemExit(2)

    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_img = n_box = 0
    with odgt.open() as fh:
        for line in fh:
            rec = json.loads(line)
            img_path = img_dir / f"{rec['ID']}.jpg"
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            lines = []
            for gt in rec.get("gtboxes", []):
                if gt.get("tag") != "person":
                    continue  # "mask" = ignore regions
                extra = gt.get("extra", {})
                if extra.get("ignore", 0) == 1:
                    continue
                box = gt.get(box_key)
                if not box:
                    continue
                x, y, bw, bh = box
                # clip to image
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                nw, nh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            (lbl_dir / f"{rec['ID']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
            if n_img % 1000 == 0:
                print(f"    {split}: {n_img} images, {n_box} boxes")
    return n_img, n_box


def main() -> int:
    p = argparse.ArgumentParser(description="Download + convert CrowdHuman to YOLO format.")
    p.add_argument("--out", type=Path, default=Path("crowdhuman_yolo"))
    p.add_argument("--box-type", choices=list(BOX_KEYS), default="full",
                   help="full = whole body (default), visible = visible part, "
                        "head = head boxes (best for dense crowds)")
    p.add_argument("--cache", type=Path, default=Path("crowdhuman_raw"),
                   help="Where to keep the raw downloads.")
    p.add_argument("--skip-download", action="store_true",
                   help="Raw zips/odgt already in --cache.")
    args = p.parse_args()

    print(__doc__.split("!!!")[1].join(["!!!", "!!!"]))  # print the license warning

    cache = args.cache
    if not args.skip_download:
        download(cache)

    box_key = BOX_KEYS[args.box_type]
    totals = {}
    for split in ("train", "val"):
        extract(cache, split, args.out / "images" / split)
        totals[split] = convert_split(cache, split, args.out, box_key)

    yaml_path = args.out / "dataset.yaml"
    yaml_path.write_text(
        f"# CrowdHuman ({args.box_type} boxes) — NON-COMMERCIAL license, prototyping only\n"
        f"path: {args.out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n"
    )

    print("\n================ CROWDHUMAN READY ================")
    for split, (ni, nb) in totals.items():
        print(f"  {split:5s}: {ni} images, {nb} {args.box_type} boxes")
    print(f"  Config: {yaml_path}")
    print("==================================================")
    print("\nTrain:")
    print(f"    python training/train.py --data {yaml_path} --model yolo11s.pt --epochs 60 --imgsz 960")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

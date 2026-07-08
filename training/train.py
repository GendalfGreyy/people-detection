#!/usr/bin/env python3
"""
Fine-tune a YOLO person detector on your prepared dataset.

    python training/train.py --data dataset/dataset.yaml
    python training/train.py --data dataset/dataset.yaml --model yolo11m.pt --epochs 100

After training, the best weights are copied to models/person_best.pt and the
script prints validation metrics plus the exact command to use them in the app.

Tips
----
* Start from a PRETRAINED checkpoint (default yolo11s.pt) — never from scratch.
* On Apple Silicon, device "mps" is auto-selected and is much faster than CPU.
* 60 epochs on a few hundred images is a reasonable first run; watch val mAP —
  if it's still climbing, add epochs; if val degrades while train improves,
  you're overfitting: add images or reduce epochs.
* Compare against the plain pretrained model before switching:
  the fine-tune must beat `--weights yolo11l.pt` on YOUR validation set,
  otherwise just ship the pretrained model.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def pick_device(requested: str | None) -> str | None:
    if requested:
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def main() -> int:
    p = argparse.ArgumentParser(description="Fine-tune YOLO on a person dataset.")
    p.add_argument("--data", required=True, help="Path to dataset.yaml from prepare_dataset.py")
    p.add_argument("--model", default="yolo11s.pt",
                   help="Pretrained checkpoint to start from (yolo11n/s/m/l).")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=-1, help="-1 = auto batch size.")
    p.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")
    p.add_argument("--name", default="person_finetune", help="Run name under runs/detect/")
    p.add_argument("--patience", type=int, default=20,
                   help="Early stop if val doesn't improve for N epochs.")
    p.add_argument("--freeze", type=int, default=0,
                   help="Freeze first N layers (10 = backbone). Use 10 for <1k images.")
    p.add_argument("--cos-lr", action="store_true", help="Cosine LR schedule (helps on 100+ epochs).")
    p.add_argument("--two-stage", action="store_true",
                   help="Best-practice recipe: 20 epochs frozen backbone, then full "
                        "fine-tune at low LR for the remaining epochs.")
    p.add_argument("--overhead", action="store_true",
                   help="Camera looks straight down: adds rotation/flip augmentation "
                        "(degrees=180, flipud=0.5).")
    args = p.parse_args()

    from ultralytics import YOLO

    device = pick_device(args.device)
    print(f">>> Device: {device}")
    print(f">>> Base model: {args.model}")

    common = dict(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=args.patience,
        single_cls=True,       # everything is "person"
        cos_lr=args.cos_lr,
        plots=True,
    )
    if args.overhead:
        common.update(degrees=180.0, flipud=0.5)

    model = YOLO(args.model)
    if args.two_stage:
        stage1 = max(5, min(20, args.epochs // 3))
        print(f">>> Stage 1/2: frozen backbone, {stage1} epochs")
        model.train(epochs=stage1, freeze=10, name=args.name + "_s1", **common)
        print(f">>> Stage 2/2: full fine-tune, {args.epochs - stage1} epochs, lr0=0.001")
        results = model.train(
            epochs=args.epochs - stage1,
            optimizer="AdamW", lr0=0.001,
            name=args.name, **common,
        )
    else:
        results = model.train(epochs=args.epochs, freeze=args.freeze or None,
                              name=args.name, **common)

    run_dir = Path(results.save_dir)
    best = run_dir / "weights" / "best.pt"

    # Validate the best checkpoint and report the numbers that matter.
    print("\n>>> Validating best checkpoint...")
    metrics = YOLO(best).val(data=args.data, device=device, verbose=False)
    print("\n================ TRAINING DONE ================")
    print(f"  Run dir     : {run_dir}")
    print(f"  mAP50       : {metrics.box.map50:.3f}")
    print(f"  mAP50-95    : {metrics.box.map:.3f}")
    print(f"  Precision   : {metrics.box.mp:.3f}")
    print(f"  Recall      : {metrics.box.mr:.3f}")
    print("===============================================")

    out = Path(__file__).resolve().parent.parent / "models" / "person_best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    print(f"\n>>> Best weights copied to: {out}")
    print(">>> Use them in the app:")
    print(f"    python cli.py --source photos/input --weights models/person_best.pt "
          f"--save-annotated photos/output --csv photos/output/report.csv")
    print("\n>>> Sanity check: also run the SAME validation with the plain pretrained model")
    print(f"    yolo val model={args.model} data={args.data} classes=0")
    print(">>> Ship the fine-tune only if it wins on your data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

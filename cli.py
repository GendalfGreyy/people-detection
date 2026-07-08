#!/usr/bin/env python3
"""
PeopleCount CLI — privacy-first people detection & counting.

Detects and counts people in an image, video, folder of images, or live camera.
It never identifies anyone: no face matching, no biometric templates, no
cursor/input control. Optional privacy mode blurs faces and/or keeps no images.

Examples
--------
    # Process all images/videos from input/ → output/
    python cli.py

    # Live webcam demo with a HUD
    python cli.py --source webcam --show

    # Strict privacy: blur faces and keep no images, only aggregate CSV
    python cli.py --blur-faces --no-image-retention --csv output/counts.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from peoplecount.analytics import SessionAnalytics
from peoplecount.counter import SupervisionLineCounter
from peoplecount.paths import DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_WEIGHTS
from peoplecount.pipeline import DetectionPipeline
from peoplecount.privacy import PrivacyConfig, anonymize_frame
from peoplecount.sources import open_source
from peoplecount import visualize


def parse_line(spec: str):
    try:
        x1, y1, x2, y2 = (float(v) for v in spec.split(","))
        return (x1, y1), (x2, y2)
    except Exception:
        raise argparse.ArgumentTypeError(
            "Line must be 'x1,y1,x2,y2', e.g. 0,540,960,540"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="peoplecount",
        description="Privacy-first people detection & counting.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--source",
        default=str(DEFAULT_INPUT_DIR),
        help="Image, video, folder, 'webcam', or a camera index (0,1,...). "
        "Default: input/",
    )
    p.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS),
        help="YOLO weights. Default: weights/best.pt (ESP fine-tuned Character model).",
    )
    p.add_argument("--conf", type=float, default=0.20,
                   help="Confidence threshold (ESP default: 0.20).")
    p.add_argument("--imgsz", type=int, default=960,
                   help="Inference image size (ESP default: 960).")
    p.add_argument("--device", default=None, help="cpu, cuda, mps, or auto (default).")
    p.add_argument("--line", type=parse_line, default=None,
                   help="Counting line 'x1,y1,x2,y2'. Enables in/out counting.")
    p.add_argument("--invert-line", action="store_true",
                   help="Swap which crossing direction counts as 'in'.")
    p.add_argument(
        "--save-annotated",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Save annotated image/video to this path or folder. Default: output/",
    )
    p.add_argument("--csv", default=None, help="Write per-frame counts to CSV.")
    p.add_argument("--json", default=None, help="Write summary + samples to JSON.")
    p.add_argument("--show", action="store_true", help="Show a live preview window.")
    p.add_argument("--blur-faces", action="store_true",
                   help="Blur head regions on any displayed/saved frame.")
    p.add_argument("--no-image-retention", action="store_true",
                   help="Never write frames to disk; only aggregate numbers.")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after N frames (0 = no limit).")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    privacy = PrivacyConfig(
        blur_faces=args.blur_faces,
        no_image_retention=args.no_image_retention,
    )

    if args.no_image_retention and args.save_annotated:
        print("[privacy] --no-image-retention is set: --save-annotated will be ignored.")
        args.save_annotated = None
    elif args.save_annotated:
        Path(args.save_annotated).mkdir(parents=True, exist_ok=True)

    try:
        source = open_source(args.source)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    fps = source.fps if source.fps else 30.0
    pipeline = DetectionPipeline(
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        frame_rate=fps,
    )
    counter = None
    if args.line:
        counter = SupervisionLineCounter(
            a=args.line[0], b=args.line[1], invert=args.invert_line
        )

    analytics = SessionAnalytics(source=str(args.source))
    writer_holder = _WriterHolder()

    print(f">>> Source: {source.kind}  size={source.size}  fps={source.fps:.1f}")
    print(">>> Loading model...")
    pipeline.warmup()
    print(f">>> Weights: {pipeline.weights}")
    print(f">>> Classes: {pipeline.class_names}")
    print(">>> Ready. Press 'q' in the preview window to stop.")

    frame_index = 0
    t_start = time.time()
    fps_smooth = 0.0

    try:
        for frame_index, frame, is_last in source:
            t0 = time.time()

            if source.fps > 0:
                pipeline.set_frame_rate(source.fps)

            tracked = pipeline.process(frame)

            if counter is not None:
                counter.update(tracked)

            present = len(tracked)
            entered = counter.count_in if counter else 0
            exited = counter.count_out if counter else 0
            occ = counter.occupancy if counter else present

            track_ids = (
                [int(tid) for tid in tracked.tracker_id]
                if tracked.tracker_id is not None
                else []
            )
            analytics.record(
                frame_index=frame_index,
                present=present,
                entered=entered,
                exited=exited,
                occupancy=occ,
                track_ids=track_ids,
            )

            need_render = args.show or args.save_annotated
            if need_render:
                canvas = anonymize_frame(frame, tracked, privacy)
                canvas = visualize.annotate_frame(
                    canvas,
                    tracked,
                    line_counter=counter,
                    class_names=pipeline.class_names,
                )
                visualize.draw_hud(
                    canvas, present,
                    entered=entered if counter else None,
                    exited=exited if counter else None,
                    occupancy=occ if counter else None,
                    fps=fps_smooth,
                )

                if args.save_annotated:
                    _save(canvas, args, source, writer_holder)

                if args.show:
                    cv2.imshow("PeopleCount", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            dt = time.time() - t0
            inst = 1.0 / dt if dt > 0 else 0.0
            fps_smooth = inst if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst

            if args.max_frames and frame_index + 1 >= args.max_frames:
                break
            if is_last:
                break
    except KeyboardInterrupt:
        print("\n>>> Interrupted.")
    finally:
        writer_holder.close()
        if args.show:
            cv2.destroyAllWindows()

    fps_used = source.fps if source.fps else fps_smooth
    summary = analytics.summary(fps=fps_used)
    elapsed = time.time() - t_start

    print("\n================ SESSION SUMMARY ================")
    print(f"  Frames processed : {summary['frames']}")
    print(f"  Peak present     : {summary['peak_present']}")
    print(f"  Avg present      : {summary['avg_present']}")
    if counter is not None:
        print(f"  Entered (in)     : {summary['total_entered']}")
        print(f"  Exited (out)     : {summary['total_exited']}")
        print(f"  Final occupancy  : {summary['final_occupancy']}")
    print(f"  Unique seen      : {summary['unique_people_seen']}")
    if summary["avg_dwell_seconds"] is not None:
        print(f"  Avg dwell (s)    : {summary['avg_dwell_seconds']}")
    print(f"  Wall time        : {elapsed:.1f}s")
    print("================================================")

    if args.csv:
        path = analytics.to_csv(args.csv)
        print(f">>> CSV written: {path}")
    if args.json:
        path = analytics.to_json(args.json, fps=fps_used)
        print(f">>> JSON written: {path}")
    if args.save_annotated and Path(args.save_annotated).exists():
        print(f">>> Annotated output: {args.save_annotated}")

    return 0


class _WriterHolder:
    """Lazily creates writers; resets between files in folder mode."""

    def __init__(self) -> None:
        self.writer: cv2.VideoWriter | None = None
        self.current_video: str | None = None

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.current_video = None


def _save(canvas, args, source, holder: _WriterHolder) -> None:
    out = Path(args.save_annotated)

    if source.kind == "image":
        cv2.imwrite(str(out), canvas)
        return

    if source.kind == "folder":
        out.mkdir(parents=True, exist_ok=True)
        name = source.current_name or "frame.jpg"
        if source.current_media_kind == "image":
            holder.close()
            cv2.imwrite(str(out / name), canvas)
            return
        if holder.current_video != name:
            holder.close()
            holder.current_video = name
            h, w = canvas.shape[:2]
            fps = source.fps if source.fps else 30.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            holder.writer = cv2.VideoWriter(str(out / name), fourcc, fps, (w, h))
        if holder.writer is not None:
            holder.writer.write(canvas)
        return

    if holder.writer is None:
        h, w = canvas.shape[:2]
        fps = source.fps if source.fps else 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        holder.writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))
    holder.writer.write(canvas)


if __name__ == "__main__":
    raise SystemExit(main())

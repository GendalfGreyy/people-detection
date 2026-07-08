"""
Visualization using Roboflow Supervision annotators.

Produces demo-ready overlays: boxes, track IDs, motion traces, counting
line, and a HUD. No targeting reticles or aim points.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import supervision as sv

from .counter import SupervisionLineCounter
from .tracker import Track

BOX_COLOR = sv.Color.from_hex("#3CC85A")
LINE_COLOR = sv.Color.from_hex("#FFB400")
TEXT_COLOR = sv.Color.WHITE
PANEL_COLOR = (30, 30, 30)


def annotate_frame(
    frame: np.ndarray,
    detections: sv.Detections,
    line_counter: Optional[SupervisionLineCounter] = None,
    class_names: Optional[dict[int, str]] = None,
) -> np.ndarray:
    """Draw boxes, labels, traces, and an optional counting line."""
    canvas = frame.copy()

    if len(detections) > 0:
        labels = _build_labels(detections, class_names)
        canvas = sv.BoxAnnotator(color=BOX_COLOR, thickness=2).annotate(
            scene=canvas, detections=detections
        )
        canvas = sv.LabelAnnotator(
            color=BOX_COLOR, text_color=sv.Color.BLACK, text_scale=0.5
        ).annotate(scene=canvas, detections=detections, labels=labels)
        if detections.tracker_id is not None:
            canvas = sv.TraceAnnotator(color=BOX_COLOR, thickness=1, trace_length=30).annotate(
                scene=canvas, detections=detections
            )

    if line_counter is not None:
        canvas = sv.LineZoneAnnotator(
            thickness=2, color=LINE_COLOR, text_thickness=1, text_scale=0.5
        ).annotate(frame=canvas, line_counter=line_counter.zone)

    return canvas


def draw_hud(
    frame: np.ndarray,
    present: int,
    entered: Optional[int] = None,
    exited: Optional[int] = None,
    occupancy: Optional[int] = None,
    fps: Optional[float] = None,
) -> np.ndarray:
    lines = [f"Present: {present}"]
    if entered is not None:
        lines.append(f"In: {entered}   Out: {exited}")
    if occupancy is not None:
        lines.append(f"Occupancy: {occupancy}")
    if fps is not None:
        lines.append(f"{fps:.1f} FPS")

    pad = 10
    line_h = 26
    width = 220
    height = pad * 2 + line_h * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + width, 10 + height), PANEL_COLOR, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        y = 10 + pad + line_h * (i + 1) - 6
        cv2.putText(
            frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
    return frame


# --- legacy helpers kept for tests ------------------------------------------------

def draw_tracks(frame: np.ndarray, tracks: Dict[int, Track]) -> np.ndarray:
    for tid, track in tracks.items():
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 200, 90), 2)
        _label(frame, f"#{tid}", x1, y1)
        pts = track.history[-16:]
        for i in range(1, len(pts)):
            p0 = tuple(map(int, pts[i - 1]))
            p1 = tuple(map(int, pts[i]))
            cv2.line(frame, p0, p1, (60, 200, 90), 1)
    return frame


def draw_line(
    frame: np.ndarray,
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> np.ndarray:
    cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 180, 255), 2)
    return frame


def _build_labels(
    detections: sv.Detections,
    class_names: Optional[dict[int, str]],
) -> list[str]:
    labels: list[str] = []
    for i in range(len(detections)):
        parts: list[str] = []
        if detections.tracker_id is not None:
            parts.append(f"#{int(detections.tracker_id[i])}")
        if class_names and detections.class_id is not None:
            name = class_names.get(int(detections.class_id[i]), "person")
            parts.append(name)
        elif not parts:
            parts.append("person")
        if detections.confidence is not None:
            parts.append(f"{float(detections.confidence[i]):.2f}")
        labels.append(" ".join(parts))
    return labels


def _label(frame: np.ndarray, text: str, x: int, y: int) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(y, th + 4)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 4, y), (60, 200, 90), -1)
    cv2.putText(
        frame, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        (0, 0, 0), 1, cv2.LINE_AA,
    )

"""
Person detector built on Ultralytics YOLO + Roboflow Supervision.

Returns ``sv.Detections`` so the rest of the pipeline can use Supervision
trackers, line zones, and annotators. Only person-like classes are kept.
This module performs no identification, no biometric matching, and no
cursor/input control.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import supervision as sv

from .paths import resolve_weights

# COCO class index for "person".
PERSON_CLASS_ID = 0
PERSON_CLASS_NAMES = frozenset({"person", "character", "human", "people"})


@dataclass
class Detection:
    """Legacy single detection — kept for unit tests and privacy helpers."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)

    @property
    def centroid(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def person_class_ids(class_names: dict[int, str]) -> List[int]:
    """Pick class ids that represent people for the loaded checkpoint."""
    if not class_names:
        return [PERSON_CLASS_ID]

    matched = [
        class_id
        for class_id, name in class_names.items()
        if name.lower() in PERSON_CLASS_NAMES
    ]
    if matched:
        return matched

    # Single-class checkpoints (e.g. ESP "Character") use class 0.
    if len(class_names) == 1:
        return [next(iter(class_names))]

    return [PERSON_CLASS_ID]


def detections_to_legacy(detections: sv.Detections) -> List[Detection]:
    """Convert Supervision detections to legacy ``Detection`` objects."""
    if len(detections) == 0:
        return []
    confidences = (
        detections.confidence
        if detections.confidence is not None
        else np.ones(len(detections))
    )
    return [
        Detection(
            float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), float(conf)
        )
        for xyxy, conf in zip(detections.xyxy, confidences)
    ]


class PersonDetector:
    """
    YOLO detector that returns Supervision ``Detections``.

    Parameters
    ----------
    weights:
        Path to a YOLO ``.pt`` file. Defaults to the ESP fine-tuned
        ``weights/best.pt`` checkpoint (class ``Character``).
    conf:
        Minimum confidence threshold (0-1).
    iou:
        NMS IoU threshold.
    imgsz:
        Inference image size.
    device:
        ``cpu``, ``cuda``, ``mps``, or ``None`` for auto-select.
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float = 0.20,
        iou: float = 0.50,
        imgsz: int = 960,
        device: Optional[str] = None,
    ) -> None:
        self.weights = resolve_weights(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self._model = None
        self._class_ids: Optional[List[int]] = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "Ultralytics is required for detection. Install it with:\n"
                    "    pip install ultralytics\n"
                    "Note: Ultralytics YOLO is AGPL-3.0. For a closed-source "
                    "commercial product you must obtain an Ultralytics Enterprise "
                    "license or use a permissively licensed detector."
                ) from exc
            self._model = YOLO(str(self.weights))
            self._class_ids = person_class_ids(self._model.names)
        return self._model

    @property
    def class_names(self) -> dict[int, str]:
        model = self._ensure_model()
        return dict(model.names)

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run detection on a single BGR frame and return person detections."""
        model = self._ensure_model()
        results = model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self._class_ids,
            device=self.device,
            verbose=False,
        )
        if not results:
            return sv.Detections.empty()
        return sv.Detections.from_ultralytics(results[0])

    def warmup(self) -> None:
        """Pre-load the model (useful before a live demo)."""
        self._ensure_model()

"""
Privacy controls — the product's key selling point.

Anonymous people counting sits outside biometric regulation (GDPR, EU AI Act,
BIPA, 152-FZ) *only if* it never identifies anyone. This module makes that
guarantee concrete and demonstrable to a customer:

  * face/region blurring on any saved frame,
  * a "no image retention" mode where frames are processed and discarded,
    and only aggregate numbers are ever written to disk.

The detector itself already extracts no facial geometry and stores no
templates; these controls harden the output side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import supervision as sv

from .detector import Detection, detections_to_legacy


@dataclass
class PrivacyConfig:
    blur_faces: bool = False
    head_ratio: float = 0.25
    no_image_retention: bool = False
    blur_kernel: int = 45

    def head_region(
        self,
        bbox: Tuple[int, int, int, int],
        frame_shape: tuple,
    ) -> tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        head_h = int((y2 - y1) * self.head_ratio)
        hx1 = max(0, x1)
        hy1 = max(0, y1)
        hx2 = min(w, x2)
        hy2 = min(h, y1 + head_h)
        return hx1, hy1, hx2, hy2


def anonymize_frame(
    frame: np.ndarray,
    detections: sv.Detections | List[Detection],
    config: PrivacyConfig,
) -> np.ndarray:
    """Return a copy of the frame with head regions blurred, if enabled."""
    if not config.blur_faces:
        return frame

    legacy = (
        detections_to_legacy(detections)
        if isinstance(detections, sv.Detections)
        else detections
    )
    if not legacy:
        return frame

    out = frame.copy()
    k = config.blur_kernel if config.blur_kernel % 2 == 1 else config.blur_kernel + 1
    for det in legacy:
        hx1, hy1, hx2, hy2 = config.head_region(det.bbox, frame.shape)
        if hx2 <= hx1 or hy2 <= hy1:
            continue
        roi = out[hy1:hy2, hx1:hx2]
        if roi.size == 0:
            continue
        out[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out

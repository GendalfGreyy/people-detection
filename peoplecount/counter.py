"""
Line-crossing counter.

``SupervisionLineCounter`` uses Supervision's ``LineZone`` for production.
``LineCounter`` remains for unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import supervision as sv

from .tracker import Track


def _side_of_line(
    point: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    """Signed side of point relative to directed line a->b (>0 left, <0 right)."""
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


class SupervisionLineCounter:
    """
    Virtual counting line backed by ``sv.LineZone``.

    "in" is crossing from outside to inside along the directed line;
    "out" is the reverse. Swap endpoints or set ``invert=True`` to flip.
    """

    def __init__(
        self,
        a: Tuple[float, float],
        b: Tuple[float, float],
        invert: bool = False,
    ) -> None:
        self.a = a
        self.b = b
        start = sv.Point(int(a[0]), int(a[1]))
        end = sv.Point(int(b[0]), int(b[1]))
        if invert:
            start, end = end, start
        self.zone = sv.LineZone(start=start, end=end)

    def update(self, detections: sv.Detections) -> None:
        self.zone.trigger(detections)

    @property
    def count_in(self) -> int:
        return self.zone.in_count

    @property
    def count_out(self) -> int:
        return self.zone.out_count

    @property
    def occupancy(self) -> int:
        return max(0, self.count_in - self.count_out)

@dataclass
class LineCounter:
    """
    Legacy centroid-based line counter used in unit tests.
    """

    a: Tuple[float, float]
    b: Tuple[float, float]
    invert: bool = False
    count_in: int = 0
    count_out: int = 0
    _last_side: Dict[int, float] = field(default_factory=dict)

    @property
    def occupancy(self) -> int:
        return max(0, self.count_in - self.count_out)

    def update(self, tracks: Dict[int, Track]) -> None:
        active_ids = set(tracks.keys())

        for tid, track in tracks.items():
            side = _side_of_line(track.centroid, self.a, self.b)
            prev = self._last_side.get(tid)
            self._last_side[tid] = side

            if prev is None:
                continue
            if prev <= 0 < side:
                self._register_cross(positive_direction=True)
            elif prev >= 0 > side:
                self._register_cross(positive_direction=False)

        for tid in list(self._last_side):
            if tid not in active_ids:
                del self._last_side[tid]

    def _register_cross(self, positive_direction: bool) -> None:
        going_in = positive_direction != self.invert
        if going_in:
            self.count_in += 1
        else:
            self.count_out += 1

    def reset(self) -> None:
        self.count_in = 0
        self.count_out = 0
        self._last_side.clear()

"""
Session analytics and export.

Records a lightweight time series of the anonymous counts produced during a run
and exports it to CSV/JSON. Only aggregate numbers are stored — never images,
never identities. This is the data a customer actually buys: footfall over time,
peak occupancy, dwell.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import List, Optional


@dataclass
class Sample:
    timestamp: str          # ISO-8601 UTC
    frame_index: int
    present: int            # people visible in this frame
    entered: int            # cumulative "in" crossings so far
    exited: int             # cumulative "out" crossings so far
    occupancy: int          # net inside


@dataclass
class SessionAnalytics:
    source: str = ""
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    samples: List[Sample] = field(default_factory=list)
    _dwell_frames: dict = field(default_factory=dict)  # track_id -> frames seen

    def record(
        self,
        frame_index: int,
        present: int,
        entered: int,
        exited: int,
        occupancy: int,
        track_ids: Optional[List[int]] = None,
    ) -> None:
        self.samples.append(
            Sample(
                timestamp=datetime.now(timezone.utc).isoformat(),
                frame_index=frame_index,
                present=present,
                entered=entered,
                exited=exited,
                occupancy=occupancy,
            )
        )
        if track_ids:
            for tid in track_ids:
                self._dwell_frames[tid] = self._dwell_frames.get(tid, 0) + 1

    # --- summary metrics ---------------------------------------------------

    @property
    def peak_present(self) -> int:
        return max((s.present for s in self.samples), default=0)

    @property
    def avg_present(self) -> float:
        return round(mean(s.present for s in self.samples), 2) if self.samples else 0.0

    @property
    def total_entered(self) -> int:
        return self.samples[-1].entered if self.samples else 0

    @property
    def total_exited(self) -> int:
        return self.samples[-1].exited if self.samples else 0

    @property
    def unique_seen(self) -> int:
        return len(self._dwell_frames)

    def avg_dwell_seconds(self, fps: float) -> float:
        if not self._dwell_frames or fps <= 0:
            return 0.0
        return round(mean(self._dwell_frames.values()) / fps, 2)

    def summary(self, fps: float = 0.0) -> dict:
        return {
            "source": self.source,
            "started_at": self.started_at,
            "frames": len(self.samples),
            "peak_present": self.peak_present,
            "avg_present": self.avg_present,
            "total_entered": self.total_entered,
            "total_exited": self.total_exited,
            "final_occupancy": self.samples[-1].occupancy if self.samples else 0,
            "unique_people_seen": self.unique_seen,
            "avg_dwell_seconds": self.avg_dwell_seconds(fps) if fps else None,
        }

    # --- export ------------------------------------------------------------

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["timestamp", "frame_index", "present", "entered", "exited", "occupancy"],
            )
            writer.writeheader()
            for s in self.samples:
                writer.writerow(asdict(s))
        return path

    def to_json(self, path: str | Path, fps: float = 0.0) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(fps),
            "samples": [asdict(s) for s in self.samples],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

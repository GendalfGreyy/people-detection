"""
Object tracking for people counting.

``PersonTracker`` wraps Supervision's ByteTrack for production use.
``CentroidTracker`` remains for lightweight unit tests without GPU weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import supervision as sv

from .detector import Detection


@dataclass
class Track:
    track_id: int
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    confidence: float
    missed: int = 0
    age: int = 1
    history: List[Tuple[float, float]] = field(default_factory=list)


class PersonTracker:
    """
    ByteTrack-based tracker from Supervision.

    Produces ``sv.Detections`` with stable ``tracker_id`` values for line
    counting, dwell analytics, and visualization.
    """

    def __init__(
        self,
        frame_rate: float = 30.0,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
    ) -> None:
        self._tracker = sv.ByteTrack(
            frame_rate=frame_rate,
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
        )
        self._seen_ids: set[int] = set()

    def update(self, detections: sv.Detections) -> sv.Detections:
        tracked = self._tracker.update_with_detections(detections)
        if tracked.tracker_id is not None:
            self._seen_ids.update(int(tid) for tid in tracked.tracker_id)
        return tracked

    @property
    def unique_ids_seen(self) -> int:
        return len(self._seen_ids)

    @property
    def total_ids_created(self) -> int:
        return len(self._seen_ids)


class CentroidTracker:
    """
    Minimal centroid tracker for unit tests and simple scenes.

    Parameters
    ----------
    max_missed:
        Frames a track may go unmatched before it is dropped.
    max_distance:
        Maximum pixel distance for a detection to match an existing track.
    """

    def __init__(self, max_missed: int = 30, max_distance: float = 120.0) -> None:
        self.max_missed = max_missed
        self.max_distance = max_distance
        self._next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: List[Detection]) -> Dict[int, Track]:
        if not self.tracks:
            for det in detections:
                self._register(det)
            return self.tracks

        if not detections:
            for tid in list(self.tracks):
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]
            return self.tracks

        track_ids = list(self.tracks.keys())
        track_centroids = np.array([self.tracks[t].centroid for t in track_ids])
        det_centroids = np.array([d.centroid for d in detections])

        dists = np.linalg.norm(
            track_centroids[:, None, :] - det_centroids[None, :, :], axis=2
        )

        assigned_tracks: set[int] = set()
        assigned_dets: set[int] = set()

        for _ in range(min(len(track_ids), len(detections))):
            idx = np.unravel_index(np.argmin(dists), dists.shape)
            row, col = int(idx[0]), int(idx[1])
            if dists[row, col] > self.max_distance:
                break
            if row in assigned_tracks or col in assigned_dets:
                dists[row, col] = np.inf
                continue
            tid = track_ids[row]
            self._update_track(tid, detections[col])
            assigned_tracks.add(row)
            assigned_dets.add(col)
            dists[row, :] = np.inf
            dists[:, col] = np.inf

        for i, tid in enumerate(track_ids):
            if i not in assigned_tracks:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]

        for j, det in enumerate(detections):
            if j not in assigned_dets:
                self._register(det)

        return self.tracks

    def _register(self, det: Detection) -> None:
        track = Track(
            track_id=self._next_id,
            centroid=det.centroid,
            bbox=det.bbox,
            confidence=det.confidence,
            history=[det.centroid],
        )
        self.tracks[self._next_id] = track
        self._next_id += 1

    def _update_track(self, tid: int, det: Detection) -> None:
        track = self.tracks[tid]
        track.centroid = det.centroid
        track.bbox = det.bbox
        track.confidence = det.confidence
        track.missed = 0
        track.age += 1
        track.history.append(det.centroid)
        if len(track.history) > 64:
            track.history.pop(0)

    @property
    def total_ids_created(self) -> int:
        return self._next_id - 1

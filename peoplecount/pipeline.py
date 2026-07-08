"""
Detection pipeline — YOLO + Supervision tracking and smoothing.

Tuned for the ESP ``best.pt`` Character checkpoint (conf/imgsz match the
ESP overlay apps). Detections are tracked with ByteTrack and smoothed across
frames for stable boxes in video.
"""

from __future__ import annotations

import supervision as sv

from .detector import PersonDetector


class DetectionPipeline:
    """Detect → track → smooth, returning stable ``sv.Detections`` per frame."""

    def __init__(
        self,
        weights: str | None = None,
        conf: float = 0.20,
        iou: float = 0.50,
        imgsz: int = 960,
        device: str | None = None,
        frame_rate: float = 30.0,
        smooth_length: int = 5,
    ) -> None:
        self.detector = PersonDetector(
            weights=weights, conf=conf, iou=iou, imgsz=imgsz, device=device
        )
        self._tracker = sv.ByteTrack(
            frame_rate=frame_rate,
            track_activation_threshold=conf,
            lost_track_buffer=30,
            minimum_matching_threshold=0.75,
            minimum_consecutive_frames=1,
        )
        self._smoother = sv.DetectionsSmoother(length=smooth_length)
        self._frame_rate = frame_rate

    @property
    def weights(self):
        return self.detector.weights

    @property
    def class_names(self) -> dict[int, str]:
        return self.detector.class_names

    def set_frame_rate(self, fps: float) -> None:
        if fps > 0 and fps != self._frame_rate:
            self._frame_rate = fps
            self._tracker = sv.ByteTrack(
                frame_rate=fps,
                track_activation_threshold=self.detector.conf,
                lost_track_buffer=30,
                minimum_matching_threshold=0.75,
                minimum_consecutive_frames=1,
            )

    def warmup(self) -> None:
        self.detector.warmup()

    def process(self, frame) -> sv.Detections:
        detections = self.detector.detect(frame)
        tracked = self._tracker.update_with_detections(detections)
        if len(tracked) == 0 or tracked.tracker_id is None:
            return tracked
        return self._smoother.update_with_detections(tracked)

    @property
    def unique_ids_seen(self) -> set[int]:
        seen: set[int] = set()
        for tracks in (
            self._tracker.tracked_tracks,
            self._tracker.lost_tracks,
            self._tracker.removed_tracks,
        ):
            for track in tracks:
                if hasattr(track, "external_track_id") and track.external_track_id is not None:
                    seen.add(int(track.external_track_id))
        return seen

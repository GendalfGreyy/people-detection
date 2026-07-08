"""
PeopleCount — privacy-first people detection & counting.

A clean, sellable computer-vision toolkit that detects and counts people
in images, videos, folders and live camera feeds. It never identifies
individuals: no faces are matched, no identities are stored.

Modules:
    detector   — YOLO + Supervision detections (ESP weights by default).
    pipeline   — detect → ByteTrack → DetectionsSmoother.
    tracker    — ByteTrack tracker for stable IDs.
    counter    — Supervision LineZone in/out counter and occupancy.
    analytics  — session statistics and CSV/JSON export.
    privacy    — optional face blurring and no-image-retention controls.
    sources    — frame sources (image, video, folder, webcam).
    visualize  — bounding boxes and on-screen HUD.
"""

__version__ = "1.0.0"
__all__ = [
    "detector",
    "tracker",
    "counter",
    "analytics",
    "privacy",
    "sources",
    "visualize",
]

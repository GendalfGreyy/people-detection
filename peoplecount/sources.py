"""
Frame sources.

Uniform iterator interface over images, videos, mixed folders, and webcam.
Each source yields (frame_index, frame, is_last) tuples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS

Frame = Tuple[int, np.ndarray, bool]


class Source:
    """Base class. Subclasses implement __iter__ and expose `fps` and `size`."""

    fps: float = 0.0
    size: Tuple[int, int] = (0, 0)  # (width, height)
    kind: str = "unknown"
    current_name: str = ""
    current_media_kind: str = "image"

    def __iter__(self) -> Iterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError


class ImageSource(Source):
    kind = "image"
    current_media_kind = "image"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        img = cv2.imread(str(self.path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {self.path}")
        self._img = img
        self.size = (img.shape[1], img.shape[0])
        self.fps = 0.0
        self.current_name = self.path.name

    def __iter__(self) -> Iterator[Frame]:
        yield 0, self._img, True


class FolderSource(Source):
    """Iterate images and videos inside a folder."""

    kind = "folder"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.files = sorted(
            p for p in self.path.iterdir()
            if p.is_file() and p.suffix.lower() in MEDIA_EXTS
        )
        if not self.files:
            raise FileNotFoundError(f"No images or videos found in folder: {self.path}")
        self._probe_size()

    def _probe_size(self) -> None:
        for item in self.files:
            if item.suffix.lower() in IMAGE_EXTS:
                img = cv2.imread(str(item))
                if img is not None:
                    self.size = (img.shape[1], img.shape[0])
                    return
            cap = cv2.VideoCapture(str(item))
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                self.size = (w, h)
                cap.release()
                return

    def __iter__(self) -> Iterator[Frame]:
        frame_index = 0
        last_file_idx = len(self.files) - 1

        for file_idx, item in enumerate(self.files):
            ext = item.suffix.lower()
            is_last_file = file_idx == last_file_idx
            self.current_name = item.name

            if ext in IMAGE_EXTS:
                self.current_media_kind = "image"
                self.fps = 0.0
                img = cv2.imread(str(item))
                if img is None:
                    continue
                yield frame_index, img, is_last_file
                frame_index += 1
                continue

            self.current_media_kind = "video"
            cap = cv2.VideoCapture(str(item))
            if not cap.isOpened():
                continue
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.size = (w, h)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            video_frame = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                video_frame += 1
                is_last_frame = video_frame >= frame_count if frame_count > 0 else False
                is_last = is_last_file and is_last_frame
                yield frame_index, frame, is_last
                frame_index += 1
            cap.release()


class VideoSource(Source):
    kind = "video"
    current_media_kind = "video"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.current_name = self.path.name
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.size = (w, h)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            nxt_ok = self.cap.get(cv2.CAP_PROP_POS_FRAMES) < self.frame_count
            yield i, frame, not nxt_ok
            i += 1
        self.cap.release()


class WebcamSource(Source):
    kind = "webcam"
    current_media_kind = "video"
    current_name = "webcam.mp4"

    def __init__(self, index: int = 0) -> None:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {index}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.size = (w, h)

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield i, frame, False
            i += 1
        self.cap.release()


def open_source(target: str) -> Source:
    """
    Resolve a CLI argument into a Source.

      "webcam" or "0","1",...  -> WebcamSource
      a directory              -> FolderSource (images + videos)
      an image file            -> ImageSource
      a video file             -> VideoSource
    """
    if target == "webcam":
        return WebcamSource(0)
    if target.isdigit():
        return WebcamSource(int(target))

    path = Path(target)
    if path.is_dir():
        return FolderSource(path)
    if not path.exists():
        raise FileNotFoundError(f"Source not found: {target}")
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return ImageSource(path)
    if ext in VIDEO_EXTS:
        return VideoSource(path)
    raise ValueError(f"Unsupported file type: {ext}")

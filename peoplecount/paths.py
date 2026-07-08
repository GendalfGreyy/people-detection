"""Resolve model weight paths, including the fine-tuned ESP checkpoint."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
ESP_WEIGHTS = Path("/Users/alex/Documents/vscode/esp/best.pt")
DEFAULT_INPUT_DIR = PROJECT_ROOT / "input"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


def resolve_weights(weights: str | Path | None = None) -> Path:
    """
    Return an existing weights file.

    Search order:
      1. Explicit path from the caller.
      2. ``weights/best.pt`` inside this project (symlink to ESP by default).
      3. ``best.pt`` in the ESP project directory.
    """
    if weights is not None:
        candidate = Path(weights).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Weights not found: {candidate}")

    for candidate in (DEFAULT_WEIGHTS, ESP_WEIGHTS):
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "No weights found. Place a checkpoint at weights/best.pt or pass --weights."
    )

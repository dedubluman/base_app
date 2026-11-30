"""Shared paths and helpers for the underwater skin-protect grade pipeline."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/claude-0/-home-user-base-app/adc5156f-1574-51ce-ad8b-11de576aa5bc/scratchpad/work")
UPLOADS = Path("/root/.claude/uploads/adc5156f-1574-51ce-ad8b-11de576aa5bc")
VIDEO = UPLOADS / "d1d6eb44-player_export.mov"
OUT_DIR = REPO / "output"

FRAMES = WORK / "frames_png"          # decoded source frames (RGB, full range)
SAM_FRAMES = WORK / "sam_frames"      # JPEG copies for SAM
MASKS = WORK / "masks"                # per-stage mask caches
DIAG = WORK / "diag"                  # diagnostic images

# Reference pairs: (ungraded still, graded still). Both are stills of the same
# frame of the source video; graded stills are exported at 1097x960.
REF_PAIRS = [
    ("7d502aa3-image.jpg", "5f523a7f-image.jpg"),   # diver + selfie stick
    ("6dc53f42-image.jpg", "3f4922fd-image.jpg"),   # selfie, close to camera
    ("dfce0979-image.jpg", "76b03eca-image.jpg"),   # diver deep, bubbles
]


def frame_path(i: int) -> Path:
    return FRAMES / f"{i:05d}.png"

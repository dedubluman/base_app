"""Shared paths and small helpers for the fish grade pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
INPUT = ROOT / "input" / "fish.mov"
REFS = {"rocks": ROOT / "refs" / "ref_rocks.jpg", "sand": ROOT / "refs" / "ref_sand.jpg"}
OUT = ROOT / "output" / "fish_graded_9x16.mp4"

STAB = WORK / "stab"
STAB_FRAMES = STAB / "frames"      # stabilized + denoised, 16-bit RGB PNG
VALID_DIR = STAB / "valid"         # per-frame valid (non-border) mask
SAM_DIR = WORK / "sam"
MASK_DIR = WORK / "masks"          # soft alpha PNG (8-bit, ROI-cropped npz) per frame
W, H, N, FPS = 3840, 3360, 135, 15


def frame_path(i: int) -> Path:
    return STAB_FRAMES / f"{i:04d}.png"


def load_frame_u16(i: int) -> np.ndarray:
    """RGB uint16 (H, W, 3) of stabilized+denoised frame i."""
    bgr = cv2.imread(str(frame_path(i)), cv2.IMREAD_UNCHANGED)
    return bgr[..., ::-1].copy()


def load_frame_f32(i: int, roi=None) -> np.ndarray:
    """RGB float32 0..1; roi = (x0, y0, x1, y1) crops first."""
    a = load_frame_u16(i)
    if roi is not None:
        x0, y0, x1, y1 = roi
        a = a[y0:y1, x0:x1]
    return a.astype(np.float32) / 65535.0


def load_valid_rects() -> np.ndarray:
    return np.array(json.loads((STAB / "valid_rects.json").read_text())["rects"], dtype=np.int32)


def set_threads():
    n = os.cpu_count() or 4
    cv2.setNumThreads(n)
    return n

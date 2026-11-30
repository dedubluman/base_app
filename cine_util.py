"""Shared helpers: frame access, mask I/O and QC overlays."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
FRAMES_NPY = REPO / "work" / "frames_u8.npy"
MROOT = REPO / "masks" / "dive_cine"

CLASS_COLORS = {            # RGB, for QC overlays only
    "body": (255, 220, 0),
    "skin": (255, 120, 40),
    "shorts": (60, 255, 120),
    "gear": (255, 0, 255),
    "stick": (80, 140, 255),
    "hair": (255, 255, 255),
    "fins": (0, 255, 255),
}


_frames = None


def frames():
    global _frames
    if _frames is None:
        _frames = np.load(FRAMES_NPY, mmap_mode="r")
    return _frames


def frame(i: int) -> np.ndarray:
    return np.asarray(frames()[i])


def read_mask(path) -> np.ndarray | None:
    m = cv2.imread(str(path), 0)
    return None if m is None else m > 127


def overlay(img: np.ndarray, masks: dict, alpha: float = 0.4, outline: bool = True,
            label: str | None = None) -> np.ndarray:
    out = img.astype(np.float32).copy()
    for cls, m in masks.items():
        if m is None or not m.any():
            continue
        col = np.array(CLASS_COLORS.get(cls, (255, 255, 255)), np.float32)
        out[m] = out[m] * (1 - alpha) + col * alpha
    out = out.astype(np.uint8)
    if outline:
        for cls, m in masks.items():
            if m is None or not m.any():
                continue
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cs, -1, CLASS_COLORS.get(cls, (255, 255, 255)), 1)
    if label:
        cv2.putText(out, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    return out


def sheet(tiles: list[np.ndarray], ncols: int, scale: float = 1.0) -> np.ndarray:
    if scale != 1.0:
        tiles = [cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in tiles]
    h, w = tiles[0].shape[:2]
    rows = []
    for r in range(0, len(tiles), ncols):
        row = tiles[r:r + ncols]
        row += [np.zeros_like(tiles[0])] * (ncols - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def save_rgb(path, img):
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

#!/usr/bin/env python3
"""Cinematic underwater grade (deep teal / midnight navy / golden sun) driven by
SAM 3.1 part masks, reframed to 1920x1080 and encoded as H.264 MP4.

Inputs
    inputs/<stem>.mov                    source clip
    masks/<stem>__<part>/subject/NNNNN.png   0/255 masks, source resolution
        parts: body (diver incl. gear), skin, shorts, gear (mask+snorkel),
               watch, stick   (any missing part is treated as empty)

Everything is deterministic image processing: no generative step.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

REPO = Path(__file__).resolve().parent
OUT_W, OUT_H = 1920, 1080


def hex2rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


# --- palette (gamma-encoded sRGB/Rec.709-ish 0..1) ---------------------------
WATER_RAMP_Y = np.array([0.00, 0.10, 0.24, 0.40, 0.58, 0.76, 0.90, 1.00], np.float32)
WATER_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#020B14",  # abyss
    "#061D32",  # deep navy
    "#082B45",  # midnight blue
    "#075365",  # deep teal
    "#087F89",  # cinematic teal
    "#2DA9AD",  # luminous turquoise
    "#48C5C4",  # surface cyan
    "#CFF5EC",  # sun-lit surface
]])
SKIN_RAMP_Y = np.array([0.00, 0.12, 0.30, 0.55, 0.80, 1.00], np.float32)
SKIN_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#07141C",  # shadow, melts into the water
    "#3A2B26",  # warm deep shadow
    "#8E5F47",  # bronze shadow-mid
    "#D49A72",  # approved natural bronze (mid)
    "#F0C79A",  # warm highlight
    "#FFE9C4",  # champagne gold highlight
]])
SHORTS_RAMP_Y = np.array([0.00, 0.20, 0.45, 0.75, 1.00], np.float32)
SHORTS_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#030A18", "#0A2347", "#17407A", "#3A71B0", "#9FC4E4",
]])
GEAR_RAMP_Y = np.array([0.0, 0.25, 0.6, 1.0], np.float32)
GEAR_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#02070C", "#0B151D", "#2A3A45", "#8FA6B2",
]])


def ramp(y: np.ndarray, xs: np.ndarray, cs: np.ndarray) -> np.ndarray:
    y = np.clip(y, 0, 1)
    out = np.empty(y.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(y, xs, cs[:, c])
    return out


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def smoothstep(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


# --- IO ----------------------------------------------------------------------
def decode(path: Path, w: int, h: int):
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "fatal", "-i", str(path), "-fps_mode", "passthrough",
         "-vf", "scale=in_range=tv:in_color_matrix=bt709,format=rgb24",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    proc.wait()


def load_mask(part: str, stem: str, i: int, shape) -> np.ndarray:
    p = REPO / "masks" / f"{stem}__{part}" / "subject" / f"{i:05d}.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros(shape, np.float32)
    return (m > 127).astype(np.float32)

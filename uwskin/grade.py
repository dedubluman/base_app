"""Grade application: global (water + gear) transform fitted from the references."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class GlobalGrade:
    def __init__(self, path):
        d = json.load(open(path))
        self.mode = d["mode"]
        self.M = np.array(d["M"], np.float32)
        self.b = np.array(d["b"], np.float32)
        self.knots = np.array(d["knots"], np.float32)
        self.curves = np.array(d["curves"], np.float32)
        self.S = np.array(d["S"], np.float32) if "S" in d else None
        self.G = d.get("G")
        self.c = np.array(d["c"], np.float32) if "c" in d else None
        self._field_cache = {}

    def field(self, H, W):
        key = (H, W)
        if key not in self._field_cache and self.c is not None:
            xx, yy = np.meshgrid(np.linspace(-1, 1, W, dtype=np.float32), np.linspace(0, 1, H, dtype=np.float32))
            x2 = xx * xx
            B = np.stack([yy, yy * yy, yy ** 3, x2, x2 * yy, x2 * x2, x2 * yy * yy], -1)
            self._field_cache[key] = (B @ self.c).astype(np.float32)
        if key not in self._field_cache:
            xn = np.linspace(0, self.G - 1, W, dtype=np.float32)
            yn = np.linspace(0, self.G - 1, H, dtype=np.float32)
            mx, my = np.meshgrid(xn, yn)
            self._field_cache[key] = cv2.remap(self.S, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return self._field_cache[key]

    def __call__(self, rgb):
        """rgb float32 HxWx3 in 0..1 -> float32 HxWx3 in 0..1"""
        H, W = rgb.shape[:2]
        gain = np.exp(self.field(H, W))[..., None]
        x = rgb * gain if self.mode == "pre" else rgb
        u = x @ self.M.T + self.b
        y = np.empty_like(u)
        for c in range(3):
            y[..., c] = np.interp(u[..., c], self.knots, self.curves[c])
        if self.mode != "pre":
            y = y * gain
        return np.clip(y, 0, 1)


def protect_highlights(out, src, lo=0.82, hi=0.98):
    """Near-white SOURCE pixels (sun disc, specular glints) must stay clean: the
    curves were fitted on water and map white to pink. Desaturate the graded
    pixel toward its own luma by how white the source is (min channel)."""
    t = np.clip((src.min(-1) - lo) / (hi - lo), 0, 1)
    w = (t * t * (3 - 2 * t))[..., None]
    y = (out @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    return out * (1 - w) + y * w

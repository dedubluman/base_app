"""Reference-matched cinematic grade with mask-driven secondaries.

    y0 = g(x, y) * T(x)                       global look fitted on the reference pairs
    y  = y0 + sum_c w_c * (C_c(y0) - y0)      per-class corrections (skin, shorts, ...)
    y += glow                                 tracked, luma-keyed warm highlight window

All class weights come from SAM 3.1 alphas (cine_final.py). There is no
separate mask for the diving mask / snorkel: dark neutral pixels inside the
body alpha are handled by a colour key (skin warmth), not by a mask object.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import cine_fit

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def apply_lut(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Trilinear 3D LUT, lut[r,g,b] -> RGB. x float32 (H,W,3) in 0..1."""
    n = lut.shape[0]
    h, w = x.shape[:2]
    p = np.clip(x.reshape(-1, 3), 0, 1) * (n - 1)
    i0 = np.minimum(p.astype(np.int32), n - 2)
    f = (p - i0).astype(np.float32)
    flat = lut.reshape(-1, 3)
    out = np.zeros((p.shape[0], 3), np.float32)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                wgt = (f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1]) \
                      * (f[:, 2] if db else 1 - f[:, 2])
                idx = ((i0[:, 0] + dr) * n + (i0[:, 1] + dg)) * n + (i0[:, 2] + db)
                out += wgt[:, None] * flat[idx]
    return out.reshape(h, w, 3)


def lab_b(x: np.ndarray) -> np.ndarray:
    """b* (yellow-blue) of float RGB 0..1 image, ~ -100..100."""
    return cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 2]


@dataclass
class ClassCorr:
    A: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))

    def __call__(self, y: np.ndarray) -> np.ndarray:
        return np.clip(y @ self.A.T + self.t, 0, 1)

    def to_json(self):
        return {"A": self.A.tolist(), "t": self.t.tolist()}

    @staticmethod
    def from_json(d):
        return ClassCorr(np.array(d["A"], np.float32), np.array(d["t"], np.float32))


def fit_affine(X: np.ndarray, Y: np.ndarray, lam: float = 0.05) -> ClassCorr:
    """Ridge affine map X -> Y pulled toward identity. lam is relative to the
    sample count, so it keeps its meaning for small classes."""
    n = len(X)
    A1 = np.hstack([X, np.ones((n, 1), np.float32)])
    prior = np.vstack([np.eye(3), np.zeros((1, 3))])
    R = np.diag([lam, lam, lam, lam * 0.2]) * n
    sol = np.linalg.solve(A1.T @ A1 + R, A1.T @ Y + R @ prior)
    return ClassCorr(sol[:3].T.astype(np.float32), sol[3].astype(np.float32))


class Grade:
    def __init__(self, base: cine_fit.Grade, corr: dict[str, ClassCorr], glow: dict | None = None):
        self.base = base
        self.lut = base.bake_lut(33)
        self.corr = corr
        self.glow = glow or {}
        self._gain = {}

    # ------------------------------------------------------------ serialisation
    def save(self, path: Path):
        path = Path(path)
        np.savez(path.with_suffix(".npz"), poly=self.base.poly, lut=self.base.lut,
                 gain_c=self.base.gain_c, basis_mean=self.base.basis_mean)
        path.with_suffix(".json").write_text(json.dumps(
            {"corr": {k: v.to_json() for k, v in self.corr.items()}, "glow": self.glow}, indent=1))

    @staticmethod
    def load(path: Path) -> "Grade":
        path = Path(path)
        z = np.load(path.with_suffix(".npz"))
        base = cine_fit.Grade(z["poly"], z["lut"], z["gain_c"], basis_mean=z["basis_mean"])
        d = json.loads(path.with_suffix(".json").read_text())
        return Grade(base, {k: ClassCorr.from_json(v) for k, v in d["corr"].items()}, d.get("glow"))

    # ------------------------------------------------------------------ stages
    def global_look(self, x: np.ndarray) -> np.ndarray:
        h, w = x.shape[:2]
        if (h, w) not in self._gain:
            self._gain[(h, w)] = self.base.gain(h, w)
        return np.clip(apply_lut(x, self.lut) * self._gain[(h, w)], 0, 1)

    def skin_key(self, x: np.ndarray) -> np.ndarray:
        """Warmth of the ORIGINAL pixel: ~1 for skin, ~0 for neutral-dark things
        (hair, mask, snorkel, watch, deep shadow) inside the body alpha."""
        b = cv2.GaussianBlur(lab_b(x), (0, 0), 1.0)
        return smoothstep(3.0, 8.0, b).astype(np.float32)

    def secondaries(self, x: np.ndarray, y0: np.ndarray, a: dict) -> np.ndarray:
        key = self.skin_key(x)
        bx = np.clip(a["body"] - a["shorts"], 0, 1)      # body alpha includes the shorts
        w = {"skin": bx * key, "dark": bx * (1 - key),
             "shorts": a["shorts"], "stick": a["stick"], "fins": a["fins"]}
        y = y0.copy()
        for c, wc in w.items():
            if c in self.corr and wc.max() > 0:
                y += wc[..., None] * (self.corr[c](y0) - y0)
        return np.clip(y, 0, 1)

    def glow_window(self, x: np.ndarray, y: np.ndarray, a: dict, head: tuple[float, float] | None):
        g = self.glow
        if not g or head is None or g.get("strength", 0) <= 0:
            return y
        h, w = x.shape[:2]
        cx, cy = head
        u = (np.arange(w, dtype=np.float32)[None, :] - cx) / (g["sx"] * w)
        v = (np.arange(h, dtype=np.float32)[:, None] - cy) / (g["sy"] * h)
        rad = np.exp(-0.5 * (u * u + v * v))
        lum = x @ LUMA
        key = smoothstep(g["lo"], g["hi"], cv2.GaussianBlur(lum, (0, 0), 3))
        env = 1.0 - np.max(np.stack([a["body"], a["shorts"], a["stick"], a["fins"]]), 0)
        env = cv2.GaussianBlur(env, (0, 0), 6)      # soft, never hugs the silhouette
        wgt = (g["strength"] * rad * key * env)[..., None]
        tint = np.array(g["rgb"], np.float32)
        return np.clip(y + wgt * (tint - y) * (0.35 + 0.65 * (y @ LUMA)[..., None]), 0, 1)

    def __call__(self, x: np.ndarray, alphas: dict, head=None) -> np.ndarray:
        y0 = self.global_look(x)
        y = self.secondaries(x, y0, alphas)
        return self.glow_window(x, y, alphas, head)

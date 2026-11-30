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


def _gf(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.boxFilter(I, -1, k), cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(I * p, -1, k) - mI * mp
    var = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def chroma_clean(x: np.ndarray, r: int = 3, eps: float = 2.5e-3) -> np.ndarray:
    """The source is 4:2:0: chroma is half resolution and bilinearly smeared across luma
    edges, which the grade's saturation boost turns into magenta / green / cyan fringes on
    high-contrast stripes. Re-fit Cb/Cr to the full-resolution luma with a guided filter
    (chroma edges follow luma edges); luma itself is untouched."""
    y = (x @ LUMA).astype(np.float32)
    cb = ((x[..., 2] - y) / 1.8556).astype(np.float32)
    cr = ((x[..., 0] - y) / 1.5748).astype(np.float32)
    cb, cr = _gf(y, cb, r, eps), _gf(y, cr, r, eps)
    rr = y + 1.5748 * cr
    bb = y + 1.8556 * cb
    gg = (y - 0.2126 * rr - 0.0722 * bb) / 0.7152
    return np.clip(np.stack([rr, gg, bb], -1), 0, 1).astype(np.float32)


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


@dataclass
class ToneCorr:
    """Quantile-matched luma curve (scales RGB, keeps chroma ratios) followed by a
    rotation / scaling of the chroma vector about the grey axis."""
    lx: np.ndarray
    ly: np.ndarray
    hue: float = 0.0          # radians
    sat: float = 1.0

    def __post_init__(self):
        g = np.linspace(0, 1, 513, dtype=np.float32)
        self._lut = np.interp(g, self.lx, self.ly).astype(np.float32)

    def curve(self, L: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(L, 0, 1), np.linspace(0, 1, 513, dtype=np.float32), self._lut)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        L = y @ LUMA
        L2 = self.curve(L)
        y1 = y * (L2 / np.maximum(L, 1e-4))[..., None]
        c = y1 - (y1 @ LUMA)[..., None]
        if self.hue != 0.0 or self.sat != 1.0:
            k = np.ones(3, np.float32) / np.sqrt(3.0)
            ct, st = np.cos(self.hue), np.sin(self.hue)
            kxc = np.cross(k, c)
            c = (c * ct + kxc * st + k * (c @ k)[..., None] * (1 - ct)) * self.sat
        y2 = L2[..., None] + c
        y2 += (L2 - y2 @ LUMA)[..., None]
        return np.clip(y2, 0, 1)

    def to_json(self):
        return {"type": "tone", "lx": self.lx.tolist(), "ly": self.ly.tolist(), "hue": float(self.hue),
                "sat": float(self.sat)}

    @staticmethod
    def from_json(d):
        return ToneCorr(np.array(d["lx"], np.float32), np.array(d["ly"], np.float32), d["hue"], d["sat"])


def _hue_angle(rgb: np.ndarray) -> np.ndarray:
    """Chroma angle (radians) of RGB rows, in BT.709 Cb/Cr space."""
    y = rgb @ LUMA
    cb = (rgb[:, 2] - y) / 1.8556
    cr = (rgb[:, 0] - y) / 1.5748
    return np.arctan2(cr, cb), np.hypot(cb, cr)


def fit_tone(Xs: list, Ys: list, shrink: float = 0.0, chroma: bool = True) -> ToneCorr:
    """Xs / Ys: lists (one entry per pair) of (n,3) class pixels before / after (reference)."""
    qs = [1, 5, 15, 30, 50, 70, 85, 95, 99]
    lx = np.mean([np.percentile(x @ LUMA, qs) for x in Xs], 0)
    ly = np.mean([np.percentile(y @ LUMA, qs) for y in Ys], 0)
    ly = (1 - shrink) * ly + shrink * lx
    lx = np.concatenate([[0.0], lx, [1.0]]).astype(np.float32)
    ly = np.concatenate([[0.0], ly, [1.0]]).astype(np.float32)
    ly = np.maximum.accumulate(ly)
    tc = ToneCorr(lx, ly)
    if chroma:
        X = np.concatenate([tc(x) for x in Xs]); Y = np.concatenate(Ys)
        ax, mx = _hue_angle(X); ay, my = _hue_angle(Y)
        d = np.angle(np.mean(np.exp(1j * (ay - ax))))
        tc.hue = float(d * (1 - shrink)); tc.sat = float(1 + (np.mean(my) / max(np.mean(mx), 1e-4) - 1) * (1 - shrink))
    return tc


@dataclass
class SkinLine:
    """Hue-locked skin recolour. Luma is tone-mapped by a (lightly shrunk) quantile curve;
    chroma is pulled toward the reference's skin line, i.e. the chroma the reference gives
    skin at that luma. Luma carries all the texture (caustic stripes, folds); chroma comes
    from the line, so teal-green shadows and chroma-subsampling fringes cannot survive."""
    lx: np.ndarray            # luma curve knots in
    ly: np.ndarray            # luma curve knots out
    lb: np.ndarray            # skin-line luma bins (output luma)
    cb: np.ndarray            # skin-line Cb at those luma bins
    cr: np.ndarray            # skin-line Cr
    kappa: float = 0.85       # how far chroma is pulled to the line (1 = fully locked)
    src: str = "base"         # "base": input is the base-graded pixel; "orig": the source pixel

    def __post_init__(self):
        self._g = np.linspace(0, 1, 513, dtype=np.float32)
        self._lut = np.interp(self._g, self.lx, self.ly).astype(np.float32)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        L = y @ LUMA
        L2 = np.interp(np.clip(L, 0, 1), self._g, self._lut)
        yb = y * (L2 / np.maximum(L, 1e-4))[..., None]            # tone-mapped, base chroma kept
        cb0 = (yb[..., 2] - L2) / 1.8556
        cr0 = (yb[..., 0] - L2) / 1.5748
        att = np.clip(L2 / max(float(self.lb[1]), 1e-3), 0, 1).astype(np.float32)   # dark -> neutral
        cbl = np.interp(L2, self.lb, self.cb).astype(np.float32) * att
        crl = np.interp(L2, self.lb, self.cr).astype(np.float32) * att
        k = self.kappa
        cb1, cr1 = (1 - k) * cb0 + k * cbl, (1 - k) * cr0 + k * crl
        r = L2 + 1.5748 * cr1
        b = L2 + 1.8556 * cb1
        g = (L2 - 0.2126 * r - 0.0722 * b) / 0.7152
        return np.clip(np.stack([r, g, b], -1), 0, 1)

    def to_json(self):
        return {"type": "skinline", "lx": self.lx.tolist(), "ly": self.ly.tolist(), "lb": self.lb.tolist(),
                "cb": self.cb.tolist(), "cr": self.cr.tolist(), "kappa": self.kappa, "src": self.src}

    @staticmethod
    def from_json(d):
        f = lambda k: np.array(d[k], np.float32)
        return SkinLine(f("lx"), f("ly"), f("lb"), f("cb"), f("cr"), d["kappa"], d.get("src", "base"))


def fit_skinline(Xs: list, Ys: list, shrink: float = 0.0, kappa: float = 0.9, nbins: int = 10,
                 src: str = "base") -> SkinLine:
    """Xs: base-graded skin pixels per pair, Ys: reference skin pixels per pair."""
    qs = [1, 5, 15, 30, 50, 70, 85, 95, 99]
    lx = np.mean([np.percentile(x @ LUMA, qs) for x in Xs], 0)
    ly = np.mean([np.percentile(y @ LUMA, qs) for y in Ys], 0)
    ly = (1 - shrink) * ly + shrink * lx
    lx = np.concatenate([[0.0], lx, [1.0]]).astype(np.float32)
    ly = np.maximum.accumulate(np.concatenate([[0.0], ly, [1.0]]).astype(np.float32))
    Y = np.concatenate(Ys)
    L = Y @ LUMA
    cb = (Y[:, 2] - L) / 1.8556
    cr = (Y[:, 0] - L) / 1.5748
    edges = np.percentile(L, np.linspace(0, 100, nbins + 1))
    lb, cbb, crb = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (L >= a) & (L <= b)
        if sel.sum() > 50:
            lb.append(L[sel].mean()); cbb.append(cb[sel].mean()); crb.append(cr[sel].mean())
    lb = np.array(lb, np.float32); cbb = np.array(cbb, np.float32); crb = np.array(crb, np.float32)
    # extend flat to the ends so extrapolation stays on the line
    lb = np.concatenate([[0.0], lb, [1.0]]).astype(np.float32)
    cbb = np.concatenate([[cbb[0]], cbb, [cbb[-1]]]).astype(np.float32)
    crb = np.concatenate([[crb[0]], crb, [crb[-1]]]).astype(np.float32)
    return SkinLine(lx, ly, lb, cbb, crb, kappa, src)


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
            {"corr": {k: ({"type": "affine", **v.to_json()} if isinstance(v, ClassCorr) else v.to_json())
                      for k, v in self.corr.items()}, "glow": self.glow}, indent=1))

    @staticmethod
    def load(path: Path) -> "Grade":
        path = Path(path)
        z = np.load(path.with_suffix(".npz"))
        base = cine_fit.Grade(z["poly"], z["lut"], z["gain_c"], basis_mean=z["basis_mean"])
        d = json.loads(path.with_suffix(".json").read_text())
        def mk(v):
            t = v.get("type")
            return (ToneCorr.from_json(v) if t == "tone" else SkinLine.from_json(v) if t == "skinline"
                    else ClassCorr.from_json(v))
        corr = {k: mk(v) for k, v in d["corr"].items()}
        return Grade(base, corr, d.get("glow"))

    # ------------------------------------------------------------------ stages
    def global_look(self, x: np.ndarray) -> np.ndarray:
        h, w = x.shape[:2]
        if (h, w) not in self._gain:
            self._gain[(h, w)] = self.base.gain(h, w)
        return np.clip(apply_lut(x, self.lut) * self._gain[(h, w)], 0, 1)

    def skin_key(self, x: np.ndarray) -> np.ndarray:
        """Skin-ness of the ORIGINAL pixel inside the body alpha, from luma only (chroma is
        noisy at stripe edges and green in shadowed skin): everything except the darkest,
        near-black things (mask, snorkel, hair, watch, deep shadow) is skin. Thin dark
        valleys between bright caustic stripes (narrower than ~9 px, found by a grey closing)
        are ripple shading on lit skin, so they count as skin too. This is how the diving
        mask stays out of the skin grade without a separate mask."""
        lum = cv2.GaussianBlur(x @ LUMA, (0, 0), 1.2)
        closed = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        return np.maximum(smoothstep(0.17, 0.27, lum), smoothstep(0.30, 0.40, closed)).astype(np.float32)

    def secondaries(self, x: np.ndarray, y0: np.ndarray, a: dict) -> np.ndarray:
        key = self.skin_key(x)
        bx = np.clip(a["body"] - a["shorts"], 0, 1)      # body alpha includes the shorts
        w = {"skin": bx * key, "dark": bx * (1 - key),
             "shorts": a["shorts"], "stick": a["stick"], "fins": a["fins"]}
        y = y0.copy()
        for c, wc in w.items():
            if c not in self.corr or wc.max() <= 0:
                continue
            if c == "skin" and isinstance(self.corr[c], SkinLine) and self.corr[c].src == "orig":
                # skin: luma from the ORIGINAL pixel (texture exact), chroma from the skin
                # line, screen gradient on top; the colour-dependent LUT is bypassed
                h, w_ = x.shape[:2]
                tgt = np.clip(self.corr[c](x) * self._gain[(h, w_)], 0, 1)
            elif c == "skin":
                L = y0 @ LUMA
                Lc = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                Ladj = np.maximum(L, 0.40 * Lc)          # near-black slivers inside lit skin are not black
                tgt = self.corr[c](y0 * (Ladj / np.maximum(L, 1e-4))[..., None])
            else:
                tgt = self.corr[c](y0)
            y += wc[..., None] * (tgt - y0)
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
        x = chroma_clean(x)
        y0 = self.global_look(x)
        y = self.secondaries(x, y0, alphas)
        return self.glow_window(x, y, alphas, head)

"""The reference-matched look: background 3-D LUT + fish Lab transform + spatial gain map.

out = ( bg(frame) * (1 - alpha) + fish(frame) * alpha ) * gain(x, y)

* bg   : regularised 33^3 LUT fitted from paired pixels (sparse least squares with a
         Laplacian smoothness term and a polynomial prior for nodes without data).
* fish : Lab transform. Luma goes through a smooth tone curve but the fish's own
         high-frequency luma detail (scales, lateral line, eye) is carried over with the
         curve's local slope; chroma is a degree-2 polynomial of (L, a, b).
* gain : exp(polynomial(x, y)) in full-frame coordinates: the vignette / edge darkening a
         per-pixel colour LUT cannot represent.
"""
from __future__ import annotations

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

from fishgrade.common import W, H

N_LUT = 33
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# ------------------------------------------------------------------ 3-D LUT machinery
def tri_idx_w(x: np.ndarray, n: int = N_LUT):
    g = np.clip(x, 0, 1) * (n - 1)
    i0 = np.clip(np.floor(g).astype(np.int64), 0, n - 2)
    f = (g - i0).astype(np.float32)
    idx, w = [], []
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                wr = f[:, 0] if dr else 1 - f[:, 0]
                wg = f[:, 1] if dg else 1 - f[:, 1]
                wb = f[:, 2] if db else 1 - f[:, 2]
                idx.append(((i0[:, 0] + dr) * n + (i0[:, 1] + dg)) * n + (i0[:, 2] + db))
                w.append(wr * wg * wb)
    return np.stack(idx, 1), np.stack(w, 1)


def apply_lut(lut: np.ndarray, img: np.ndarray, chunk: int = 1 << 20) -> np.ndarray:
    n = lut.shape[0]
    flat = lut.reshape(-1, 3).astype(np.float32)
    px = img.reshape(-1, 3)
    out = np.empty_like(px)
    for s in range(0, len(px), chunk):
        idx, w = tri_idx_w(px[s:s + chunk], n)
        out[s:s + chunk] = np.einsum("mk,mkc->mc", w, flat[idx])
    return out.reshape(img.shape)


def _lap3d(n):
    L1 = sp.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n), format="csr")
    I = sp.identity(n, format="csr")
    return sp.vstack([sp.kron(sp.kron(L1, I), I), sp.kron(sp.kron(I, L1), I), sp.kron(sp.kron(I, I), L1)]).tocsr()


_LAP = {}


def poly_feats(x, deg):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    f = [np.ones_like(r), r, g, b]
    if deg >= 2:
        f += [r * r, g * g, b * b, r * g, r * b, g * b]
    if deg >= 3:
        f += [r ** 3, g ** 3, b ** 3, r * r * g, r * r * b, g * g * r, g * g * b, b * b * r, b * b * g, r * g * b]
    return np.stack(f, 1)


def fit_lut(X, Y, w=None, n=N_LUT, lam_s=4.0, lam_r=2e-3, prior_deg=2, iters=2):
    """X, Y: (m,3) paired RGB in 0..1. Returns lut (n,n,n,3)."""
    m = len(X)
    w = np.ones(m, np.float32) if w is None else w.astype(np.float32)
    # polynomial prior (ridge)
    F = poly_feats(X, prior_deg)
    coef = np.linalg.solve((F * w[:, None]).T @ F + 1e-3 * np.eye(F.shape[1]), (F * w[:, None]).T @ Y)
    g = np.linspace(0, 1, n, dtype=np.float32)
    nodes = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    v0 = np.clip(poly_feats(nodes, prior_deg) @ coef, 0, 1)
    idx, ww = tri_idx_w(X, n)
    rows = np.repeat(np.arange(m), 8)
    if n not in _LAP:
        _LAP[n] = _lap3d(n)
    L = _LAP[n]
    LtL = (L.T @ L).tocsr()
    robust = np.ones(m, np.float32)
    v = v0.copy()
    for it in range(iters):
        wt = (w * robust)
        D = sp.csr_matrix(((ww * wt[:, None]).ravel(), (rows, idx.ravel())), shape=(m, n ** 3))
        Dt = sp.csr_matrix((ww.ravel(), (rows, idx.ravel())), shape=(m, n ** 3))
        dens = np.asarray(Dt.T @ wt).ravel()
        lam_r_n = lam_r * (dens.mean() + 1e-6)
        M = (Dt.T @ D) + lam_s * (dens.mean() + 1e-6) * 0.05 * LtL + lam_r_n * sp.identity(n ** 3, format="csr")
        for c in range(3):
            rhs = Dt.T @ (wt * Y[:, c]) + lam_r_n * v0[:, c]
            v[:, c], _ = cg(M, rhs, x0=v[:, c], rtol=1e-6, maxiter=400)
        P = np.einsum("mk,mkc->mc", ww, v[idx])
        res = np.linalg.norm(P - Y, axis=1)
        s = 1.4826 * np.median(res) + 1e-4
        robust = np.where(res < 2.5 * s, 1.0, (2.5 * s) / np.maximum(res, 1e-6)).astype(np.float32)   # Huber
    return np.clip(v, 0, 1).reshape(n, n, n, 3).astype(np.float32)


# ------------------------------------------------------------------ gain map
def gain_feats(u, v, deg=4):
    f = []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            f.append((u ** i) * (v ** j))
    return np.stack(f, -1)


def fit_gain(lumY, lumP, u, v, w, deg=4, lam=1e-2):
    """log-gain polynomial from per-pixel luminance ratio (target / prediction)."""
    r = np.log((lumY + 2e-3) / (lumP + 2e-3))
    r = np.clip(r, -1.2, 1.2)
    F = gain_feats(u, v, deg)
    wt = (np.sqrt(np.minimum(lumY, lumP) + 1e-3) * w).astype(np.float64)
    A = (F * wt[:, None]).T @ F + lam * np.eye(F.shape[1])
    c = np.linalg.solve(A, (F * wt[:, None]).T @ r)
    return c


# ------------------------------------------------------------------ fish transform
def rgb2lab(img):
    return cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2LAB)


def lab2rgb(lab):
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_LAB2RGB), 0, 1)


def _feat_lab(L, a, b, deg=2):
    Ln = L / 100.0
    an, bn = a / 100.0, b / 100.0
    f = [np.ones_like(Ln), Ln, an, bn, Ln * Ln, an * an, bn * bn, Ln * an, Ln * bn, an * bn]
    return np.stack(f[:10] if deg >= 2 else f[:4], -1)


class Look:
    def __init__(self):
        self.lut = None
        self.gain_c = None
        self.fish_L = None       # poly3 coefficients of L_out(L_in)
        self.fish_ab = None      # (10,2) chroma poly
        self.deg_gain = 4
        self.detail_gain = 1.0
        self.l_deg = 3           # polynomial degree of the fish luma curve
        self.ab_deg = 2          # 1: linear (4 terms) / 2: quadratic (10 terms) chroma model
        self.fish_lam = 1e-3

    # ---------------------------------------------------------------- fitting helpers
    def fit_fish(self, Xrgb, Yrgb, lam=None):
        lam = self.fish_lam if lam is None else lam
        xl, yl = rgb2lab(Xrgb.reshape(-1, 1, 3)).reshape(-1, 3), rgb2lab(Yrgb.reshape(-1, 1, 3)).reshape(-1, 3)
        Ln = xl[:, 0] / 100.0
        FL = np.stack([Ln ** k for k in range(self.l_deg + 1)], 1)
        self.fish_L = np.linalg.solve(FL.T @ FL + lam * np.eye(self.l_deg + 1), FL.T @ (yl[:, 0] / 100.0))
        Fa = _feat_lab(xl[:, 0], xl[:, 1], xl[:, 2], self.ab_deg)
        self.fish_ab = np.linalg.solve(Fa.T @ Fa + lam * np.eye(Fa.shape[1]), Fa.T @ (yl[:, 1:] / 100.0))

    def _fish_L(self, L):
        Ln = np.clip(L / 100.0, 0, 1)
        c = self.fish_L
        out = sum(c[k] * Ln ** k for k in range(len(c)))
        slope = sum(k * c[k] * Ln ** (k - 1) for k in range(1, len(c)))
        return out * 100.0, slope

    # ---------------------------------------------------------------- application
    def bg(self, img):
        return apply_lut(self.lut, img)

    def fish(self, img, alpha):
        """img RGB float region, alpha 0..1 same size. Detail-preserving Lab recolour."""
        lab = rgb2lab(img)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        # base luma = alpha-normalised blur (so the water around the fish does not leak in)
        wgt = np.clip(alpha, 0, 1).astype(np.float32) + 1e-3
        base = cv2.GaussianBlur(L * wgt, (0, 0), 2.0) / cv2.GaussianBlur(wgt, (0, 0), 2.0)
        det = L - base
        Lb, slope = self._fish_L(base)
        Lout = np.clip(Lb + det * np.clip(slope, 0.8, 2.2) * self.detail_gain, 0, 100)
        F = _feat_lab(L, a, b, self.ab_deg).reshape(-1, self.fish_ab.shape[0])
        ab = (F @ self.fish_ab).reshape(L.shape + (2,)) * 100.0
        return lab2rgb(np.stack([Lout, ab[..., 0], ab[..., 1]], -1))

    def gain(self, roi):
        x0, y0, x1, y1 = roi
        u = ((np.arange(x0, x1, dtype=np.float32) + 0.5) / W) * 2 - 1
        v = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / H) * 2 - 1
        U, V = np.meshgrid(u, v)
        return np.exp(gain_feats(U, V, self.deg_gain) @ self.gain_c)[..., None].astype(np.float32)

    def apply(self, img, alpha, roi):
        """img: base-corrected float RGB for `roi` (x0,y0,x1,y1) of the full frame; alpha same HxW."""
        bg = self.bg(img)
        out = bg
        if (alpha > 0.002).any():
            ys, xs = np.nonzero(alpha > 0.002)
            pad = 8
            y0, y1 = max(0, ys.min() - pad), min(alpha.shape[0], ys.max() + 1 + pad)
            x0, x1 = max(0, xs.min() - pad), min(alpha.shape[1], xs.max() + 1 + pad)
            sub = self.fish(img[y0:y1, x0:x1], alpha[y0:y1, x0:x1])
            a = alpha[y0:y1, x0:x1, None]
            out = bg.copy()
            out[y0:y1, x0:x1] = bg[y0:y1, x0:x1] * (1 - a) + sub * a
        return np.clip(out * self.gain(roi), 0, 1).astype(np.float32)

    # ---------------------------------------------------------------- io
    def save(self, path):
        np.savez(path, lut=self.lut, gain_c=self.gain_c, fish_L=self.fish_L, fish_ab=self.fish_ab,
                 deg_gain=self.deg_gain, detail_gain=self.detail_gain, l_deg=self.l_deg, ab_deg=self.ab_deg)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        k = cls()
        k.lut, k.gain_c, k.fish_L, k.fish_ab = d["lut"], d["gain_c"], d["fish_L"], d["fish_ab"]
        k.deg_gain, k.detail_gain = int(d["deg_gain"]), float(d["detail_gain"])
        k.l_deg, k.ab_deg = int(d["l_deg"]), int(d["ab_deg"])
        return k

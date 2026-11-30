"""Fit a reference-matched grade from paired (original, graded) stills.

Model, applied to float RGB 0..1:

    out(x, y) = clip( g(x, y) * T(in(x, y)) )

    T : colour transform = cubic polynomial base + 17^3 LUT residual
        (the polynomial extrapolates smoothly outside the sampled colours, the
        LUT adds colour-specific detail; both are ridge/Laplacian regularised)
    g : smooth per-channel screen-space gain field (low-order cosine basis).
        This is the reference's graduated darkening toward the bottom /
        corners. The DC term is fixed to 1 so it never fights with T.

Fit by alternating least squares on blurred, edge-free pixels (so sub-pixel
mis-registration, JPEG and chroma noise do not leak into the grade).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

N_LUT = 17


HL_FADE = True
POLY_DEG = 2     # 3 overfits the sparse bright corner of colour space (R~1) and collapses highlights


def poly3(x: np.ndarray) -> np.ndarray:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    cols = [np.ones_like(r), r, g, b, r * r, g * g, b * b, r * g, g * b, r * b]
    if POLY_DEG >= 3:
        cols += [r ** 3, g ** 3, b ** 3, r * r * g, r * r * b, g * g * r, g * g * b,
                 b * b * r, b * b * g, r * g * b]
    return np.stack(cols, 1)


def hl_weight(x: np.ndarray) -> np.ndarray:
    """1 for ordinary colours, fading to 0 for bright source colours (luma 0.62..0.84).
    The LUT residual is scaled by this: near-clipped highlights are too rare in the
    training pairs for a 17^3 LUT to be trusted there, so the smooth cubic polynomial
    alone governs them."""
    if not HL_FADE:
        return np.ones(len(x), np.float32)
    l = (x @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)
    t = np.clip((l - 0.62) / 0.22, 0, 1)
    return (1.0 - t * t * (3 - 2 * t)).astype(np.float32)


def trilinear(x: np.ndarray, n: int = N_LUT) -> sp.csr_matrix:
    """Sparse (N, n^3) trilinear interpolation weights; LUT index = r*n*n+g*n+b."""
    p = np.clip(x, 0, 1) * (n - 1)
    i0 = np.clip(np.floor(p).astype(np.int64), 0, n - 2)
    f = p - i0
    rows, cols, vals = [], [], []
    ar = np.arange(len(x))
    for dr, dg, db in itertools.product((0, 1), repeat=3):
        w = (f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1]) \
            * (f[:, 2] if db else 1 - f[:, 2])
        idx = ((i0[:, 0] + dr) * n + (i0[:, 1] + dg)) * n + (i0[:, 2] + db)
        rows.append(ar); cols.append(idx); vals.append(w)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(x), n ** 3))


def lut_laplacian(n: int = N_LUT) -> sp.csr_matrix:
    idx = np.arange(n ** 3).reshape(n, n, n)
    rows = []
    for ax in range(3):
        a = np.moveaxis(idx, ax, 0)
        d = a[1:-1], a[:-2], a[2:]
        r = np.arange(d[0].size)
        rows.append(sp.csr_matrix(
            (np.concatenate([-2 * np.ones(r.size), np.ones(r.size), np.ones(r.size)]),
             (np.tile(r, 3), np.concatenate([d[0].ravel(), d[1].ravel(), d[2].ravel()]))),
            shape=(r.size, n ** 3)))
    return sp.vstack(rows).tocsr()


def cos_basis(h: int, w: int) -> np.ndarray:
    """(h*w, 5) low-order screen-space basis for the gain field, in normalised
    coordinates so it applies to any frame size: vertical ramp, its square,
    horizontal tilt, radial vignette, and vertical x radial."""
    u = ((np.arange(w) + 0.5) / w)[None, :].repeat(h, 0)
    v = ((np.arange(h) + 0.5) / h)[:, None].repeat(w, 1)
    r2 = ((u - 0.5) ** 2 + (v - 0.5) ** 2) * 2.0
    cols = [v - 0.5, (v - 0.5) ** 2, u - 0.5, r2, (v - 0.5) * r2]
    return np.stack([c.ravel() for c in cols], 1).astype(np.float32)


@dataclass
class Grade:
    poly: np.ndarray        # (20, 3)
    lut: np.ndarray         # (n^3, 3) residual on top of the polynomial
    gain_c: np.ndarray      # (K, 3) log-gain coefficients
    basis_mean: np.ndarray = None   # (K,) sample mean removed from the basis at fit time
    n: int = N_LUT

    def colour(self, x: np.ndarray) -> np.ndarray:
        """x: (N,3) float RGB -> T(x), unclipped."""
        return poly3(x) @ self.poly + (trilinear(x, self.n) @ self.lut) * hl_weight(x)[:, None]

    def gain(self, h: int, w: int) -> np.ndarray:
        return np.exp(((cos_basis(h, w) - self.basis_mean) @ self.gain_c)).reshape(h, w, 3).astype(np.float32)

    def apply(self, img: np.ndarray, gain: np.ndarray | None = None) -> np.ndarray:
        h, w = img.shape[:2]
        out = self.colour(img.reshape(-1, 3).astype(np.float32)).reshape(h, w, 3)
        g = self.gain(h, w) if gain is None else gain
        return np.clip(out * g, 0, 1).astype(np.float32)

    def bake_lut(self, size: int = 33) -> np.ndarray:
        """Colour part only (no gain), as a (size,size,size,3) LUT, index [r,g,b]."""
        ax = np.linspace(0, 1, size, dtype=np.float32)
        grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        return np.clip(self.colour(grid), 0, 1).reshape(size, size, size, 3).astype(np.float32)


def _edge_free(img: np.ndarray, thr: float = 0.02) -> np.ndarray:
    g = cv2.GaussianBlur(img.mean(2), (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) < thr


def sample_pairs(orig: np.ndarray, ref: np.ndarray, step: int = 3, blur: float = 1.6,
                 margin: int = 24, exclude: np.ndarray | None = None, edge_scale: float = 0.35):
    """orig/ref float RGB 0..1, same size. Returns X, Y (N,3), flat pixel index and a
    per-sample weight. Edge pixels are KEPT (down-weighted by their gradient, not dropped):
    mixed colours at stripe boundaries must be in the training set, otherwise the LUT
    extrapolates there and paints magenta / green fringes. `exclude` (bool HxW) drops regions
    that are not a colour-only effect (e.g. a glow painted on one reference photo)."""
    o = cv2.GaussianBlur(orig, (0, 0), blur)
    r = cv2.GaussianBlur(ref, (0, 0), blur)
    def grad(img):
        g = cv2.GaussianBlur(img.mean(2), (0, 0), 1.0)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gmax = np.maximum(grad(o), grad(r))
    wgt = 1.0 / (1.0 + (gmax / edge_scale) ** 2)
    ok = np.ones(o.shape[:2], bool)
    h, w = o.shape[:2]
    ok[:margin] = ok[-margin:] = False
    ok[:, :margin] = ok[:, -margin:] = False
    if exclude is not None:
        ok &= ~exclude
    sub = np.zeros_like(ok); sub[::step, ::step] = True
    sel = ok & sub
    ys, xs = np.nonzero(sel)
    return o[sel], r[sel], ys * w + xs, wgt[sel]


def fit(pairs: list[tuple], lam_s: float = 20.0, lam_p: float = 0.3,
        lam_g: float = 2e-3, iters: int = 6, log=print) -> Grade:
    """pairs: [(orig, ref[, exclude_mask]), ...] float RGB 0..1 images of equal size per pair."""
    Xs, Ys, Bs, Ws = [], [], [], []
    for pr in pairs:
        o, r = pr[0], pr[1]
        excl = pr[2] if len(pr) > 2 else None
        h, w = o.shape[:2]
        X, Y, flat, wg = sample_pairs(o, r, exclude=excl)
        Xs.append(X); Ys.append(Y); Bs.append(cos_basis(h, w)[flat]); Ws.append(wg)
    X = np.concatenate(Xs); Y = np.concatenate(Ys); B = np.concatenate(Bs)
    sw = np.sqrt(np.concatenate(Ws)).astype(np.float32)
    B_mean = B.mean(0, keepdims=True)
    B = B - B_mean
    log(f"[fit] {len(X)} samples from {len(pairs)} pair(s)")
    P = poly3(X)
    W = sp.diags(hl_weight(X)) @ trilinear(X)          # LUT residual fades out in the highlights
    Dw = sp.diags(sw)
    L = lut_laplacian()
    K = B.shape[1]
    coef = np.zeros((K, 3), np.float32)
    lut = np.zeros((N_LUT ** 3, 3), np.float32)
    poly = np.zeros((P.shape[1], 3), np.float64)
    Ww = Dw @ W
    A_norm = (Ww.T @ Ww + lam_s * (L.T @ L) + lam_p * sp.identity(N_LUT ** 3)).tocsc()
    solve = spl.factorized(A_norm)
    for it in range(iters):
        g = np.exp(B @ coef)
        Yt = Y / g
        # polynomial base on the gain-corrected targets
        poly = np.linalg.lstsq(P * sw[:, None], Yt * sw[:, None], rcond=None)[0]
        res = Yt - P @ poly
        lut = np.stack([solve(Ww.T @ (res[:, c] * sw)) for c in range(3)], 1).astype(np.float32)
        Tx = np.clip(P @ poly + W @ lut, 1e-3, None)
        # gain field: log-ratio regression, per channel, only where signal is usable
        lr = np.log(np.clip(Y, 1e-3, None)) - np.log(Tx)
        wgt = ((Tx > 0.04) & (Y > 0.04)).astype(np.float32) * sw[:, None]
        for c in range(3):
            A = B * wgt[:, c:c + 1]
            coef[:, c] = np.linalg.solve(A.T @ A + lam_g * len(A) * np.eye(K), A.T @ (lr[:, c] * wgt[:, c]))
        coef = np.clip(coef, -6.0, 6.0)
        err = np.abs(np.clip(Tx * np.exp(B @ coef), 0, 1) - Y).mean()
        log(f"[fit] iter {it + 1}: mean |err| = {err:.4f}")
    return Grade(poly.astype(np.float32), lut, coef, basis_mean=B_mean[0])

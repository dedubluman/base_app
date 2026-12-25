"""Background look: one joint model for A, B, C (low frequencies by source colour + position in the source frame, detail scaled by a measured gain).
   python -m pipeline.bglook --fit      -> work/bglook.npz, prints dE00 (whole photo without him, and inside the 9:16 crop)"""
import sys
import numpy as np, cv2
from .common import *
from . import plan as PL
W, H, S = 1060, 928, 4                       # working size; base maps are W/4 x H/4
T_REF = np.array([ANCHORS[k] / PL.FPS for k in (1, 2, 3)]) if ANCHORS else None       # seconds of references A, B, C
lab = lambda rgb: cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
unlab = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
blur = lambda z, s: cv2.GaussianBlur(z.astype(np.float32), (0, 0), s)
small = lambda z: cv2.resize(z.astype(np.float32), (W // S, H // S), interpolation=cv2.INTER_AREA)
big = lambda z: cv2.resize(z, (W, H), interpolation=cv2.INTER_CUBIC)


def lowpass(L, diver, s=5.5):                # Lab at W x H -> W/4 x H/4; diver = his mask dilated by ~14 px, left out
    v = (small(diver) < .01).astype(np.float32)
    return blur(small(L) * v[..., None], s) / np.maximum(blur(v, s), 1e-3)[..., None]


def feats(l, mu, sd):                        # source colour + position in the SOURCE frame (depth and vignette)
    y, x = np.mgrid[0:l.shape[0], 0:l.shape[1]]
    X, Y = (x + .5) / l.shape[1] * 2 - 1, (y + .5) / l.shape[0] * 2 - 1
    L, a, b = np.moveaxis(np.clip((l - mu) / sd, -3, 3), -1, 0)
    return np.stack([np.ones_like(L), L, a, b, L * L, a * a, b * b, L * a, L * b, a * b, a**3, b**3, X, Y, X * X, Y * Y, X * Y,
                     X**3, Y**3, X * X * Y, X * Y * Y, X**4, Y**4], -1).astype(np.float32)


def fit(pairs):                              # [(source Lab, graded Lab, dilated diver mask)] in the order A, B, C, all W x H
    lo = [(lowpass(s, m), lowpass(g, m), small(m) < .01) for s, g, m in pairs]
    z = np.concatenate([l[k] for l, _, k in lo]); mu, sd = z.mean(0), z.std(0)
    A = np.concatenate([feats(l, mu, sd)[k] for l, _, k in lo]).astype(float)
    B = np.concatenate([g[k] for _, g, k in lo]).astype(float)
    near = [(1 + 3 * np.exp(-cv2.distanceTransform((~k).astype(np.uint8) ^ 1, cv2.DIST_L2, 5) / 12)).astype(np.float32) for _, _, k in lo]      # the seabed beside him counts up to 4x (left-out-photo error unchanged)
    v = np.concatenate([w[k] for w, (_, _, k) in zip(near, lo)]).astype(float)[:, None]
    C = np.linalg.solve(A.T @ (A * v) + 2e-3 * v.sum() * np.diag([0] + [1] * (A.shape[1] - 1)), (A * v).T @ B)
    res = []                                 # what the joint fit misses on each photo, kept very smooth
    for (l, g, k), n in zip(lo, near):
        w = k * n; r = (g - feats(l, mu, sd) @ C) * w[..., None]
        res.append(blur(r, 25) / np.maximum(blur(w, 25), 1e-3)[..., None])
    M = dict(mu=mu, sd=sd, C=C, res=np.stack(res)); nodes = [40, 46, 50, 54, 58, 62, 67, 72, 78]; acc = np.zeros((len(nodes), 5))
    for (s, g, m), (l, gl, _) in zip(pairs, lo):   # detail response: graded detail per unit of source detail, by graded brightness
        ds, dg, b = blur(s - big(l), 1)[..., 0], blur(g - big(gl), 1), big(gl)[..., 0]
        for j, n in enumerate(nodes):
            q = (~m) & (np.abs(b - n) < 3); acc[j] += [(ds[q]**2).sum(), *(ds[q, None] * dg[q]).sum(0), q.sum()]
    M["nodes"], M["gain"] = np.array(nodes, float), acc[:, 1:4] / acc[:, :1]; M["n"] = acc[:, 4]
    G = np.concatenate([g[k] for _, g, k in lo]); n = np.arange(np.percentile(G[:, 0], .1), np.percentile(G[:, 0], 99.9) + 1, 2.0); e = [np.percentile(G[np.abs(G[:, 0] - v) < 2][:, 1:], [.5, 99.5], axis=0).ravel() for v in n]      # colours the photos contain at each brightness: a* and b* range
    M["env"] = np.concatenate([n[:, None], np.stack(e)], 1); return M


def bound(M, o, m=.4):
    """between the photos the polynomial may not leave the colours the photos contain (no violet corner in the deep water)"""
    e = M["env"]; f = lambda c: np.interp(o[..., 0], e[:, 0], e[:, c]); o = o.copy(); o[..., 0] = np.clip(o[..., 0], e[0, 0] - 2, e[-1, 0] + 2); o[..., 1] = np.clip(o[..., 1], f(1) - m, f(3) + m); o[..., 2] = np.clip(o[..., 2], f(2) - m, f(4) + m); return o


def base(M, l_smooth, t):                    # l_smooth = lowpass() of the frame, Gaussian-smoothed over time (sigma 0.27 s)
    j = int(np.clip(np.searchsorted(T_REF, t, side="right") - 1, 0, 1)); f = np.clip((t - T_REF[j]) / (T_REF[j + 1] - T_REF[j]), 0, 1)
    f = f * f * (3 - 2 * f); return bound(M, feats(l_smooth, M["mu"], M["sd"]) @ M["C"] + (1 - f) * M["res"][j] + f * M["res"][j + 1]).astype(np.float32)


def shade(M, src, b, l, sig):                # src: source Lab at any size; b, l: base() and this frame's own lowpass(), sampled at the same pixels
    c = blur(src[..., 0], sig); d = c - l[..., 0]; fine = src[..., 0] - c      # sig = half a W x H pixel in src pixels (1.3 at output size with the 1500 px crop)
    g = np.stack([np.interp(b[..., 0], M["nodes"], M["gain"][:, k]) for k in range(3)], -1)
    r = np.where(d > 0, 3.5 * (1 - np.exp(-np.maximum(d, 0) / 3.5)), np.maximum(d, -6) * (1 + .15 * np.minimum(-d, 2)))
    o = b + g * r[..., None].astype(np.float32); o[..., 0] = np.minimum(o[..., 0] + np.minimum(g[..., 0], 1.5) * fine, 91); return o


def register(k):
    """graded photo warped onto its source frame (ECC homography on high-passed luma) -> source RGB, graded RGB at W x H"""
    i = ANCHORS[k]; x = cv2.resize(load16(WORK / f"anchor_{i}.png"), (W, H), interpolation=cv2.INTER_AREA); y = cv2.imread(str(REPO / f"input/ref_graded_{k}.jpg"))[:, :, ::-1].astype(np.float32) / 255
    def hp(a): g = luma(a).astype(np.float32); h = g - cv2.GaussianBlur(g, (0, 0), 14); return h / (np.sqrt(cv2.GaussianBlur(h * h, (0, 0), 40)) + 2e-3)
    a, b = cv2.GaussianBlur(hp(x), (0, 0), 1.2), cv2.GaussianBlur(hp(y), (0, 0), 1.2); cc, Hm = cv2.findTransformECC(a, b, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6), None, 5)
    c = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], float) @ Hm.T; c = c[:, :2] / c[:, 2:]; print(f"ref {'ABC'[k - 1]}: registration cc {cc:.3f}, corner shifts px", np.abs(c - np.array([[0, 0], [W, 0], [0, H], [W, H]])).max(1).round(2).tolist())
    return x, np.clip(cv2.warpPerspective(y, Hm, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0, 1)


def diver_mask(i, grow=14):
    """his mask (SAM, final alpha if it exists) on the W x H frame, dilated"""
    from . import masks as MK
    f = WORK / "alpha" / f"{i:04d}.png"; m = cv2.imread(str(f), 0).astype(np.float32) / 255 if f.exists() else MK.sam_mask(i); r = PL.roi(i); F = np.zeros((PL.FH, PL.FW), np.float32); F[r[1]:r[3], r[0]:r[2]] = m; F = cv2.resize(F, (W, H), interpolation=cv2.INTER_AREA); return cv2.dilate((F > .3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)) > 0


def crop_mask(i):
    x, y, w, h = PL.crop_guess(i); q = np.zeros((H, W), bool); q[int(max(y, 0) * H / PL.FH):int((y + h) * H / PL.FH) + 1, int(max(x, 0) * W / PL.FW):int((x + w) * W / PL.FW) + 1] = True; return q


def evaluate(M, P, X, own=False):
    e = {}
    for k, ((s, g, m), i) in enumerate(zip(P, X), 1):
        l = lowpass(s, m); o = shade(M, s, big(base(M, l, T_REF[k - 1])), big(l), .5); d = deltaE2000(unlab(o), unlab(g)); q = ~m; c = q & crop_mask(i); e[k] = (float(d[q].mean()), float(d[c].mean()), float(np.percentile(d[c], 95)))
    return e


if __name__ == "__main__":
    cv2.setNumThreads(4); P = []; X = [ANCHORS[k] for k in (1, 2, 3)]
    for k in (1, 2, 3): x, y = register(k); P.append((lab(x), lab(y), diver_mask(ANCHORS[k])))
    M = fit(P); np.savez(WORK / "bglook.npz", **M); e = evaluate(M, P, X)
    for k in (1, 2, 3): print(f"  {'ABC'[k - 1]}: dE00 mean {e[k][0]:.2f} whole photo | {e[k][1]:.2f} inside the crop (p95 {e[k][2]:.2f})")
    print("gain by graded L*:", {int(n): round(float(g), 2) for n, g in zip(M["nodes"], M["gain"][:, 0])}, "px", M["n"].astype(int).tolist())

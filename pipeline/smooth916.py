"""Evenness of the motion in the finished output frames (real and synthetic ones alike): displacement of him and of the background from frame to frame,
and how much it changes from one step to the next (a stutter shows as a jump there and back).
   python -m pipeline.smooth916 k n [--dir out]   -> work/smooth_k.json   |   --join n   prints the sections and the worst frames"""
import json, sys
import numpy as np, cv2
from .common import *
from . import plan as PL
from .accept916 import al
SEC = [(0, .9), (.9, 2.7), (2.7, 3.25), (3.25, 3.8), (3.8, 4.5), (4.5, 13.8), (13.8, 16.35), (16.35, 17.6), (17.6, 19.3), (19.3, 20.9), (20.9, 24.8), (24.8, 27)]


def grey(d, j): return (np.clip(cv2.resize(luma(load16(WORK / d / f"{j:04d}.png")), (540, 960), interpolation=cv2.INTER_AREA), 0, 1) ** .6 * 255).astype(np.uint8)


def shift(P, V):
    """robust mean displacement of a body that may also turn and grow a little"""
    w = np.ones(len(P))
    for _ in range(10):
        c = (P * w[:, None]).sum(0) / w.sum(); q = P - c; T = (V * w[:, None]).sum(0) / w.sum(); r2 = (w * (q ** 2).sum(1)).sum(); d = V - T; a = (w * (q * d).sum(1)).sum() / r2; b = (w * (q[:, 0] * d[:, 1] - q[:, 1] * d[:, 0])).sum() / r2
        e = np.hypot(*(d - np.stack([a * q[:, 0] - b * q[:, 1], b * q[:, 0] + a * q[:, 1]], 1)).T); w = 1 / (1 + (e / (1.5 * np.median(e) + .05)) ** 2)
    return T


def measure(d, k, n):
    cv2.setNumThreads(1); T = PL.tm()["out"]; R = []
    for j in np.array_split(np.arange(len(T) - 1), n)[k]:
        j = int(j); A, B = grey(d, j), grey(d, j + 1); f = 2 * cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(A, B, None); a, b, fr = T[j]["s"][0]; t = (a + fr * (b - a)) / PL.FPS; m = cv2.resize(al(j), (540, 960), interpolation=cv2.INTER_AREA); g = cv2.GaussianBlur(A.astype(np.float32), (0, 0), 1.5); g = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); h = cv2.erode((m > 200).astype(np.uint8), np.ones((5, 5))) > 0; r = []
        if t < .95: h[400:, :370] = False
        for q in (h, cv2.dilate((m > 20).astype(np.uint8), np.ones((25, 25))) == 0):
            if q.sum() < 4000: r.append(None); continue
            y, x = np.nonzero(q & (g > np.percentile(g[q], 70))); s = max(len(y) // 6000, 1); r.append(shift(np.stack([x, y], 1)[::s].astype(float), f[y, x][::s].astype(float)).tolist())
        R.append([j, t, fr != 0] + r)
    json.dump(R, open(WORK / f"smooth_{k}.json", "w")); print(f"[sm{k}] {len(R)}", flush=True)


def join(n):
    R = sorted(sum([json.load(open(WORK / f"smooth_{k}.json")) for k in range(n)], [])); V = [np.array([[np.nan] * 2 if r[c] is None else r[c] for r in R]) for c in (3, 4)]; t = np.array([r[1] for r in R]); syn = np.array([r[2] for r in R]); J = [np.concatenate([[np.nan], np.linalg.norm(v[1:] - v[:-1], axis=1)]) for v in V]; X = [np.concatenate([[np.nan], np.linalg.norm(v[1:-1] - (v[2:] + v[:-2]) / 2, axis=1), [np.nan]]) for v in V]
    f = lambda v: "-" if not np.isfinite(v).any() else f"{np.nanmedian(v):.1f}/{np.nanpercentile(v, 90):.1f}/{np.nanmax(v):.1f}"; print("change of the step from frame to frame, px, median / p90 / max; stutter = one step against the mean of its neighbours")
    for a, b in SEC:
        m = (t >= a) & (t < b); top = [int(R[k][0]) for k in np.flatnonzero(m)[np.argsort(-np.nan_to_num(np.fmax(X[0], X[1])[m]))[:3]]]; print(f"  t {a}-{b} ({m.sum()} frames, {int((m & syn).sum())} synthetic): him {f(J[0][m])}, background {f(J[1][m])} | stutter him {f(X[0][m])}, background {f(X[1][m])} at frames {top}")


if __name__ == "__main__":
    a = sys.argv[1:]; d = a[a.index("--dir") + 1] if "--dir" in a else "out"
    if a[0] == "--join": join(int(a[1]))
    else: measure(d, int(a[0]), int(a[1]))

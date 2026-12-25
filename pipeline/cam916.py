"""One virtual camera over all source frames, smoothness judged in OUTPUT time: seabed jitter (and roll jitter) removed, tilt and slow turn kept; constant 1500 px crop, he is centred horizontally,
the middle of his box sits at 78 % of the height with >= 3 % free below him; from t 13.8 the crop rests on the source's bottom edge.
Writes work/cam.json {frame: 2x3 matrix output px -> source px}.   python -m pipeline.cam916"""
import json
import numpy as np, cv2
from scipy.ndimage import median_filter, maximum_filter1d
from .common import *
from . import plan as PL, timemap as TM, reg as RG, masks as MK
OW, OH = 1080, 1920; N = PL.NSRC; F = PL.FPS; FW, FH = PL.FW, PL.FH; CW = float(PL.CROP_W); CH = CW * OH / OW; REST = 13.8


def loess(v, sig, order=1):
    """local polynomial smoothing with a per-sample Gaussian width (no lag on pans, no end bias)"""
    n = len(v); x = np.arange(n, dtype=float); out = np.empty(n); v = np.asarray(v, float); sig = np.broadcast_to(sig, n)
    for i in range(n):
        r = int(3 * sig[i]) + 2; a, b = max(0, i - r), min(n, i + r + 1); d = x[a:b] - i; w = np.exp(-.5 * (d / sig[i]) ** 2); X = np.vander(d, order + 1, increasing=True); out[i] = np.linalg.lstsq(X * np.sqrt(w)[:, None], v[a:b] * np.sqrt(w), rcond=None)[0][0]
    return out


def seabed_path():
    """accumulated motion of the seabed inside the crop (dx, dy full-res px, roll) from the registration steps"""
    z = np.load(WORK / "steps.npz")["F"]; o = np.zeros((N, 3))
    for i in range(1, N):
        x, y, w, h = PL.crop_guess(i - 1); m = (RG.NODES[..., 0] * 2 > x) & (RG.NODES[..., 0] * 2 < x + w) & (RG.NODES[..., 1] * 2 > max(y + .42 * h, 1300)) & (RG.NODES[..., 1] * 2 < min(y + h, FH - 30)); a = RG.NODES[m]; b = z[i - 1][m]; d = b - a; c = a.mean(0); u = a - c; v = b - b.mean(0); o[i] = [2 * d[:, 0].mean(), 2 * d[:, 1].mean(), np.arctan2((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum(), (u * v).sum())]
    return np.cumsum(o, 0)


def diver_track():
    fr, bx = [], []
    for i in PL.used():
        f = WORK / "alpha" / f"{i:04d}.png"; r = PL.roi(i); a = cv2.imread(str(f), 0) / 255. if f.exists() else (MK.sam_mask(i) if (WORK / "sam" / f"{i:04d}.npz").exists() else None)
        if a is None: continue
        ys, xs = np.nonzero(a > .5); q = np.percentile; fr.append(i); bx.append([q(xs, .05) + r[0], q(ys, .05) + r[1], q(xs, 99.95) + r[0], q(ys, 99.95) + r[1]])
    bx = median_filter(np.array(bx), (3, 1), mode="nearest"); return np.stack([np.interp(np.arange(N), fr, bx[:, k]) for k in range(4)], 1), len(fr)


LAM = dict(x=5e5, y=5e5)


def path(S, want, lo, hi, lam):
    """crop centre per source frame (source px): the seabed's path on screen, sampled at the OUTPUT times, gets the smallest possible jerk while he stays near his place (want) and lo <= centre <= hi.
    Camera shake vanishes because the crop moves with it; slow turns and the final tilt stay."""
    from scipy.optimize import lsq_linear
    k = CW / OW; u = np.array([o["u"] for o in json.loads((WORK / "timemap.json").read_text())["out"]]); K = len(u); j = np.minimum(np.floor(u).astype(int), N - 2); f = u - j; P = np.zeros((K, N)); P[np.arange(K), j] = 1 - f; P[np.arange(K), j + 1] = f
    d3 = np.diff(np.eye(K), 3, axis=0) @ P; d2 = np.diff(np.eye(N), 2, axis=0); A = np.concatenate([np.sqrt(lam) * d3, P, .3 * d2, 1e-3 * np.eye(N)]) / k; m = S.mean(); r = np.concatenate([np.sqrt(lam) * d3 @ S, P @ want, .3 * d2 @ S, 1e-3 * want]) / k; hi = np.maximum(hi, lo + 1e-3); y = lsq_linear(A, r - A @ want, (lo - want, hi - want), method="bvls", max_iter=400).x + want; return y


def main():
    t = np.arange(N) / F; v = TM.speed(np.minimum(t, TM.T_END)); C = seabed_path(); b, n = diver_track(); lim = lambda e, m: m * np.tanh(e / m); sg = np.clip(.42 * 30 * v, 8, 27); w = np.clip((t - (REST - .45)) / .45, 0, 1); w = w * w * (3 - 2 * w); roll = lim(loess(C[:, 2], sg, 2) - C[:, 2], .012) * (1 - w); M = {}
    m = .05 * CW; x = path(C[:, 0], (b[:, 0] + b[:, 2]) / 2, np.clip(b[:, 2] + m - CW / 2, CW / 2, FW - CW / 2 - 1), np.clip(b[:, 0] - m + CW / 2, CW / 2, FW - CW / 2 - 1), LAM["x"])
    low = maximum_filter1d(b[:, 3], 3) + .032 * CH; hi = FH - .5 - np.abs(np.sin(roll)) * CW / 2 - CH / 2; lo = np.minimum(low - CH / 2, hi - .01); lo = np.where(t >= REST, hi - .01, lo); y = path(C[:, 1], (b[:, 1] + b[:, 3]) / 2 - (PL.POS - .5) * CH, lo, hi, LAM["y"])
    for i in range(N):
        k = CW / OW; a = -roll[i]; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * k; c = np.array([x[i], y[i]]) - R @ np.array([(OW - 1) / 2, (OH - 1) / 2]); cr = np.array([[-.5, -.5], [OW - .5, -.5], [-.5, OH - .5], [OW - .5, OH - .5]]) @ R.T + c; c[1] -= max(cr[:, 1].max() - (FH - .5), 0); M[i] = np.concatenate([R, c[:, None]], 1)
    json.dump({str(i): M[i].tolist() for i in range(N)}, open(WORK / "cam.json", "w")); report(M, C, b, n, v)


def report(M, C, b, n, v):
    t = np.arange(N) / F; k = CW / OW; ctr = np.array([M[i] @ np.array([(OW - 1) / 2, (OH - 1) / 2, 1]) for i in range(N)]); hf = lambda p: p - np.stack([loess(p[:, c], np.clip(8 * v, 6, 24), 2) for c in (0, 1)], 1); a, c = hf(C[:, :2] / k), hf((C[:, :2] - ctr) / k); print("frames with a mask:", n)
    for x, y, _ in TM.SECT: m = (t >= x) & (t <= y); print(f"  {x:.1f}-{y:.1f}s jitter rms (output px, x y): raw {np.sqrt((a[m] ** 2).mean(0)).round(1)} -> stabilised {np.sqrt((c[m] ** 2).mean(0)).round(1)}")
    R = []
    for i in PL.used(): inv = np.linalg.inv(np.vstack([M[i], [0, 0, 1]])); p = np.array([[b[i, 0], b[i, 1], 1], [b[i, 2], b[i, 3], 1]]) @ inv.T; R.append([t[i], p[0, 0] / OW, p[0, 1] / OH, p[1, 0] / OW, p[1, 1] / OH])
    R = np.array(R); e = t[PL.used()] < REST; print("centre x %.2f..%.2f | centre y %.2f..%.2f | height share %.2f..%.2f | margins: left %.3f right %.3f top %.3f, bottom before t 13.8 %.3f, at the end %.3f" % (((R[:, 1] + R[:, 3]) / 2).min(), ((R[:, 1] + R[:, 3]) / 2).max(), ((R[:, 2] + R[:, 4]) / 2).min(), ((R[:, 2] + R[:, 4]) / 2).max(), (R[:, 4] - R[:, 2]).min(), (R[:, 4] - R[:, 2]).max(), R[:, 1].min(), 1 - R[:, 3].max(), R[:, 2].min(), 1 - R[e, 4].max(), 1 - R[-1, 4]))
    for x in (0, 1, 2.1, 3, 4, 4.8, 5.4, 6.4, 7.4, 8.4, 9.33, 10.3, 11.3, 12.3, 13.1, 13.6, 14.1): j = np.abs(R[:, 0] - x).argmin(); print(f"  t{x:g}: x {(R[j, 1] + R[j, 3]) / 2:.2f} y {(R[j, 2] + R[j, 4]) / 2:.2f} low {R[j, 4]:.2f}", end=";")
    co = np.array([M[i] @ np.array([[-.5, OW - .5, -.5, OW - .5], [-.5, -.5, OH - .5, OH - .5], [1, 1, 1, 1]]) for i in range(N)]); print("\ncrop inside the source: x %.0f..%.0f y %.0f..%.1f" % (co[:, 0].min(), co[:, 0].max(), co[:, 1].min(), co[:, 1].max())); u = np.array(ctr); acc = np.abs(np.diff(u, 2, axis=0)).max(0); print("max change of crop speed px/frame^2", acc.round(1))


if __name__ == "__main__": main()

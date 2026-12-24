"""One virtual camera, planned over all source frames, smoothness judged in OUTPUT time: background jitter + roll removed (tilt kept),
9:16 crop follows the diver (centred horizontally, 58 % / 70 % of the height), rests on the bottom edge while the source cuts him.
Writes work/cam.json {frame: 2x3 matrix output px -> source px}.   python -m pipeline.cam916 [--proto]"""
import json, sys
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from .common import *
from . import plan as PL, timemap as TM
OW, OH = 1080, 1920; N = 936; F = PL.FPS; FW, FH = PL.FW, PL.FH


def loess(v, sig, order=1):
    """local polynomial smoothing with a per-sample Gaussian width (no lag on pans, no end bias)"""
    n = len(v); x = np.arange(n, dtype=float); out = np.empty(n); v = np.asarray(v, float); sig = np.broadcast_to(sig, n)
    for i in range(n):
        r = int(3 * sig[i]) + 2; a, b = max(0, i - r), min(n, i + r + 1); d = x[a:b] - i; w = np.exp(-.5 * (d / sig[i]) ** 2); X = np.vander(d, order + 1, increasing=True); out[i] = np.linalg.lstsq(X * np.sqrt(w)[:, None], v[a:b] * np.sqrt(w), rcond=None)[0][0]
    return out


def diver_track(proto):
    """per source frame: body centre x, bbox (source px), valid flag; from the final alphas"""
    if proto: b = np.array([PL.box_at(i) for i in range(N)]); return (b[:, 0] + b[:, 2]) / 2, b, np.array([not (18.2 < i / F < 22) for i in range(N)])
    fr, cx, bx = [], [], []
    for i in PL.used():
        a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); r = PL.roi(i)
        if a is None or (a > 127).sum() < 1500: continue
        m = (a > 127).astype(np.uint8); ys, xs = np.nonzero(m); d = cv2.distanceTransform(m, cv2.DIST_L2, 3); ty, tx = np.nonzero(d > .5 * d.max()); q = lambda v, p: np.percentile(v, p)
        fr.append(i); bx.append([q(xs, .1) + r[0], q(ys, .1) + r[1], q(xs, 99.9) + r[0], q(ys, 99.9) + r[1]]); cx.append(.6 * tx.mean() + .4 * (bx[-1][0] + bx[-1][2] - 2 * r[0]) / 2 + r[0])
    fr = np.array(fr); a = np.arange(N); bx = np.array(bx); cx = np.interp(a, fr, median_filter(cx, 5)); b = np.stack([np.interp(a, fr, bx[:, k]) for k in range(4)], 1); ok = np.zeros(N, bool); ok[fr] = True
    v = np.array([ok[max(0, i - 4):i + 5].any() for i in a]); return cx, b, v


def main(proto=False):
    t = np.arange(N) / F; v = TM.speed(np.minimum(t, TM.T_END)); C = np.cumsum(np.load(WORK / "track.npz")["d"], 0)
    sg = np.clip(.45 * 30 * v, 9, 34); lim = lambda e, m: m * np.tanh(e / m)
    s = np.stack([lim(loess(C[:, k], sg, 2) - C[:, k], m) for k, m in ((0, 90), (1, 80), (2, .012))], 1)      # frame -> stabilised: + s
    cx, b, ok = diver_track(proto); q = lambda y: loess(y, np.clip(.36 * 30 * v, 10, 30), 1)
    k_of = np.interp(t, np.arange(0, TM.T_END + 1e-6, 1e-3), (lambda vv: np.concatenate([[0], np.cumsum(.5 * (1 / vv[1:] + 1 / vv[:-1]) * 1e-3)]))(TM.speed(np.arange(0, TM.T_END + 1e-6, 1e-3).clip(0, TM.T_END)))); tk = np.array([p[0] for p in PL.CROP_W]); kk = np.interp(tk, t, k_of)
    w = PchipInterpolator(kk, [p[1] for p in PL.CROP_W])(np.clip(k_of, 0, kk[-1])); w = loess(w, np.clip(.16 * 30 * v, 4, 20), 1); h = w * OH / OW       # zoom: monotone cubic in output time (no pulsing at the knots)
    px = q(cx + s[:, 0]); pos = np.interp(t, [0, 12.5, 15.5], [.58, .58, .70]); cy = (b[:, 1] + b[:, 3]) / 2
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    # everything below is the BOTTOM of the crop (stabilised px): the zoom cannot leak into the edge limit
    want = q(cy + s[:, 1]) + (1 - pos) * h; edge = FH - 2 + s[:, 1]; r = 9
    env = np.array([edge[max(0, i - r):i + r + 1].min() for i in range(N)]); env = np.minimum(loess(env, 7, 1), edge)
    low = q(maximum_filter1d(b[:, 3] + s[:, 1], 9)) + .042 * h; top = q(minimum_filter1d(b[:, 1] + s[:, 1], 9)) - .042 * h + h; free = (t < 16) | (t > 26.4); want = np.where(free, np.minimum(np.maximum(want, low), np.maximum(top, low)), want)      # hands / fins margin
    rest = (t > 15.6) & (t < 26.3); idx = np.flatnonzero(rest & ((b[:, 3] > FH - 60) | ~ok)); tau = 9.0
    if len(idx): lo, hi = min(idx.min(), int(15.75 * F)), idx.max(); want[lo:hi + 1] = 1e5                                      # he is cut by the source: rest on the bottom edge
    d = np.minimum(want, env + 400) - env; pb = env - tau * np.log1p(np.exp(-np.clip(d, -400, 400) / tau)); pb = np.where(d < -390, want, pb); pb = loess(pb, np.clip(.3 * 30 * v, 6, 26), 1); pb = np.minimum(pb, edge); py = pb - h / 2; py = np.maximum(py, h / 2 + s[:, 1] + 2)
    qx, qy = px - s[:, 0], py - s[:, 1]; M = {}
    for i in range(N):
        k = w[i] / OW; a = -s[i, 2]; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * k; c = np.array([qx[i], qy[i]]) - R @ np.array([(OW - 1) / 2, (OH - 1) / 2]); M[i] = np.concatenate([R, c[:, None]], 1)
        cr = np.array([[-.5, -.5], [OW - .5, -.5], [-.5, OH - .5], [OW - .5, OH - .5]]) @ R.T + c; ov = max(cr[:, 1].max() - (FH - .5), 0); M[i][1, 2] -= ov
        if cr[:, 1].min() - ov < -.5: M[i][1, 2] -= cr[:, 1].min() - ov + .5
    json.dump({str(i): M[i].tolist() for i in range(N)}, open(WORK / "cam.json", "w")); report(M, C, b, ok, v, w)


def report(M, C, b, ok, v, w):
    ctr = np.array([M[i] @ np.array([(OW - 1) / 2, (OH - 1) / 2, 1]) for i in range(N)]); t = np.arange(N) / F; path = lambda p: np.concatenate([[[0, 0]], np.cumsum(np.diff(p, axis=0) / (w[1:, None] / OW), 0)]); bgr = path(C[:, :2] - ctr); raw = path(C[:, :2]); hf = lambda p: p - np.stack([loess(p[:, k], np.clip(8 * v, 6, 30), 2) for k in (0, 1)], 1); a, c = hf(raw), hf(bgr)
    for x, y in ((0, 4), (4.6, 6.4), (6.8, 9), (9.6, 13.9), (14.4, 16), (16.7, 25), (25.9, 27.2), (27.7, 29.9), (30.2, 31.2)):
        m = (t >= x) & (t <= y); print(f"  {x}-{y}s jitter rms out px raw {np.sqrt((a[m] ** 2).mean(0)).round(1)} -> stabilised {np.sqrt((c[m] ** 2).mean(0)).round(1)}")
    bad = []; pos = []
    for i in PL.used():
        if not ok[i]: continue
        Mi = np.vstack([M[i], [0, 0, 1]]); inv = np.linalg.inv(Mi); p = np.array([[b[i, 0], b[i, 1], 1], [b[i, 2], b[i, 3], 1]]) @ inv.T; x0, y0, x1, y1 = p[0, 0] / OW, p[0, 1] / OH, p[1, 0] / OW, p[1, 1] / OH; cut = 16 <= t[i] <= 26.5; pos.append((t[i], (x0 + x1) / 2, (y0 + y1) / 2)); m = min(x0, 1 - x1, y0, 9 if cut else 1 - y1)
        if m < .03: bad.append((i, round(m, 3)))
    pos = np.array(pos); print("margin < 3 % frames:", len(bad), bad[:8]); [print(f"  t{x:g}: diver centre x {pos[j, 1]:.2f} y {pos[j, 2]:.2f}", end=";") for x in (0, 3, 5.4, 8, 12, 14.4, 16, 25.6, 27, 28.33, 30, 31.2) for j in [abs(pos[:, 0] - x).argmin()]]; L = json.loads((WORK / "line.json").read_text())
    print("\nsurface share of the shot:", {x: round(float(np.clip((L[str(int(x * F))] * FH - M[int(x * F)][1, 2]) / (w[int(x * F)] * OH / OW), 0, 1)), 2) for x in (18, 20, 23, 25.6, 27, 28.33, 29.5, 30.5, 31.2)}); co = np.array([[M[i][1, 2], M[i][1, 2] + (OH) * M[i][1, 1]] for i in PL.used()]); print("vertical crop range px", co.min().round(1), co.max().round(1), "| width range", w.min().round(), w.max().round(), "| max zoom %%/output frame %.2f" % (100 * (np.abs(np.diff(w)) / w[1:] * v[1:]).max()))
    cc = ctr + C[:, :2] * 0; dd = np.diff(np.concatenate([bgr], 1), axis=0) * v[1:, None]; print("max background speed px/output frame", np.abs(dd).max(0).round(0), "| max acceleration", np.abs(np.diff(dd, axis=0) * v[2:, None]).max(0).round(1))


if __name__ == "__main__":
    main("--proto" in sys.argv)

"""One virtual 9:16 camera. Background jitter (translation + roll) is removed with a smoothness judged in OUTPUT time, slow drift, roll-over and
whip stay; the correction fades to zero at t 16.3-17.6 and 19.2-20.9. He holds the camera, so whatever is taken from the background is given to him: with
him in the picture only the fast part goes and its size is limited, on the empty reef the correction is stronger. The crop hangs ~50 px below the top edge of the source (room for the
stabiliser) until t 20.4 and then eases to the vertical centre; horizontally it follows the middle of the diver's box or the planned fractions.
The background of a 3-frame mean is placed where it belongs at the exact output time (rounding u to a frame number would make the pan judder).
Reads work/track.npz, work/boxes.json ({picture: his box without the stick}, optional). Writes work/cam.json {picture: 2x3 matrix output px -> source px}.
   python -m pipeline.cam916"""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from .common import *
from . import plan as PL, timemap as TM
OW, OH = 1080, 1920; N = PL.NSRC; F = PL.FPS; FW, FH = PL.FW, PL.FH; ROOM = 50.; OFF = [(16.3, 17.6, .35, .35), (19.2, 20.9, .35, 1.3)]; SEGS = [(0, 16.6), (17.3, 19.35), (20.75, 26.9)]
sst = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def loess(x, v, at, sig, order=1):
    """local polynomial smoothing of samples (x, v) at the points `at`, Gaussian width per point (no lag on pans, no end bias)"""
    at = np.asarray(at, float); sig = np.broadcast_to(sig, at.shape); out = np.empty(len(at))
    for k, (a, s) in enumerate(zip(at, sig)):
        m = np.abs(x - a) < 3.2 * s + 2; d = x[m] - a; w = np.sqrt(np.exp(-.5 * (d / s) ** 2)); X = np.vander(d / s, order + 1, increasing=True); out[k] = np.linalg.lstsq(X * w[:, None], v[m] * w, rcond=None)[0][0]
    return out


def gain(t):
    """strength of the correction: 0 inside the roll-over and the whip, ramps outside (about 0.4-0.7 s of output time)"""
    g = np.ones_like(t)
    for a, b, p, q in OFF: g = np.minimum(g, 1 - sst((t - a + p) / p) * sst((b + q - t) / q))
    return g


def smooth_path(x, V, u, sig):
    """background path at the times u; every stretch between roll-over and whip is smoothed on its own"""
    out = np.zeros((len(u), V.shape[1]))
    for a, b in SEGS:
        m, q = (x / F >= a) & (x / F <= b), (u / F >= a) & (u / F <= b)
        if q.any(): out[q] = np.stack([loess(x[m], V[m, k], u[q], sig[q], 2) for k in range(V.shape[1])], 1)
    return out


def pictures():
    """picture -> (content frames, exact time u in source frames)"""
    T = PL.tm(); D = PL.dups(); M = set(T["mean"]); d = lambda n: next(q for q in range(n, -1, -1) if q not in D); U = {}
    for n in T["used"]: U[n] = ([d(n - 1), d(n), d(min(n + 1, N - 1))] if n in M else [d(n)], float(n))
    for o in T["out"]:
        a, b, f = o["s"][0]
        if f == 0 and a in M: U[a] = (U[a][0], o["u"])
    return U


def main():
    U = pictures(); pic = np.array(sorted(U)); u = np.array([U[i][1] for i in pic]); t = u / F; v = TM.speed(np.clip(t, 0, TM.T_END)); D = PL.dups()
    C = np.cumsum(np.load(WORK / "track.npz")["d"], 0); dis = np.array([i for i in range(N) if i not in D], float); Cd = C[dis.astype(int)]; here = np.array([C[U[i][0]].mean(0) for i in pic])
    him = t < 20.4; sg = np.where(him, np.clip(9 * v, 6, 20), np.clip(16 * v, 10, 32)); mx = np.where(him, 40 - 13 * sst((v - 1.2) / 1.3), 120.); my = np.where(him, 40 - 13 * sst((v - 1.2) / 1.3), ROOM - 6); mr = np.where(him, .008, .02)
    g = gain(t); lim = lambda e, m: m * np.tanh(e / m); e = smooth_path(dis, Cd, u, sg) - here; s = np.stack([lim(e[:, k], m) * g for k, m in enumerate((mx, my, mr))], 1)        # picture -> stabilised: + s
    k_of = TM.out_time(t); tk = np.array([p[0] for p in PL.CROP_W]); kk = TM.out_time(np.minimum(tk, TM.T_END)); w = PchipInterpolator(kk, [p[1] for p in PL.CROP_W])(np.clip(k_of, kk[0], kk[-1])); w = np.maximum(w, 1600.5); h = w * OH / OW      # zoom: monotone cubic in output time, no steps
    # horizontal target on a fine grid of source time, smoothed over ~0.6 s of output time
    f = WORK / "boxes.json"; B = {int(k): q for k, q in json.loads(f.read_text()).items()} if f.exists() else {}
    grid = np.arange(0, N, 2.); tg = grid / F; bx = np.array([PL.box_at(i) for i in grid])
    if B:
        fr = np.array(sorted(B), float); bb = np.array([B[int(i)] for i in fr], float)
        for j, i in enumerate(grid):
            m = np.abs(fr - i) <= 9
            if tg[j] < 16.2 and m.any(): bx[j, [0, 2]] = np.array([np.interp(i, fr, bb[:, c]) for c in (0, 2)])
            elif 17.55 < tg[j] < 19.3 and m.any(): bx[j, [0, 2]] = np.array([np.interp(i, fr, bb[:, c]) for c in (0, 2)])
    mid = (bx[:, 0] + bx[:, 2]) / 2; a, b = PL.CROP_X; sm = np.zeros(len(grid)); sq = np.clip(18 * TM.speed(np.clip(tg, 0, TM.T_END)), 9, 50)
    for p, q in ((0, 16.12), (17.5, 19.2)):                                                               # his path before the roll-over and in the close-up, each on its own
        j = (tg >= p) & (tg <= q); z = np.arange(len(grid))[(tg >= p - .3) & (tg <= q + .3)]; sm[z] = loess(grid[j], mid[j], grid[z], sq[z], 1)
    fol = np.where(tg <= a[-1][0], PL.ease(tg, a) * FW, PL.ease(tg, b) * FW); wt = np.where(tg < 17, 1 - sst((tg - 16.05) / .25), sst((tg - 17.5) / .3) * sst((19.4 - tg) / .3)); px = np.interp(u, grid, loess(grid, sm * wt + fol * (1 - wt), grid, 5., 1))
    y0 = ROOM + ((FH - h) / 2 - ROOM) * sst((t - 20.4) / 1.0); cy = y0 + h / 2
    qx, qy = px - s[:, 0], cy - s[:, 1]; M = {}; R0 = []
    for j, i in enumerate(pic):
        k = w[j] / OW; an = -s[j, 2]; R = np.array([[np.cos(an), -np.sin(an)], [np.sin(an), np.cos(an)]]) * k; c = np.array([qx[j], qy[j]]) - R @ np.array([(OW - 1) / 2, (OH - 1) / 2]); cr = np.array([[-.5, -.5], [OW - .5, -.5], [-.5, OH - .5], [OW - .5, OH - .5]]) @ R.T + c; r = PL.roi(int(i))
        for ax, lo, hi in ((0, r[0] + 1, r[2] - 1), (1, 1, FH - 1)):                                       # never outside the source (or the extracted ROI)
            d = max(lo - cr[:, ax].min(), 0) - max(cr[:, ax].max() - hi, 0); c[ax] += d; R0.append((abs(d), ax, int(i)))
        M[int(i)] = np.concatenate([R, c[:, None]], 1)
    json.dump({str(i): M[i].tolist() for i in M}, open(WORK / "cam.json", "w")); report(M, pic, u, t, v, w, here, Cd, dis, s, B, R0)


def report(M, pic, u, t, v, w, here, Cd, dis, s, B, R0):
    ctr = np.array([M[int(i)] @ np.array([(OW - 1) / 2, (OH - 1) / 2, 1]) for i in pic]); rel = (here[:, :2] - ctr) / (w / OW)[:, None]; raw = here[:, :2] / (np.median(w) / OW)
    hf = lambda p: np.stack([p[:, k] - loess(u, p[:, k], u, np.clip(12 * v, 6, 30), 2) for k in (0, 1)], 1); a, c = hf(raw), hf(rel)
    for x, y in ((0, 1.5), (1.5, 2.5), (2.5, 4.5), (4.5, 9), (9, 13.8), (13.8, 16), (16.3, 17.6), (17.7, 19.1), (21.3, 24), (24, 26.8)):
        m = (t >= x) & (t <= y); d = hf(s[:, :2] / (w / OW)[:, None]); print(f"  {x}-{y}s jitter rms, output px: background {np.sqrt((a[m] ** 2).mean(0)).round(1)} -> {np.sqrt((c[m] ** 2).mean(0)).round(1)}, given to him {np.sqrt((d[m] ** 2).mean(0)).round(1)}")
    print("crop pushed back into the source:", [(i, 'xy'[ax], round(d, 1)) for d, ax, i in R0 if d > .5][:12], "| width", w.min().round(), w.max().round(), "| max zoom per output frame %.2f %%" % (100 * np.abs(np.diff(w) / np.diff(TM.out_time(t)) / 30 / w[1:]).max()))
    if B:
        rows = []
        for i in pic:
            if int(i) not in B or i / F > 19.4: continue
            b = B[int(i)]; inv = np.linalg.inv(np.vstack([M[int(i)], [0, 0, 1]])); p = np.array([[b[0], b[1], 1], [b[2], b[3], 1]]) @ inv.T; rows.append((i / F, p[0, 0] / OW, 1 - p[1, 0] / OW))
        rows = np.array(rows); bad = rows[np.minimum(rows[:, 1], rows[:, 2]) < .03]; print("side margin < 3 %:", len(bad), "of", len(rows), "pictures", [(round(r[0], 2), round(r[1], 3), round(r[2], 3)) for r in bad[:: max(len(bad) // 12, 1)]])
    q = ctr[:, 0] / FW; print("crop centre / width:", {x: round(float(np.interp(x, t, q)), 3) for x in (.25, 2, 3.5, 6, 9, 12, 15.1, 16.3, 16.8, 17.2, 17.5, 18.5, 19.4, 20.4, 21.4, 24.2, 25.6, 26.8)}); sp = np.diff(ctr[:, 0]) / np.diff(TM.out_time(t)) / 30 / (w[1:] / OW); print("fastest crop move %.1f output px per output frame at t %.2f" % (np.abs(sp).max(), t[1:][np.abs(sp).argmax()]))


if __name__ == "__main__": main()

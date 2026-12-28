"""One virtual 9:16 camera. Background jitter (translation + roll) is removed with a smoothness judged in OUTPUT time, slow drift, roll-over and
whip stay; the correction fades to zero at t 16.3-17.6 and 19.2-20.9. He holds the camera, so whatever is taken from the background is given to him: with
him in the picture only the fast part goes and its size is limited, on the empty reef the correction is stronger. The crop hangs ~50 px below the top edge of the source (room for the
stabiliser) until t 20.4 and then eases to the vertical centre; horizontally it follows the middle of the diver's box or the planned fractions.
The background of a 3-frame mean is placed where it belongs at the exact output time (rounding u to a frame number would make the pan judder).
Reads work/track.npz, work/boxes.json ({picture: his box without the stick}, optional). Writes work/cam.json {picture: 2x3 matrix output px -> source px}.
   python -m pipeline.cam916                 first path, from the background track and his boxes
   python -m pipeline.cam916 --motion k n    after a first render: motion of him and of the background between neighbouring pictures -> work/motion_k.json
   python -m pipeline.cam916 --refine n      final path: both motions made even in OUTPUT time at once, elbow and watch 3 % inside as a hard limit
Why two steps: he holds the camera, so what is taken from the background is given to him. On the first path his edge jolted by up to 7 px per frame in the slow
section; the joint solution leaves less than 1 px there."""
import json, sys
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


def margin_push(cx, w, pic, t, B, m=.034, tau=12.):
    """smoothest sideways push of the crop centre (least bending over ~`tau` output frames) that keeps his box, elbow to watch, at least `m` of the crop width
    away from both sides; centred on him where he is wider than that allows. Not in the roll-over and the whip, where the path is the planned one"""
    from scipy.optimize import lsq_linear
    ok = np.array([int(i) in B and (x < 16.2 or 17.62 < x < 19.3) for i, x in zip(pic, t)]); o = TM.out_time(t) * 30; b = np.array([B.get(int(i), [np.nan] * 4) for i in pic], float); lo, hi = np.full(len(pic), -1e4), np.full(len(pic), 1e4)
    for k in np.flatnonzero(ok):                                                                          # the box of one picture may carry a stray blob: median of its neighbourhood
        n = ok & (np.abs(o - o[k]) < 2.6) & (np.abs(t - t[k]) < .25); x0, x1 = np.median(b[n, 0]), np.median(b[n, 2]); lo[k], hi[k] = x1 + m * w[k] - w[k] / 2 - cx[k], x0 - m * w[k] + w[k] / 2 - cx[k]
        e = lo[k] - hi[k]                                                                                # > 0: he does not fit; up to 12 % of the width he is centred, beyond that (fins, t < 0.7) the planned path stays
        if e > .12 * w[k]: lo[k], hi[k], ok[k] = -1e4, 1e4, False
        elif e > -6: c = (lo[k] + hi[k]) / 2; e = 3 + .15 * max(e, 0); lo[k], hi[k] = c - e, c + e
    g = np.arange(0, np.ceil(o.max()) + 1); q = np.interp(g, o, ok.astype(float)) > .99; L, H = np.where(q, np.interp(g, o, np.where(ok, lo, 0)), -1e4), np.where(q, np.interp(g, o, np.where(ok, hi, 0)), 1e4); tg = np.interp(g, o, t); z = (tg > 16.45) & (tg < 17.45) | (tg > 19.5); L[z], H[z] = -.01, .01
    n = len(g); D2 = np.diff(np.eye(n), 2, axis=0) * tau ** 2; r = lsq_linear(np.vstack([D2, np.eye(n)]), np.zeros(2 * n - 2), bounds=(L, H), method="bvls" if n < 100 else "trf", tol=1e-8, max_iter=400); return np.interp(o, g, r.x)


def pictures():
    """picture -> (content frames, exact time u in source frames)"""
    T = PL.tm(); D = PL.dups(); M = set(T["mean"]); d = lambda n: next(q for q in range(n, -1, -1) if q not in D); U = {}
    for n in T["used"]: U[n] = ([d(n - 1), d(n), d(min(n + 1, N - 1))] if n in M else [d(n)], float(n))
    for o in T["out"]:
        a, b, f = o["s"][0]
        if f == 0 and a in M: U[a] = (U[a][0], o["u"])
    return U


def plan():
    """first path: background jitter removed, crop centre on the planned line, his box inside"""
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
    qx, qy = px - s[:, 0], cy - s[:, 1]
    if B: qx = qx + margin_push(qx, w, pic, t, B)
    return dict(pic=pic, u=u, t=t, v=v, w=w, roll=s[:, 2], target=np.stack([px, cy], 1), centre=np.stack([qx, qy], 1), here=here, B=B, Cd=Cd, dis=dis, s=s)


def save(D, centre):
    """crop centre, zoom and roll -> matrices, never outside the source (or the extracted ROI) -> work/cam.json"""
    pic, w = D["pic"], D["w"]; M = {}; R0 = []
    for j, i in enumerate(pic):
        k = w[j] / OW; R = rot(-D["roll"][j]) * k; c = centre[j] - R @ np.array([(OW - 1) / 2, (OH - 1) / 2]); cr = np.array([[-.5, -.5], [OW - .5, -.5], [-.5, OH - .5], [OW - .5, OH - .5]]) @ R.T + c; r = PL.roi(int(i))
        for ax, lo, hi in ((0, r[0] + 1, r[2] - 1), (1, 1, FH - 1)): d = max(lo - cr[:, ax].min(), 0) - max(cr[:, ax].max() - hi, 0); c[ax] += d; R0.append((abs(d), ax, int(i)))
        M[int(i)] = np.concatenate([R, c[:, None]], 1)
    json.dump({str(i): M[i].tolist() for i in M}, open(WORK / "cam.json", "w")); s = np.concatenate([D["target"] - centre, D["roll"][:, None]], 1); report(M, pic, D["u"], D["t"], D["v"], w, D["here"], D["Cd"], D["dis"], s, D["B"], R0); return M


# ---- second step -------------------------------------------------------------------------------------------------------------------------------
rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
WEIGHT_BG = ([0, .9, 2.7, 4.3, 4.8, 13.5, 14., 16.3, 17.5, 19.3], [1., .8, .8, .8, .6, .6, .8, .8, .8, .8])          # how much the background counts against him (1), over source time


def motion(k, n):
    """between neighbouring pictures of the first render (work/crop_s, camera in cam.json): robust similarity of the optical flow on him and on the background -> source px"""
    import cv2; from . import alpha916 as AL; cv2.setNumThreads(1); U = PL.used(); out = []
    def grey(i): return (np.clip(cv2.resize(luma(load16(WORK / "crop_s" / f"{i:04d}.png")), (OW // 2, OH // 2), interpolation=cv2.INTER_AREA), 0, 1) ** .6 * 255).astype(np.uint8)
    def fit(P, V):
        w = np.ones(len(P))
        for _ in range(12):
            c = (P * w[:, None]).sum(0) / w.sum(); q = P - c; T = (V * w[:, None]).sum(0) / w.sum(); r2 = (w * (q ** 2).sum(1)).sum(); d = V - T; a = (w * (q * d).sum(1)).sum() / r2; b = (w * (q[:, 0] * d[:, 1] - q[:, 1] * d[:, 0])).sum() / r2
            e = np.hypot(*(d - np.stack([a * q[:, 0] - b * q[:, 1], b * q[:, 0] + a * q[:, 1]], 1)).T); w = 1 / (1 + (e / (1.5 * np.median(e) + .05)) ** 2)
        return c, T
    for i, j in list(zip(U[:-1], U[1:]))[k::n]:
        A, B = grey(i), grey(j); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(A, B, None); al = cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0); al = np.zeros(A.shape, np.uint8) if al is None else cv2.resize(al, A.shape[::-1], interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(A.astype(np.float32), (0, 0), 1.5); g = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); h = cv2.erode((al > 200).astype(np.uint8), np.ones((5, 5))) > 0; r = []
        if i / F < .95: h[400:, :370] = False                                                             # the kicking legs are not a camera movement
        for m in (h, cv2.dilate((al > 20).astype(np.uint8), np.ones((25, 25))) == 0):
            if m.sum() < 4000: r.append(None); continue
            y, x = np.nonzero(m & (g > np.percentile(g[m], 70))); st = max(len(y) // 6000, 1); y, x = y[::st], x[::st]; c, T = fit(np.stack([x, y], 1) * 2. + .5, f[y, x].astype(float) * 2); C = AL.cam(i), AL.cam(j); r.append(dict(p=(C[0][:, :2] @ c + C[0][:, 2]).tolist(), q=(C[1][:, :2] @ (c + T) + C[1][:, 2]).tolist()))
        out.append([i, j] + r)
    json.dump(out, open(WORK / f"motion_{k}.json", "w")); print(f"[motion{k}] {len(out)} pairs", flush=True)


def limits(D, m=.0325, slack=.003):
    """hard limits of the crop centre. Asked of the sides: 3.25 % margin to elbow and watch, or what is possible minus 0.3 % (he is centred there)"""
    pic, t, w, B = D["pic"], D["t"], D["w"], D["B"]; r = np.abs(D["roll"]); hw, hh = w / 2 + r * w * 16 / 18 + 1.5, w * 16 / 18 + r * w / 2 + 1.5; R = np.array([PL.roi(int(i)) for i in pic]); L, H = np.stack([R[:, 0] + hw, hh], 1), np.stack([R[:, 2] - hw, FH - hh], 1); ok = np.array([int(i) in B and (.75 < x < 16.2 or 17.62 < x < 19.3) for i, x in zip(pic, t)]); b = np.array([B.get(int(i), [np.nan] * 4) for i in pic], float); lo, hi = L.copy(), H.copy()
    for k in np.flatnonzero(ok): q = ok & (np.abs(pic - pic[k]) <= 5); x0, x1 = np.median(b[q, 0]), np.median(b[q, 2]); c = min(m, (1 - (x1 - x0) / w[k]) / 2 - slack); lo[k, 0], hi[k, 0] = np.clip([x1 + c * w[k] - w[k] / 2, x0 - c * w[k] + w[k] / 2], L[k, 0], H[k, 0])      # box = median of +-5 source frames
    return lo, hi


def refine(n, tau=5., huber=15., hard=1e6):
    """least squares over all crop centres at once: accelerations of him and of the background in the output (per output frame^2) + a weak pull to the planned line"""
    D = plan(); pic, t, w, target, here = D["pic"].astype(int), D["t"], D["w"], D["target"], D["here"]; N_ = len(pic); s = w / OW; g = gain(t); S = np.array([a + f * (b - a) for a, b, f in (o["s"][0] for o in PL.tm()["out"])], float)
    o = np.interp(pic, S, np.arange(len(S))) + np.minimum(pic - S[0], 0) / (S[1] - S[0]) + np.maximum(pic - S[-1], 0) / (S[-1] - S[-2]); MO = {(r[0], r[1]): r[2] for k in range(n) for r in json.load(open(WORK / f"motion_{k}.json"))}; K = N_ - 2; E = [rot(-D["roll"][k]).T / s[k] for k in range(N_)]
    def side(k, d):                                                                                      # nearest picture at least 3/4 of an output frame away: two pictures shown at almost the same moment must not jump either
        j = k + d
        while 0 < j < N_ - 1 and abs(o[j] - o[k]) < .75: j += d
        return j
    lr = [(side(k, -1), side(k, 1)) for k in range(1, N_ - 1)]; gap = np.array([min(o[k + 1] - o[l], o[r] - o[k + 1]) for k, (l, r) in enumerate(lr)])
    def system(points):
        """position of a body in the output: P = const - E c, const summed over the pairs -> acceleration rows A x + b (px per output frame^2) for the pictures 1..N-2"""
        C_ = np.zeros((N_, 2)); A = np.zeros((2 * K, 2 * N_)); b = np.full((K, 2), np.nan); hole = np.zeros(N_, int)
        for k, z in enumerate(points): hole[k + 1] = hole[k] + (z is None); C_[k + 1] = C_[k] + (0 if z is None else E[k + 1] @ np.array(z["q"]) - E[k] @ np.array(z["p"]))
        for k, (l, r) in enumerate(lr):
            k1 = k + 1; m = (o[r] - o[l]) / 2; al, ar = 1 / (o[k1] - o[l]) / m, 1 / (o[r] - o[k1]) / m
            for j, v in ((l, al), (k1, -al - ar), (r, ar)): A[2 * k:2 * k + 2, 2 * j:2 * j + 2] -= v * E[j]
            if hole[r] == hole[l]: b[k] = al * C_[l] - (al + ar) * C_[k1] + ar * C_[r]
        return A, b.ravel()
    far = [dict(p=target[k], q=target[k] + here[k + 1, :2] - here[k, :2] + (here[k + 1, 2] - here[k, 2]) * np.array([FH / 2 - target[k, 1], target[k, 0] - FW / 2])) for k in range(N_ - 1)]
    him, bg = system([MO[(pic[k], pic[k + 1])] for k in range(N_ - 1)]), system(far); lo, hi = (v.ravel() for v in limits(D)); T = target.ravel(); x = np.clip(T, lo, hi); two = lambda v: np.repeat(v, 2); near = np.minimum(gap / .75, 1) ** 2; gi = g[1:-1]; q = 2.5 * tau ** 4
    W = (np.where(t < 19.6, 1., 0.)[1:-1], np.where(t < 19.6, np.interp(t, *WEIGHT_BG), 1.)[1:-1])
    for it in range(80):
        M, r = np.eye(2 * N_), T.copy()
        for (A, b), wt in zip((him, bg), W): e = b + A @ x; ok = np.isfinite(e); v = np.where(ok, two(np.minimum(1, huber / np.maximum(np.linalg.norm(np.nan_to_num(e).reshape(-1, 2), axis=1), 1e-6)) * wt * near * gi), 0) * q; M += A.T @ (v[:, None] * A); r -= A.T @ (v * np.where(ok, b, 0))
        v = two((1 - gi) * near) * q / 2; A = bg[0]; M += A.T @ (v[:, None] * A); r += A.T @ (v * (A @ T)); a, c = x < lo, x > hi                 # roll-over and whip: the planned path
        for _ in range(12):
            p = np.where(a | c, hard, 0.); y = np.linalg.solve(M + np.diag(p), r + p * np.where(a, lo, hi)); a2, c2 = y < lo - 1e-6, y > hi + 1e-6
            if (a2 == a).all() and (c2 == c).all(): break
            a, c = a2, c2
        d = np.abs(y - x).max(); x = y
        if d < .05: break
    centre = np.clip(x, lo, hi).reshape(-1, 2); print(f"joint path: {it + 1} iterations, last change {d:.2f} px; output acceleration in px per frame^2, median / p90, him and background, before -> after")
    J = lambda S, c: np.where(gap < .7, np.nan, np.linalg.norm((S[1] + S[0] @ c.ravel()).reshape(-1, 2), axis=1)); f2 = lambda v: "-" if not np.isfinite(v).any() else f"{np.nanmedian(v):.1f}/{np.nanpercentile(v, 90):.1f}"
    for a, b in ((0, .9), (.9, 2.7), (2.7, 3.25), (3.25, 3.8), (3.8, 4.5), (4.5, 13.8), (13.8, 16.35), (16.35, 17.6), (17.6, 19.3), (20.9, 24.8), (24.8, 27)): m = (t[1:-1] >= a) & (t[1:-1] < b); print(f"  t {a}-{b}: " + ", ".join(f"{nm} {f2(J(S, D['centre'])[m])} -> {f2(J(S, centre)[m])}" for nm, S in (("him", him), ("background", bg))))
    save(D, centre)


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


if __name__ == "__main__":
    if "--motion" in sys.argv: motion(*map(int, sys.argv[-2:]))
    elif "--refine" in sys.argv: refine(int(sys.argv[-1]))
    else: D = plan(); save(D, D["centre"])

"""Diver grade: skin, white shorts and dark gear each get one quadratic Lab -> Lab transform, fitted on the three pairs together with equal weight per photo; a small Lab offset, smooth in time,
puts the class medians on the brief's targets.     python -m pipeline.diver --fit | --offsets n"""
import argparse, json
import numpy as np, cv2
from .common import *
from . import plan as PL, bglook as BG
CLS = ["skin", "shorts", "gear"]; KEY = {1: "A", 2: "B", 3: "C"}
TGT = dict(skin=np.array([[70, 0, 10], [66, -5, 7], [62, 0, 12]], float), shorts=np.array([[88, -7, -12], [93, -8, -9], [81, -6, -19]], float), gear=np.array([[17, -9, -9], [17, -9, -9], [11, -3, -3]], float))
KEEP = 2.3
MU, SD = np.array([48, -20, -18], np.float32), np.array([14, 5, 8], np.float32); ELL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
unlab = BG.unlab


def feats(x): L, a, b = np.moveaxis((x - MU) / SD, -1, 0); return np.stack([np.ones_like(L), L, a, b, L * L, a * a, b * b, L * a, L * b, a * b], -1)


def solve(X, Y, w, ph, lam=4e-3, it=15):
    """robust (Huber) ridge fit; X source Lab, Y graded Lab, ph = photo index: small per-photo intercepts keep the conflicts between the photos out of the curve and are the offsets blended over time"""
    A = np.concatenate([feats(X).astype(float), (ph[:, None] == np.arange(3)).astype(float)], 1); C = np.zeros((13, 3)); R = lam * np.diag([0, .1, .3, .3, 1, 1, 1, 1, 1, 1., .5, .5, .5])
    for c in range(3):
        r = np.ones(len(A))
        for _ in range(it): W = w * r; W = W / W.sum(); C[:, c] = np.linalg.solve((A * W[:, None]).T @ A + R, (A * W[:, None]).T @ Y[:, c]); e = np.abs(A @ C[:, c] - Y[:, c]); r = np.minimum(1, 3.0 / np.maximum(e, 1e-6))
    return C[:10], C[10:]


def apply(x, C, lo, hi):
    """inputs are clamped to the fitted range (3 % tails), the rest of L continues with slope 1"""
    q = np.clip(x, lo, hi).astype(np.float32); o = feats(q) @ C.astype(np.float32); o[..., 0] += (x[..., 0] - q[..., 0]) * 1.0; return o.astype(np.float32)


def small(m, r): F = np.zeros((PL.FH, PL.FW), np.float32); F[r[1]:r[3], r[0]:r[2]] = m; return cv2.resize(F, (BG.W, BG.H), interpolation=cv2.INTER_AREA)


def pure(k):
    """source and graded Lab of photo k at 1060 x 928 with the masks of pure class pixels (alpha eroded, one class only)"""
    i = ANCHORS[k]; x, y = BG.register(k); r = PL.roi(i); f = WORK / "alpha" / f"{i:04d}.png"
    if f.exists(): a = cv2.imread(str(f), 0).astype(np.float32) / 255
    else: from . import masks as MK; a = (MK.sam_mask(i) > .5).astype(np.float32)
    c = cv2.imread(str(WORK / "cls" / f"{i:04d}.png")); g, h = c[..., 2].astype(np.float32) / 255, c[..., 1].astype(np.float32) / 255; al, g, h = small(a, r), small(g * (a > .5), r), small(h * (a > .5), r); sk = np.clip(al - g - h, 0, 1); q = cv2.erode((al > .98).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return BG.lab(x), BG.lab(y), {"skin": q & (sk > .96), "shorts": q & (h > .96), "gear": q & (g > .94)}, i


def fit():
    P = {k: pure(k) for k in (1, 2, 3)}; out = {}; off = {}
    for c in CLS:
        X = [P[k][0][P[k][2][c]] for k in P]; Y = [P[k][1][P[k][2][c]] for k in P]; w = []
        for x in X:                                                    # equal weight per photo, flattened over L* so highlights and shadows count
            n, e = np.histogram(x[:, 0], 16); v = 1 / np.sqrt(np.maximum(n[np.clip(np.digitize(x[:, 0], e) - 1, 0, 15)], 8)); w.append(v / v.sum())
        XX, YY, W = np.concatenate(X), np.concatenate(Y), np.concatenate(w); C, own = solve(XX, YY, W, np.repeat(np.arange(3), [len(x) for x in X])); lo, hi = np.percentile(XX, [.5, 99.5], axis=0); out[c] = C; out[c + "_lo"], out[c + "_hi"] = lo, hi; off[c] = []
        for n, k in enumerate(P):
            # best pixel match, at most KEEP away from the brief's medians
            t = TGT[c][n]; m = np.median(grade(X[n][None], c, out, own[n])[0], 0); f = own[n] + np.clip(m, t - KEEP, t + KEEP) - m; o = grade(X[n][None], c, out, f)[0]; d = deltaE2000(unlab(o[None]), unlab(Y[n][None])); off[c].append(f); print(f"{c:6s} {KEY[k]}: px {len(o):5d} dE00 {d.mean():.1f} with offset | median ours {np.median(o, 0).round(1)} photo {np.median(Y[n], 0).round(1)} brief {t} offset {f.round(1)}" + (f" | highlights photo {np.median(Y[n][Y[n][:, 0] > 80], 0).round(0)} ours {np.median(o[Y[n][:, 0] > 80], 0).round(0)} | shadows photo {np.median(Y[n][Y[n][:, 0] < 48], 0).round(0)} ours {np.median(o[Y[n][:, 0] < 48], 0).round(0)}" if c == "skin" and k == 3 else ""))
        out[c + "_off"] = np.array(off[c])
    np.savez(WORK / "diver.npz", **out)


roll = lambda v, k, r: np.where(v > k, k + r * (1 - np.exp(-np.maximum(v - k, 0) / r)), v)


def grade(x, c, Z, off=0):
    """one class: transform + offset + limits (a* <= 12, b* <= 22 and a roll-off above L* 84 for skin, so the sunlit shoulder in C survives)"""
    o = apply(x, Z[c], Z[c + "_lo"], Z[c + "_hi"]) + np.float32(off); L, a, b = np.moveaxis(o, -1, 0)
    if c == "skin": L = roll(L, 84, 9); a = np.minimum(roll(a, 9, 3), 12); b = np.minimum(roll(b, 17, 5), 22); a = -roll(-a, 11, 3); b = -roll(-b, 2, 3)
    if c == "shorts": L = roll(L, 90, 7)
    if c == "gear": L = np.maximum(-roll(-L, -8, 5), 2)
    return np.stack([L, a, b], -1).astype(np.float32)


def skin_hue(o, i):
    """hands: the brightest hazy skin came out almost white beside a tan forearm (t 10.6-12.6) -> the forearm's hue, brightness unchanged.  Shaded skin (t > 11) came out grey-green -> never cooler than the shaded arm"""
    L, a, b = np.moveaxis(o, -1, 0); ramp = lambda lo, hi: float(np.clip((i - lo) / (hi - lo), 0, 1)); q = ramp(319, 327) * (1 - ramp(400, 412))
    if q > 0: w = q * np.clip((L - 68) / 8, 0, 1); b = b + w * np.maximum(np.interp(L, [70, 80, 90], [10.0, 10.5, 9.0]) - b, 0) * .9; a = a + w * np.maximum(-3.5 - a, 0) * .8
    q = ramp(331, 341)
    if q > 0: lo = lambda v, k, r: np.where(v < k, k - r * (1 - np.exp(-(k - np.minimum(v, k)) / r)), v); a = a + q * (lo(a, -9.0, 2.0) - a); b = b + q * (lo(b, 2.5, 1.5) - b)
    return np.stack([L, a, b], -1).astype(np.float32)


class Diver:
    def __init__(s):
        z = np.load(WORK / "diver.npz"); s.Z = {k: z[k] for k in z.files}; p = WORK / "diver_off.npz"; s.off = np.load(p) if p.exists() else None; s.T = np.array([ANCHORS[k] for k in (1, 2, 3)], float)

    def lerp(s, v, i):
        """value between the references, smoothstep in time"""
        j = int(np.clip(np.searchsorted(s.T, i, side="right") - 1, 0, 1)); f = np.clip((i - s.T[j]) / (s.T[j + 1] - s.T[j]), 0, 1); f = f * f * (3 - 2 * f); return (1 - f) * v[j] + f * v[j + 1]

    def offset(s, c, i): return s.off[c][i] if s.off is not None else s.lerp(s.Z[c + "_off"], i)

    def __call__(s, x, g, h, i):
        """x: Lab of his own colour, g / h: gear / shorts weights -> graded Lab, classes mixed over their soft borders; the yellow snorkel tip (visible from t 11.3) keeps its colour"""
        k = np.clip(1 - g - h, 0, 1)[..., None]; o = k * skin_hue(grade(x, "skin", s.Z, s.offset("skin", i)), i) + h[..., None] * grade(x, "shorts", s.Z, s.offset("shorts", i)) + g[..., None] * grade(x, "gear", s.Z, s.offset("gear", i))
        if i < 331: return o
        u = tip(x)
        if u.max() < .2: return o
        y = np.stack([np.clip(88 + 1.2 * (x[..., 0] - 57.3), 60, 91), np.full(u.shape, -4.0), np.clip(29 + 2.0 * (x[..., 2] - 1.2), 16, 36)], -1).astype(np.float32); return o * (1 - u[..., None]) + y * u[..., None]      # photo C: 88, -4, 28 (up to 36)


ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def tip(x):
    """yellow snorkel tip in the source: a* -29..-33, b* -6..1, L* 54..60 (his skin never goes below a* -27)"""
    t = ss(27.2, 29.0, -x[..., 1]) * ss(-9.5, -7.5, x[..., 2]) * ss(45, 50, x[..., 0]); return np.clip(cv2.GaussianBlur(cv2.dilate(t.astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), .9), 0, 1)


def med_one(i):
    """class medians of one frame, graded with the offsets blended between the photos"""
    cv2.setNumThreads(1); D = Diver(); D.off = None; al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255; c = cv2.imread(str(WORK / "cls" / f"{i:04d}.png")).astype(np.float32) / 255; ys, xs = np.nonzero(al > .5); q = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; x = BG.lab(load16(WORK / "fg" / f"{i:04d}.png")[q]); e = cv2.erode((al[q] > .98).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; g, h = c[q][..., 2], c[q][..., 1]; R = []
    for n, m in (("skin", e & (g + h < .04)), ("shorts", e & (h > .96)), ("gear", e & (g > .94))): v = x[m]; v = v[::max(len(v) // 15000, 1)]; R.append([*(np.median(grade(v[None], n, D.Z, D.offset(n, i))[0], 0) if len(v) > 150 else [np.nan] * 3), m.sum()])
    return i, R


def offsets(n):
    """offset per frame = blend between A, B, C + what keeps the medians on the line between the photos; smoothed over ~1 s, limited, zero at the photos"""
    from multiprocessing import Pool; U = PL.used(); D = Diver(); D.off = None
    with Pool(n) as P: R = dict(P.imap_unordered(med_one, U, chunksize=4))
    fr = np.array(sorted(R)); t = np.arange(PL.NSRC, dtype=float); O = {}
    for c, nm in enumerate(CLS):
        v = np.array([R[i][c] for i in fr], float); A = np.stack([v[list(fr).index(ANCHORS[k])][:3] for k in (1, 2, 3)]); T = np.stack([D.lerp(A, i) for i in fr]); d = T - v[:, :3]; base = np.stack([D.lerp(D.Z[nm + "_off"], i) for i in range(PL.NSRC)]); w = np.sqrt(np.minimum(v[:, 3], 8000)) * np.isfinite(d[:, 0]); lim = np.array([3.0, 4.0, 5.0]); d = np.clip(np.nan_to_num(d), -2.5 * lim, 2.5 * lim); G = np.exp(-.5 * ((t[:, None] - fr[None]) / 30.0) ** 2) * w[None]; sm = (G @ d) / np.maximum(G.sum(1), 1e-6)[:, None]; sm = np.clip(sm - np.stack([D.lerp(sm[[ANCHORS[k] for k in (1, 2, 3)]], i) for i in range(PL.NSRC)]), -lim, lim); O[nm] = (base + sm).astype(np.float32)
        e = d - sm[fr]; print(f"{nm:6s} medians off the A-B-C line before: p5/p95 L {np.percentile(d[:, 0], [5, 95]).round(1)} a {np.percentile(d[:, 1], [5, 95]).round(1)} b {np.percentile(d[:, 2], [5, 95]).round(1)} | after: L {np.percentile(e[:, 0], [5, 95]).round(1)} a {np.percentile(e[:, 1], [5, 95]).round(1)} b {np.percentile(e[:, 2], [5, 95]).round(1)}")
    np.savez(WORK / "diver_off.npz", **O)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fit", action="store_true"); ap.add_argument("--offsets", type=int); a = ap.parse_args(); cv2.setNumThreads(2); np.set_printoptions(suppress=True, linewidth=220)
    if a.fit: (WORK / "diver_off.npz").unlink(missing_ok=True); fit()
    if a.offsets: offsets(a.offsets)

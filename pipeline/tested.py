"""Time map, looks, skin, edge and clarity of the brief, tested on this clip by its author. Used unchanged.
Colours are OpenCV float Lab (L* 0-100), images are RGB float 0-1. k = output px per photo px (1060x928 photo)."""
import numpy as np
SECT = [(0, .5, .5), (.9, 2.7, 2), (3.25, 3.8, .25), (4.5, 13.8, None), (14.5, 15.5, 1), (16.35, 17.35, .5),
        (17.75, 19.2, 1), (19.5, 21.0, 4), (21.4, 24.6, 2.5), (25.2, 25.7, 1), (26.05, 26.8, .5)]   # from s, to s, speed
def curve(F, n=26801):
    t = np.linspace(0, SECT[-1][1], n); v = np.empty(n); S = [(a, b, s or F) for a, b, s in SECT]
    for k, (a, b, s) in enumerate(S):
        v[(t >= a) & (t <= b)] = s
        if k + 1 < len(S):
            a2, _, s2 = S[k + 1]; m = (t > b) & (t < a2); u = (t[m] - b) / (a2 - b); v[m] = s + (s2 - s) * u * u * (3 - 2 * u)
    return t, v, np.concatenate([[0], np.cumsum(.5 * (1 / v[1:] + 1 / v[:-1]) * np.diff(t))])          # source s, speed, output s
def build(fps, seconds=20.0):                            # -> 600 output frames in source-frame units
    lo, hi = 1.0, 12.0
    for _ in range(50):                                  # the one free speed makes the total exactly 20 s
        F = (lo + hi) / 2; lo, hi = (F, hi) if curve(F)[2][-1] > seconds else (lo, F)
    t, v, o = curve(F); K = np.arange(int(seconds * 30)); ts = np.interp(K * o[-1] / (len(K) - 1), o, t); sp = np.interp(ts, t, v); x = ts * fps; off = np.full(len(K), np.nan)
    for a, b, s in SECT:                                 # lock constant-speed sections to the source grid: no needless interpolation
        i = np.flatnonzero((ts >= a) & (ts <= b))
        if s in (.25, .5, 1): g = .5 if s == .25 else 1; off[i] = round(x[i[0]] / g) * g + (i - i[0]) * s * round(fps / 30) - x[i]
        else: off[i[len(i) // 2]] = 0
    k = np.flatnonzero(~np.isnan(off)); x = np.clip(x + np.interp(K, k, off[k]), 0, SECT[-1][1] * fps); fr = []
    for u, s in zip(x, sp):
        n = int(round(u)); fr.append(("mean", n - 1, n, n + 1) if s >= 2.4 else ("real", n) if s >= .97 or abs(u - n) < .1 else ("rife", int(u), int(u) + 1, round(float(u % 1), 2)))
    return F, x, sp, fr                                  # mean = 180-degree shutter, average the 3 real frames in linear light


import cv2
from scipy.ndimage import distance_transform_edt as edt
W, H, S = 1060, 928, 4                                   # size of the graded photos; base maps are W/4 x H/4
lab = lambda rgb: cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
blur = lambda z, s: cv2.GaussianBlur(z.astype(np.float32), (0, 0), s)
small = lambda z: cv2.resize(z.astype(np.float32), (W // S, H // S), interpolation=cv2.INTER_AREA)
big = lambda z: cv2.resize(z.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)).astype(np.float32)
lin = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)
def ridge(A, B, lam):
    A = A.astype(float); return np.linalg.solve(A.T @ A + lam * len(A) * np.diag([0] + [1] * (A.shape[1] - 1)), A.T @ B)

# 1. DEPTH, read from the water: median ln(G/R) and ln(B/G) of open water in linear light. bad = diver + stick, dilated
def cast(rgb, bad):
    g = rgb[..., 1]; lo, hi = np.percentile(g[~bad], [25, 75]); y = lin(rgb[~bad & (g > lo) & (g < hi)]) + 2e-3
    return np.array([np.median(np.log(y[:, 1] / y[:, 0])), np.median(np.log(y[:, 2] / y[:, 1]))])
def to_cast(rgb, c, ref):                                # the same picture as if filmed at the depth of a reference
    y = lin(rgb); y[..., 0] *= np.exp(c[0] - ref[0]); y[..., 2] *= np.exp(ref[1] - c[1]); return enc(y).clip(0, 1).astype(np.float32)

# 2. SEA look, one model per photo (A, B): smooth base colour + measured detail gain (this is the dehaze, clarity and contrast)
def lowpass(L, bad, s=3.):                               # Lab at W x H -> W/4 x H/4, diver and stick left out
    v = (small(bad) < .01).astype(np.float32); return blur(small(L) * v[..., None], s) / np.maximum(blur(v, s), 1e-3)[..., None]
def feats(l, M):                                         # source colour + position in the source frame
    y, x = np.mgrid[0:l.shape[0], 0:l.shape[1]]; X, Y = (x + .5) / l.shape[1] * 2 - 1, (y + .5) / l.shape[0] * 2 - 1
    L, a, b = np.moveaxis(np.clip((l - M["mu"]) / M["sd"], -3, 3), -1, 0)
    return np.stack([np.ones_like(L), L, a, b, L*L, a*a, b*b, L*a, L*b, a*b, L**3, X, Y, X*X, Y*Y, X*Y], -1).astype(np.float32)
NODES = np.arange(20, 91, 10.)
def fit_sea(src, ref, bad):
    l, g, k = lowpass(src, bad), lowpass(ref, bad), small(bad) < .01; M = dict(mu=l[k].mean(0), sd=l[k].std(0)); F = feats(l, M)
    M["C"] = ridge(F[k], g[k], 2e-3); w = k.astype(np.float32); M["res"] = blur((g - F @ M["C"]) * w[..., None], 12) / np.maximum(blur(w, 12), 1e-3)[..., None]
    B, ds, dg = big(base(M, l))[..., 0], (src - big(l))[..., 0], ref - big(g); G = np.full((8, 3), np.nan)
    for j, n in enumerate(NODES):
        q = ~bad & (np.abs(B - n) < 6)
        if q.sum() > 500: G[j] = (ds[q, None] * dg[q]).sum(0) / (ds[q] ** 2).sum()
    ok = ~np.isnan(G[:, 0]); M["gain"] = np.stack([np.interp(NODES, NODES[ok], G[ok, c]) for c in range(3)], 1); return M
def base(M, l): return (feats(l, M) @ M["C"] + M["res"]).astype(np.float32)
def sea(M, src, b, l, k=1.):                             # src: Lab at any size; b, l: base() and lowpass() sampled at the same pixels
    g = np.stack([np.interp(b[..., 0], NODES, M["gain"][:, c]) for c in range(3)], -1); return guard(b + g * (src - l)[..., :1], src, k)
def guard(o, src, k=1.):                                 # water never turns warm; the clipped sun rolls off to a soft white
    h = ss(88., 97., blur(src[..., 0], 2 * k))[..., None]; o = np.stack([o[..., 0], np.minimum(o[..., 1], -3), np.minimum(o[..., 2], 1)], -1)
    return (o * (1 - h) + np.array([98, -2, -1.]) * h).astype(np.float32)

# 3. REEF look (C): open water by curves of L*, seabed by two linear branches, hazy and near, chosen by its own b*
def seabed_feats(x, ch):                                 # clamped to the colour range of photo C
    L, a, b = np.minimum(x[..., 0], 46), np.maximum(ch[..., 1], -20), np.clip(ch[..., 2], -26, 2)
    f = np.stack([np.ones_like(L), L, L * L / 40, a, b], -1); w = ss(-14., -7., b)[..., None]; return np.concatenate([f * (1 - w), f * w], -1)
def fit_reef(src, ref, seabed, water):                   # boolean masks, eroded by ~5 px
    X, Y = blur(src, 1.5), blur(ref, 1.5); n = np.arange(22, 82, 4.); d = np.array([np.median((Y - X)[water & (np.abs(X[..., 0] - v) < 3)], 0) for v in n])
    d[:, 1] = np.minimum(d[:, 1], -2); R = dict(n=n, d=d, C=ridge(seabed_feats(X, X)[seabed], Y[seabed], 1e-6)); w = small(water)
    R["res"] = blur(small(Y - curves(R, X)) * w[..., None], 12) / np.maximum(blur(w, 12), .02)[..., None]; return R          # smooth leftover on the water of C, W/4 x H/4
def curves(R, x): return x + np.stack([np.interp(x[..., 0], R["n"], R["d"][:, c]) for c in range(3)], -1)
def reef(R, src, ch, m, k=1., field=0.):                 # ch: src with a*, b* smoothed (guided filter, ~3k px); m: soft seabed mask; field: R["res"] sampled at the output pixels x its fade
    m = (m * ss(-24., -19., ch[..., 2]))[..., None]      # hazy, water-blue seabed falls back to the water curves
    wa = curves(R, np.concatenate([src[..., :1], ch[..., 1:]], -1)) + field
    sb = seabed_feats(src, ch) @ R["C"]; L = sb[..., 0]; L = np.where(L > 60, 60 + 16 * (1 - np.exp(-np.maximum(L - 60, 0) / 16)), L)
    return (m * np.stack([L, np.minimum(sb[..., 1], -5), np.minimum(sb[..., 2], 12)], -1) + (1 - m) * guard(wa, src, k)).astype(np.float32)

# 4. SKIN, rebuilt from brightness: red is clipped to 0 in most of it, so there is no colour left to amplify
IN    = [0, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 22, 27, 33, 40, 55, 70, 100]                    # source L*
OUT_A = [2, 8.9, 11.5, 14, 17, 19.5, 21, 23, 24, 26, 31, 36, 41.5, 50, 57.5, 70, 81, 95]      # graded L* measured on photo A
OUT_B = [2, 8, 10.4, 13.6, 16.3, 18.7, 20.7, 24.7, 28.4, 32, 36, 42, 49, 57.5, 65, 74, 83, 95]        # and on photo B
COL_A = np.array([[7.28, 6.57], [-.214, -.43], [1.017, .38], [.848, .807], [.22, .453]])      # a*, b* from (1, source L*, a*, b*, graded L*)
COL_B = np.array([[7.24, 6.91], [-.167, -.741], [.255, -.424], [.773, 1.614], [.106, .523]])
def skin(F, w, lit=0., k=1.):                            # F: his colour from edge(); w: 0 = A, 1 = B; lit: 0 = back-lit as in A and B, 1 = front-lit
    s = np.stack([F[..., 0], blur(F[..., 1], 4 * k), blur(F[..., 2], 4 * k)], -1); o = 0
    for v, T, C in ((1 - w, OUT_A, COL_A), (w, OUT_B, COL_B)):
        L = np.interp(F[..., 0], IN, T)[..., None]; c = np.concatenate([np.ones_like(L), s, L], -1) @ C
        o = o + v * np.concatenate([L, np.clip(c[..., :1], -1.5, 7), np.clip(c[..., 1:], 2.5, 13)], -1)
    f = (ss(12., 32., o[..., 0]) * lit)[..., None]; d = .4 * (F - blur(F, 12 * k))[..., 1:]
    return np.concatenate([o[..., :1], o[..., 1:] * (1 - f) + (np.array([7., 14.]) + d) * f], -1).astype(np.float32)

# 5. EDGE: exact alpha between his own colour just inside and the water just outside, plus both clean colours
def fill(a, known): _, i = edt(~known, return_indices=True); return np.where(known[..., None], a, blur(a[i[0], i[1]], 2)).astype(np.float32)
def edge(src, matte, r=10):                              # src: Lab at output size; matte: soft alpha 0-1
    E = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2); m = (matte > .5).astype(np.uint8); inn, out = cv2.erode(m, E(r)) > 0, cv2.dilate(m, E(r)) > 0
    F, P = fill(src, inn), fill(src, ~out); d = P - F; a = ss(.06, .94, ((P - src) * d).sum(-1) / np.maximum((d * d).sum(-1), 9))
    L, w = src[..., 0], (~out).astype(np.float32); n = np.maximum(blur(w, 12), 1e-3); mu = blur(L * w, 12) / n; sd = np.sqrt(np.maximum(blur(L * L * w, 12) / n - mu * mu, 0))
    t = ss(18., 30., blur(d[..., 0], 4)) * (1 - ss(3., 6., sd))          # trust: he is clearly darker than the water and the water is calm; elsewhere keep the matte
    a = np.where(out & ~inn, t * a + (1 - t) * matte, matte) * (cv2.dilate(m, E(3)) > 0)
    return a, fill(src, cv2.erode((a > .97).astype(np.uint8), E(2)) > 0), fill(src, cv2.dilate((a > .03).astype(np.uint8), E(4)) == 0)      # alpha, his colour, water colour

# 6. CLARITY on luma only, by detail size (sigmas in photo px); core: ignores noise and compression blocks
def clarity(o, g, k=1., core=.4):
    L = o[..., 0]; b = [blur(L, a * k) - blur(L, c * k) for a, c in ((1.5, 4), (4, 12), (12, 40))]
    L = L + sum(q * np.sign(x) * np.maximum(np.abs(x) - core, 0) for q, x in zip(g, b)); return np.concatenate([np.clip(L, 0, 99)[..., None], o[..., 1:]], -1).astype(np.float32)

import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d as gf, distance_transform_edt as edt
from scipy.optimize import minimize

# ---------- 0. MEASURED ON THE CLIP: t (s), eel box x0 y0 x1 y1, near eye: centre x y, half length, half width, lean. Source px of the 1520 x 2704 picture
TABLE = np.array([
    (0.0, 528, 1520, 726, 1796, 645, 1653, 16, 8, 22), (2.0, 576, 1530, 778, 1816, 704, 1681, 16, 8, 16), (4.0, 590, 1520, 780, 1806, 707, 1675, 17, 8, 14),
    (6.01, 606, 1584, 802, 1870, 721, 1761, 17, 8, 14), (8.01, 642, 1644, 862, 1944, 769, 1849, 19, 8, 16), (10.01, 640, 1544, 868, 1888, 753, 1752, 22, 10, 18),
    (12.01, 578, 1434, 844, 1820, 705, 1633, 24, 12, 17), (14.01, 580, 1374, 842, 1772, 708, 1565, 24, 12, 14), (16.02, 592, 1352, 844, 1748, 719, 1542, 24, 12, 14),
    (18.02, 552, 1320, 854, 1762, 699, 1542, 27, 14, 15), (19.02, 498, 1310, 842, 1764, 656, 1545, 28, 15, 16), (20.02, 496, 1220, 860, 1698, 656, 1448, 28, 15, 16),
    (21.62, 590, 1232, 918, 1680, 734, 1463, 28, 14, 20), (23.02, 566, 1328, 894, 1728, 701, 1571, 25, 13, 17), (24.36, 588, 1314, 920, 1716, 724, 1561, 25, 13, 17),
    (25.69, 624, 1306, 948, 1704, 758, 1554, 25, 13, 16), (27.03, 608, 1390, 930, 1752, 734, 1640, 22, 12, 18), (28.36, 534, 1358, 868, 1698, 655, 1587, 20, 11, 19),
    (30.26, 542, 1450, 862, 1758, 646, 1673, 18, 11, 22), (31.7, 594, 1510, 850, 1794, 682, 1716, 16, 9, 19), (32.87, 614, 1518, 836, 1780, 691, 1709, 14, 8, 17), (34.03, 610, 1546, 816, 1792, 677, 1728, 13, 7, 14)], float)
def expect(t, box=None):                                 # expected eel box and near eye at time t. Give the measured box: handheld shake moves the eel up to 30 px between two rows
    T = TABLE.T; f = lambda v: np.interp(t, T[0], v); b = np.array([f(v) for v in T[1:5]]) if box is None else np.asarray(box, float); w, h = b[2] - b[0], b[3] - b[1]
    return b, np.array([b[0] + w * f((T[5] - T[1]) / (T[3] - T[1])), b[1] + h * f((T[6] - T[2]) / (T[4] - T[2])), f(T[7]), f(T[8]), f(T[9])])

# ---------- 1. SPEED RAMP: source seconds from, to, speed. Between two sections the speed eases. None = the one free boundary
SECT = [(0, .6, 1), (1.4, 7.8, 5), (8.8, 15.9, 3), (17.2, 17.9, 1), (18.6, None, .5), (22.8, 26.3, 3), (27.2, 29.9, 1), (30.6, 33.1, 3), (33.7, 34.1, 1)]
def curve(E, n=34101):                                   # E = end of the slow section
    S = [(a, E if b is None else b, s) for a, b, s in SECT]; t = np.linspace(0, S[-1][1], n); v = np.empty(n)
    for k, (a, b, s) in enumerate(S):
        v[(t >= a) & (t <= b)] = s
        if k + 1 < len(S): a2, _, s2 = S[k + 1]; m = (t > b) & (t < a2); u = (t[m] - b) / (a2 - b); v[m] = s + (s2 - s) * u * u * (3 - 2 * u)
    return S, t, v, np.concatenate([[0], np.cumsum(.5 * (1 / v[1:] + 1 / v[:-1]) * np.diff(t))])
def build(fps, seconds=20.0, out=30):                    # -> x: source frame (float) of the 600 output frames, fr: ("real", n) or ("rife", n, n + 1, fraction)
    lo, hi = 19.5, 22.5
    for _ in range(50): E = (lo + hi) / 2; lo, hi = (E, hi) if curve(E)[3][-1] < seconds else (lo, E)
    S, t, v, o = curve(E); K = np.arange(int(seconds * out)); ts = np.interp(K * o[-1] / (len(K) - 1), o, t); sp = np.interp(ts, t, v); x = ts * fps; off = np.full(len(K), np.nan); r = round(fps / out)
    for a, b, s in S: i = np.flatnonzero((ts >= a) & (ts <= b)); off[i] = round(x[i[0]]) + (i - i[0]) * s * r - x[i]      # constant-speed sections sit exactly on source frames
    k = np.flatnonzero(~np.isnan(off)); x = np.clip(x + np.interp(K, k, off[k]), 0, S[-1][1] * fps); fr = []
    for u, s in zip(x, sp): n = int(round(u)); fr.append(("real", n) if s >= .97 or abs(u - n) < .1 else ("rife", int(u), int(u) + 1, round(float(u % 1), 2)))
    return x, fr

# ---------- 2. CAMERA: rock motion, then one smooth virtual camera that follows the eel. Positions in 1520 x 2704 source px
def track(gray, boxes, q=4):                             # gray(i): grey frame at 1/q size; boxes: N x 4 eel boxes -> N x 4: motion of the rocks at the eel (dx, dy), roll, ln zoom
    D = np.zeros((len(boxes), 4)); a = gray(0)
    for i in range(1, len(boxes)):
        b = gray(i); m = np.full(a.shape, 255, np.uint8); x0, y0, x1, y1 = (boxes[i - 1] / q).astype(int); m[max(y0 - 8, 0):y1 + 8, max(x0 - 8, 0):x1 + 8] = 0
        p = cv2.goodFeaturesToTrack(a, 500, .01, 8, mask=m); r, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3); ok = ok.ravel() == 1
        M, _ = cv2.estimateAffinePartial2D(p[ok], r[ok], method=cv2.RANSAC, ransacReprojThreshold=1.); c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        D[i] = [*((M[:, :2] @ c + M[:, 2] - c) * q), np.arctan2(M[1, 0], M[0, 0]), np.log(np.hypot(M[0, 0], M[1, 0]))]; a = b
    return D
def camera(D, boxes, x, sig=11, width=1104., W=1520, H=2704, OW=1080, OH=1920):      # x from build() -> {source frame: 2x3 matrix, output px -> source px}
    n, J = np.arange(len(D)), np.arange(len(x)); S = np.cumsum(D, 0); at = lambda A: np.stack([np.interp(x, n, a) for a in A.T], 1); s = lambda A: gf(A, sig, axis=0, mode="nearest"); r = 30.
    c = np.stack([gf((boxes[:, 0] + boxes[:, 2]) / 2, 3), gf((boxes[:, 1] + boxes[:, 3]) / 2, 3)], 1); hw, hh = width / 2, width * OH / OW / 2; T = s(at(c)); lo, hi = np.array([hw + 60, hh + 60]), np.array([W - hw - 60, H - hh - 60])
    T = np.where(T > hi - r, hi - r * np.exp(-np.maximum(T - hi + r, 0) / r), np.where(T < lo + r, lo + r * np.exp(-np.maximum(lo + r - T, 0) / r), T)); T = s(T); P = s(at(S)); out = {}
    for i in range(len(D)):                              # shake, roll and zoom breathing are smoothed in OUTPUT time
        j = np.interp(i, x, J); g = lambda A: np.array([np.interp(j, J, a) for a in A.T]); e = S[i] - g(P); k = width / OW * np.exp(np.clip(e[3], -.021, .021)); R = k * np.array([[np.cos(e[2]), -np.sin(e[2])], [np.sin(e[2]), np.cos(e[2])]])
        q = np.clip(g(T) + e[:2], [k * OW / 2 + 8, k * OH / 2 + 8], [W - k * OW / 2 - 8, H - k * OH / 2 - 8]); out[i] = np.concatenate([R, (q - R @ [(OW - 1) / 2, (OH - 1) / 2])[:, None]], 1)
    return out

# ---------- 3. EYES: ellipse = (cx, cy, half length, half width, lean of the long axis to the right in degrees)
def rho(e, X, Y): t = np.radians(e[4]); p, q = X - e[0], Y - e[1]; return np.sqrt(((p * np.sin(t) - q * np.cos(t)) / e[2]) ** 2 + ((p * np.cos(t) + q * np.sin(t)) / e[3]) ** 2)
def ellipse(e, X, Y, soft): return np.clip(.5 + (1 - rho(e, X, Y)) * e[3] / soft, 0, 1).astype(np.float32)      # anti-aliased mask, soft = feather in px
def eye_fit(x, e0):                                      # x: raw Lab picture; e0: expected ellipse in its px -> fitted ellipse, score (pale ring against skin outside and pupil inside; below 12 = not found)
    r = int(2.6 * e0[2]) + 8; X0, Y0 = int(e0[0]) - r, int(e0[1]) - r; p = x[Y0:Y0 + 2 * r, X0:X0 + 2 * r]; p = p[..., 0] - 1.2 * p[..., 2]; Y, X = np.mgrid[Y0:Y0 + 2 * r, X0:X0 + 2 * r].astype(np.float32)
    def score(e): q = rho(e, X, Y); g = lambda a, b: np.clip((q - a) / .08 + .5, 0, 1) * np.clip((b - q) / .08 + .5, 0, 1); m = lambda w: (p * w).sum() / max(w.sum(), 1); return 1.35 * m(g(.45, .95)) - m(g(1.12, 1.45)) - .35 * m(np.clip((.28 - q) / .08 + .5, 0, 1))
    e0 = np.array(e0, float); best = None
    for d in ((0, 0), (0, -.5), (0, .5), (-.5, 0), (.5, 0)):
        s = e0 + [d[0] * e0[2], d[1] * e0[2], 0, 0, 0]; o = minimize(lambda e: -score(e) + .5 * (((e - e0) / [10, 10, 3, 2, 6]) ** 2).sum(), s, method="Nelder-Mead", options=dict(maxiter=300, xatol=.05, fatol=.01, initial_simplex=np.vstack([s] + [s + np.eye(5)[k] * (3, 3, 2, 1.5, 4)[k] for k in range(5)])))
        if best is None or o.fun < best.fun: best = o
    return best.x, score(best.x)
def far_eye(x, near):                                    # the far eye is a slanted sliver with a pale highlight on top; found next to the near eye
    a = near[2]; g = np.array([near[0] - 3.3 * a, near[1] - 1.9 * a]); r = int(.9 * a) + 2; X0, Y0 = int(g[0]) - r, int(g[1]) - r; p = x[Y0:Y0 + 2 * r, X0:X0 + 2 * r]; q = blur(p[..., 0] - 1.2 * p[..., 2], .08 * a + 1); Y, X = np.mgrid[Y0:Y0 + 2 * r, X0:X0 + 2 * r]
    j = np.unravel_index((q - 12 * ((X - g[0]) ** 2 + (Y - g[1]) ** 2) / a ** 2).argmax(), q.shape); return np.array([X[j] - .1 * a, Y[j] + .2 * a, .48 * a, .19 * a, 28.])

# ---------- 4. LOOKS. Images are RGB float 0-1, colours OpenCV float Lab (L 0-100). k = output px per photo px: 1 on the 736 px photos, (source width / 736) / (crop width / 1080) on finished frames
lab = lambda c: cv2.cvtColor(np.clip(c, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
blur = lambda z, s: cv2.GaussianBlur(z.astype(np.float32), (0, 0), s)
pos = lambda z: np.maximum(z, 0)
ELL = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2)
ss = lambda a, b, z: (lambda t: t * t * (3 - 2 * t))(np.clip((z - a) / (b - a), 0, 1)).astype(np.float32)
def mb(z, w, s): n = np.maximum(blur(w, s), 1e-3); return blur(z * (w if z.ndim == 2 else w[..., None]), s) / (n if z.ndim == 2 else n[..., None])      # blur that ignores everything where w = 0
def ridge(A, T, w, lam):                                 # weighted ridge regression, column 0 is the constant
    w = w / w.mean(); s = np.sqrt((A * A * w[:, None]).mean(0)) + 1e-6; A = A / s; R = np.eye(A.shape[1]); R[0, 0] = 0; Aw = A * w[:, None]; return np.linalg.solve(Aw.T @ A / len(A) + lam * R, Aw.T @ T / len(A)) / (s if T.ndim == 1 else s[:, None])

# ROCKS, in log brightness: tone curve + local contrast in four sizes + vignette. This IS the dehaze, clarity and contrast
# x: raw Lab, w: 1 on rock, 0 on the eel, u, v: position in the finished frame -1..1
def bg_feats(x, w, u, v, k):
    L = pos(x[..., 0]); b = [np.log(q + 3) for q in [blur(L, .5 * k)] + [mb(L, w, s * k) for s in (2, 6, 18, 50)]]; z = b[4]; d = [b[i] - b[i + 1] for i in range(4)]
    return np.stack([np.ones_like(L), z, z * z, *d, *[pos(q) for q in d[:3]], d[3] * z, (d[2] + d[3]) ** 2, u * u, v * v, u ** 4, v ** 4, u * u * v * v], -1), mb(x[..., 1:], w, 3 * k)
def bg_col(Lo, c): s = np.sqrt(pos(Lo)); return np.stack([np.ones_like(s), s, Lo / 10, Lo * (c[..., 0] + 18) / 50, Lo * (c[..., 1] - 2.5) / 50], -1)
def bg_L(M, F, L): q, c = pos(np.exp(np.minimum(F @ M["L"], 5)) - 1), .9 * pos(L) + 1e-3; return q / (1 + (q / c) ** 6) ** (1 / 6)      # ceiling 0.9 x raw: pale shells must not become white dots
def bg_look(M, x, w, u, v, k=1.):
    F, c = bg_feats(x, w, u, v, k); Lo = bg_L(M, F, blur(x[..., 0], .5 * k)); C = bg_col(Lo, c) @ M["C"]; f = np.clip((Lo - 4) / 6, 0, 1)
    return np.stack([Lo, np.where(Lo < 10, np.minimum(C[..., 0], -.15 * Lo * (1 - f) + 4 * f), C[..., 0]), C[..., 1]], -1).astype(np.float32)      # deep shadows never turn red
def bg_fit(x, y, w, u, v):                               # y: graded photo
    m = w > .99; F, c = bg_feats(x, w, u, v, 1.); L = blur(x[..., 0], .5); M = dict(L=ridge(F[m], np.log(y[m][:, 0] + 1), (y[m][:, 0] + 1.) ** 1.5, 1e-5)); hp = lambda z: (z - mb(z, w, 5))[m].std()
    M["L"][3:6] *= np.clip(hp(y[..., 0]) / hp(bg_L(M, F, L)), 1, 1.35); M["L"][0] += np.log((y[m][:, 0].mean() + 1) / (bg_L(M, F, L)[m].mean() + 1)); M["C"] = ridge(bg_col(bg_L(M, F, L), c)[m], y[m][:, 1:], np.ones(m.sum()), 1e-4); return M

# EEL: one continuous transform, no sub-masks. Bluish raw skin -> blue; greenish raw skin (throat, fin) -> near black; speckles -> pale
def eel_feats(x, w, k):                                  # w: 1 inside the eel, 0 outside and on the eyes
    L0 = x[..., 0]; L = blur(L0, .5 * k); a, b, c = (mb(L0, w, s * k) for s in (1.2, 4, 12)); q = mb(x[..., 1:], w, 5 * k); h = np.clip(q[..., 1], -10, 4); d1, d2, d3 = L - a, a - b, b - c
    return np.stack([np.ones_like(L), c / 30, (c / 30) ** 2, h / 5, (h / 5) ** 2, h * c / 150, d3, pos(d3), d1, pos(d1), d2, pos(d2), d2 * h / 5, pos(d2) * h / 5], -1), h, q[..., 0], pos(d2)
def eel_col(Lo, h, a, d): s = np.sqrt(pos(Lo)); return np.stack([np.ones_like(s), s, Lo / 10, s * h / 5, Lo * h / 50, s * (a + 14) / 3, s * d / 5, s * d * h / 25], -1)
def eel_look(M, x, w, k=1.): F, h, a, d = eel_feats(x, w, k); Lo = F @ M["L"]; Lo = pos(np.where(Lo > 60, 60 + 25 * (1 - np.exp(-pos(Lo - 60) / 25)), Lo)); return np.concatenate([Lo[..., None], eel_col(Lo, h, a, d) @ M["C"]], -1).astype(np.float32)
def eel_fit(x, y, w):
    m = w > .99; F, h, a, d = eel_feats(x, w, 1.); one = np.ones(m.sum()); T = y[..., 0]; c = ridge(F[m], T[m], one, 3e-4); hp = lambda z: (z - mb(z, w, 5))[m].std(); c[8:] *= np.clip(hp(T) / hp(F @ c), 1, 1.6)      # speckles as crisp as in the photo
    Lo = pos(F @ c); return dict(L=c, C=ridge(eel_col(Lo, h, a, d)[m], y[m][:, 1:], one, 1e-3))

# EYES: colour from brightness. Three tables each: photo A, B, C
EYE_IN, EYE_L, EYE_N = [0, 20, 27, 31, 34, 37, 43.5, 50.5, 59, 72], [0, 1, 2, 4, 11, 20, 30, 42, 56, 74], [0, 5, 10, 20, 30, 42, 60]
EYE_A = [2, 8, 10, 12, 13, 14, 14], [2, 9, 19, 36, 47, 52, 53], [3, 11, 16, 22, 27, 25, 22]
EYE_B = [-2, -4, -8, -9, -9, -9, -13], [0, 2, 4, 16, 21, 15, 14], [0, 1, -3, -3, 0, -4, -9]
def eye_look(x, wt, k=1.): L = np.interp(blur(x[..., 0], .4 * k), EYE_IN, EYE_L); return np.stack([L] + [sum(w * np.interp(L, EYE_N, T) for w, T in zip(wt, t)) for t in (EYE_A, EYE_B)], -1).astype(np.float32)
def eye_mask(near, far, X, Y, t, soft): return np.maximum(ellipse(near, X, Y, soft), .5 * np.clip((29.4 - t) / 6.4, 0, 1) * ellipse(far, X, Y, soft))      # far eye at half strength, gone by t 29.4 as in photo C

# FIT on the three photo pairs. raw, ref: dicts A, B, C of 736 x 1308 RGB. OUTLINE: the eel in the three photos (x, y, x, y, ...), also the check for the SAM masks of these pictures
OUTLINE = dict(A=[347, 736, 341, 737, 326, 754, 321, 754, 317, 757, 302, 760, 290, 766, 281, 779, 276, 795, 260, 810, 259, 814, 255, 820, 256, 849, 257, 852, 262, 856, 262, 859, 271, 866, 285, 869, 297, 866, 322, 849, 327, 848, 339, 834, 340, 829, 344, 823, 344, 813, 346, 799, 345, 793, 346, 780, 343, 763, 345, 757, 351, 746, 350, 740],
    B=[422, 598, 414, 596, 405, 597, 395, 607, 388, 621, 385, 623, 363, 626, 348, 631, 336, 636, 321, 649, 308, 672, 298, 692, 295, 717, 287, 727, 289, 735, 286, 744, 286, 758, 291, 764, 300, 768, 325, 768, 326, 770, 325, 781, 326, 789, 330, 796, 331, 800, 346, 813, 368, 813, 384, 803, 411, 776, 414, 772, 416, 765, 421, 760, 425, 748, 433, 721, 433, 680, 436, 670, 443, 654, 444, 636, 439, 615, 428, 602],
    C=[396, 709, 388, 705, 382, 703, 376, 702, 367, 704, 358, 710, 350, 720, 345, 729, 342, 733, 324, 737, 306, 746, 297, 753, 290, 762, 279, 786, 276, 794, 276, 802, 274, 809, 268, 824, 262, 832, 265, 842, 268, 848, 273, 850, 285, 850, 300, 845, 310, 839, 320, 837, 328, 837, 340, 842, 350, 842, 368, 834, 374, 827, 377, 825, 381, 812, 384, 806, 388, 792, 388, 775, 384, 760, 388, 756, 402, 750, 414, 748, 417, 747, 414, 736, 402, 717])
def outline(n, w=736, h=1308):                           # soft matte of photo n on a w x h picture
    m = np.zeros((h * 4, w * 4), np.uint8); p = (np.array(OUTLINE[n]).reshape(-1, 2) + .5) * [w / 736 * 4, h / 1308 * 4] - .5; cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255); return cv2.resize(blur(m, 5), (w, h), interpolation=cv2.INTER_AREA) / 255
PHOTO_EYES = dict(A=[(312.3, 799.2, 8, 4.2, 23), (287.2, 786.2, 5, 2.5, 25)], B=[(354.5, 707.2, 13.6, 6.7, 21), (311, 686.2, 7.5, 2.2, 35)], C=[(312.7, 809, 8.7, 5.3, 22)])
TEETH = np.array([[260, 824], [290, 828], [345, 818], [347, 830], [300, 842], [262, 846]], np.int32)      # painted into photo C, not in the footage
def fit_looks(raw, ref):
    H, W = 1308, 736; Y, X = np.mgrid[0:H, 0:W].astype(np.float32); u, v = (X + .5) / W * 2 - 1, (Y + .5) / H * 2 - 1; B, G = [], []
    for n in "ABC":
        x, y, a = lab(raw[n]), lab(ref[n]), outline(n); wb = (cv2.dilate((a > .02).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.float32); wb[:3] = wb[-3:] = 0; wb[:, :3] = wb[:, -3:] = 0; we = (cv2.erode((a > .97).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.float32)
        if n == "A": z = cv2.morphologyEx((blur(x[..., 2], 2) < -5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)); z[600:] = 0; wb *= cv2.dilate(z, np.ones((31, 31), np.uint8)) == 0      # blue open water, outside the crop
        for e in PHOTO_EYES[n]: we *= rho(e, X, Y) > 1.35
        if n == "C": z = np.zeros((H, W), np.uint8); cv2.fillPoly(z, [TEETH], 1); we *= z == 0
        B.append(bg_fit(x, y, wb, u, v)); G.append(eel_fit(x, y, we)); o = grade(B, G, x, a, sum(ellipse(e, X, Y, 1.) * (1 - .5 * i) for i, e in enumerate(PHOTO_EYES[n])), np.eye(3)["ABC".index(n)], u, v)
        from skimage.color import deltaE_ciede2000 as dE
        print(n, " ".join("%s dE00 %.2f" % (q, dE(mb(o, w, s)[w > .99].astype(float), mb(y, w, s)[w > .99].astype(float)).mean()) for q, w, s in (("rocks", wb, 4), ("eel", we, 3))))
    return B, G

# ---------- 5. EDGE AND COMPOSITE: each side is graded from its own clean colours, so no fringe can form
def fill(x, known, s): i = edt(~known, return_distances=False, return_indices=True); return np.where(known[..., None], x, blur(x[i[0], i[1]], s)).astype(np.float32)
def edge(x, matte, r=6):                                 # exact alpha: an edge pixel is a mix of the clean eel colour inside and the clean rock colour outside. Trusted only against the calm dark hole, elsewhere the matte stays
    m = (matte > .5).astype(np.uint8); inn, out = cv2.erode(m, ELL(r)) > 0, cv2.dilate(m, ELL(r)) > 0; F, P = fill(x, inn, 2), fill(x, ~out, 2); d = P - F; n = np.sqrt((d * d).sum(-1)); a = ss(.08, .92, ((P - x) * d).sum(-1) / np.maximum(n * n, 9))
    L, w = x[..., 0], (~out).astype(np.float32); g = np.maximum(blur(w, 10), 1e-3); mu = blur(L * w, 10) / g; sd = np.sqrt(pos(blur(L * L * w, 10) / g - mu * mu)); t = ss(8., 15., blur(n, 3)) * (1 - ss(3., 6., sd)); return np.where(out & ~inn, blur(t * a + (1 - t) * matte, .6), matte).astype(np.float32)
def weights(t): q = lambda a, b: (lambda z: z * z * (3 - 2 * z))(np.clip((t - a) / (b - a), 0, 1)); p, r = q(3., 17.5), q(22.5, 29.5); return np.array([1 - p, p * (1 - r), r])      # look over source time: A at the start, B while the mouth is open, C at the end
def grade(B, G, x, alpha, eyes, wt, u, v, k=1.):         # B, G: fit_looks(); x: raw Lab; alpha: edge(); eyes: eye_mask(); wt: weights(t) -> graded Lab
    q = np.ones((5, 5), np.uint8); F, P = fill(x, cv2.erode((alpha > .97).astype(np.uint8), q) > 0, 1.5), fill(x, cv2.dilate((alpha > .03).astype(np.uint8), q) == 0, 1.5); wb = (alpha < .03).astype(np.float32); we = ((alpha > .97) & (eyes < .02)).astype(np.float32); use = [i for i in range(3) if wt[i] > .003]
    bg = sum(wt[i] * bg_look(B[i], P, wb, u, v, k) for i in use); eel = sum(wt[i] * eel_look(G[i], F, we, k) for i in use); e = (eyes * alpha)[..., None]; eel = eel * (1 - e) + eye_look(F, wt, k) * e; a = alpha[..., None]; return bg * (1 - a) + eel * a

# ---------- 6. MASK CONTROL: the previous mask carried over by optical flow. For checking SAM and for its click points; the refined version is the last resort for a picture SAM cannot solve
def flow_mask(m0, c0, c1):                               # m0: 0/1 mask on c0; c0, c1: uint8 RGB crops of the SAME source window at half size (about 380 x 450) -> carried mask, refined mask
    g = lambda c: cv2.cvtColor(c, cv2.COLOR_RGB2GRAY); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(c1), g(c0), None); h, w = m0.shape; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    b = (blur(cv2.remap(m0.astype(np.float32), X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR), 1.) > .5).astype(np.uint8); s = np.where(cv2.erode(b, ELL(4)) > 0, 1, np.where(b > 0, 3, np.where(cv2.dilate(b, ELL(3)) > 0, 2, 0))).astype(np.uint8); z = lab(blur(c1, .8) / 255.)
    cv2.grabCut(np.clip(np.stack([z[..., 0] * 3, (z[..., 1] + 30) * 7, (z[..., 2] + 20) * 7], -1), 0, 255).astype(np.uint8), s, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK); o = cv2.morphologyEx(cv2.morphologyEx(((s == 1) | (s == 3)).astype(np.uint8), cv2.MORPH_OPEN, ELL(2)), cv2.MORPH_CLOSE, ELL(3))
    n, l, st, _ = cv2.connectedComponentsWithStats(o); return b, (l == 1 + st[1:, 4].argmax()).astype(np.uint8) if n > 1 else b

# ---------- 7. ONE FINISHED PICTURE. src: denoised source picture (RGB float), matte: soft eel mask in output px, near, far: eye ellipses in source px, M: matrix of camera(), t: source seconds
def render(src, matte, near, far, M, t, B, G, W=1520, OW=1080, OH=1920):
    x = lab(cv2.warpAffine(src.astype(np.float32), M, (OW, OH), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)); s = np.hypot(M[0, 0], M[1, 0]); I = np.linalg.inv(np.vstack([M, [0, 0, 1]])); Y, X = np.mgrid[0:OH, 0:OW].astype(np.float32)
    to = lambda e: [*(I @ [e[0], e[1], 1])[:2], e[2] / s, e[3] / s, e[4] - np.degrees(np.arctan2(M[1, 0], M[0, 0]))]; a = edge(x, matte, max(round(6 * OW / 1080), 2)); e = eye_mask(to(near), to(far), X, Y, t, 2.)
    return rgb(grade(B, G, x, a, e, weights(t), (X + .5) / OW * 2 - 1, (Y + .5) / OH * 2 - 1, W / 736 / s)), a, e      # graded RGB, alpha, eyes

"""Tested plan of the 25 s vertical cut: speed map, look weights, virtual 9:16 camera.
Source = the 59.94 fps original, 2267 frames; all positions in source px of a 3840x3360 picture. Run it to print the plan."""
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cholesky_banded, cho_solve_banded
FPS, OUT_FPS, W, H, OW, OH = 60000/1001, 30, 3840, 3360, 1080, 1920
REF = {5: 0, 4: 714, 3: 1038, 2: 1612, 1: 2148}                                 # photo -> source frame (output frames 0, 270, 345, 503, 697)
ss = lambda a, b, x: (lambda u: u*u*(3-2*u))(np.clip((np.asarray(x, float)-a)/(b-a), 0, 1))

# ---- speed: (source frames per output frame, number of output frames); step 2 = real time ------------------------------------------------
RUNS = [(3, 24), (4, 4), (5, 32), (4, 7), (3, 5), (2, 8),                                                       # surface, tip-over
        (1, 20), (.75, 4), (.5, 44), (.75, 4), (1, 10), (2, 18), (1, 24), (2, 5),                               # duck dive 0.5x > 0.25x > 0.5x, glide 0.5x
        (3, 4), (4, 3), (5, 3), (6, 30), (5, 3), (4, 3), (3, 3), (2, 24),                                       # swim 3x, real time around photo 4
        (3, 3), (4, 3), (5, 3), (6, 35), (5, 3), (4, 2), (3, 3), (2, 23),                                       # swim 3x, real time around photo 3
        (3, 3), (4, 3), (5, 3), (6, 3), (7, 3), (8, 28), (7, 2), (6, 2), (5, 2), (4, 3),                        # 4x while the lower picture edge cuts the diver off
        (3, 56), (2, 6), (1, 12), (.75, 4), (.5, 44), (.75, 4), (1, 16), (2, 6), (3, 60),                       # top-down strokes, 0.25x around photo 2
        (4, 3), (5, 4), (6, 35), (5, 3), (4, 3), (3, 3), (2, 4), (1, 53), (2, 24)]                              # follow 3x, 0.5x around photo 1, real time until the head breaks the surface
U = np.concatenate([[0.], np.cumsum(np.repeat([s for s, _ in RUNS], [n for _, n in RUNS]))])                    # 750 source positions, last = frame 2224
STEP = np.concatenate([[3.], np.repeat([s for s, _ in RUNS], [n for _, n in RUNS])])

def timeline():
    """per output frame: ('real', i) | ('rife', i, i+1, fraction) | ('mean', i-1, i, i+1) = motion blur for steps of 5 and more"""
    return [('rife', int(u), int(u)+1, float(u % 1)) if u % 1 else ('mean', int(u)-1, int(u), int(u)+1) if s >= 5 else ('real', int(u)) for u, s in zip(U, STEP)]

def pictures():
    """source frames that get their own masks and grade, and the neighbours that only feed the motion-blur means"""
    T = timeline(); main = {t[1] for t in T if t[0] == 'real'} | {i for t in T if t[0] == 'rife' for i in t[1:3]} | {t[2] for t in T if t[0] == 'mean'}
    return sorted(main), sorted({i for t in T if t[0] == 'mean' for i in t[1:]} - main)

# ---- look: which photo rules when --------------------------------------------------------------------------------------------------------
def weights(t, part='water'):
    """t = source seconds -> {photo: weight}; part 'bed' for the seabed, 'diver' for the diver, 'water' for the open water. The seabed goes from photo 3 to photo 2 earlier, inside
    the 4x stretch: from 20 s on its raw colour is that of photo 2. Photo 2 shows next to no open water, so its look turns deep water violet and bright haze grey: the water keeps photo 3
    until photo 2 is near and goes on to photo 1 while the seabed fills the picture (28.3-29.3 s). Photo 5 rules only while the camera opens its exposure"""
    bed = part == 'bed'; a, b, c = ss(13., 16.5, t), ss(19., 22.7, t) if bed else ss(25.2, 26.75, t) if part == 'water' else ss(23.6, 26.4, t), ss(28.3, 29.3, t) if part == 'water' else ss(30., 33.5, t); d = 1-(ss(0., .35, t) if bed else ss(.15, 1.3, t))
    return {k: float(v) for k, v in {5: d, 4: (1-a)*(1-d), 3: a*(1-b)*(1-d), 2: b*(1-c)*(1-d), 1: c*(1-d)}.items() if v > 1e-3}

# ---- the diver: SAM boxes (x0, y0, x1, y1) in source px every half second of the clip -----------------------------------------------------
BOX = {0: (2233, 1349, 3024, 3360), 30: (1973, 1146, 3046, 3272), 60: (1834, 1193, 3069, 3308), 90: (1822, 1180, 3096, 3360), 120: (1470, 1304, 2810, 3309), 150: (977, 1350, 2741, 2646),
       180: (593, 1493, 2159, 2289), 210: (625, 1013, 2096, 2052), 240: (238, 1226, 2054, 1751), 270: (417, 1168, 1904, 2015), 300: (1097, 975, 2009, 2321), 330: (1218, 630, 2205, 2279),
       360: (1080, 658, 2184, 1919), 390: (830, 762, 1986, 2146), 420: (155, 1063, 1935, 2349), 450: (294, 1568, 1442, 2494), 480: (0, 1694, 1781, 2517), 510: (314, 1817, 1597, 2680),
       540: (168, 1830, 1665, 2652), 570: (159, 1860, 1731, 2461), 600: (657, 1708, 1760, 2482), 630: (0, 1781, 1997, 2341), 660: (594, 1541, 1730, 2319), 690: (614, 1532, 1828, 2252),
       720: (692, 1607, 2094, 2567), 750: (931, 1684, 1939, 2352), 780: (458, 1747, 2192, 2249), 810: (1182, 1634, 2040, 2329), 840: (1171, 1633, 2059, 2214), 870: (1022, 1479, 2227, 2125),
       900: (1110, 1729, 1852, 2304), 930: (403, 2053, 1757, 2503), 960: (375, 2008, 1703, 2777), 990: (531, 2230, 1451, 2871), 1020: (220, 2186, 1549, 2797), 1050: (339, 2428, 1704, 3177),
       1080: (624, 2498, 1519, 3221), 1110: (296, 2317, 1698, 3064), 1140: (364, 2285, 1939, 2977), 1170: (518, 2417, 1602, 3246), 1200: (315, 2506, 1734, 3360), 1230: (7, 2537, 1627, 3296),
       1260: (113, 2736, 1378, 3360), 1290: (378, 2805, 1652, 3360), 1320: (1198, 3017, 1750, 3360), 1350: (511, 2798, 1869, 3360), 1380: (755, 2369, 1982, 3293), 1410: (1200, 2457, 2255, 2994),
       1440: (1032, 2059, 2425, 2774), 1470: (1107, 1942, 2551, 3027), 1500: (1346, 1787, 2286, 2674), 1530: (930, 1404, 2693, 2763), 1560: (976, 1468, 2291, 2673), 1590: (842, 1430, 2418, 2326),
       1620: (507, 1397, 2859, 2252), 1650: (478, 1375, 2487, 2624), 1680: (678, 1546, 2464, 2264), 1710: (34, 1404, 2844, 2697), 1740: (458, 1308, 2587, 2500), 1770: (1229, 1341, 2672, 2563),
       1800: (728, 1461, 2716, 3213), 1830: (1105, 1542, 2961, 3075), 1860: (1620, 1554, 2470, 2602), 1890: (1333, 1660, 2596, 2727), 1920: (1673, 1696, 2583, 2903), 1950: (1684, 1677, 2288, 2447),
       1980: (1475, 2131, 2410, 2854), 2010: (1612, 2169, 2203, 2798), 2040: (1492, 2195, 2593, 2789), 2070: (1731, 2173, 2308, 2777), 2100: (1788, 2154, 2562, 2901), 2130: (1867, 2051, 2461, 2793),
       2160: (1777, 1958, 2580, 2756), 2190: (1976, 1874, 2435, 2775), 2220: (2061, 1899, 2521, 2844), 2250: (2094, 2205, 2585, 2879)}

def box_at(i):
    """expected box of source frame i: where to crop for SAM, and what its answer has to fit"""
    f = np.array(sorted(BOX)); return np.array([np.interp(i, f, [BOX[a][k] for a in f]) for k in range(4)])

# ---- camera: stabilisation and reframing are ONE warp, smoothed in output time -----------------------------------------------------------
WIDTH = [(0, 1620), (1.8, 1660), (2.6, 1760), (4.6, 1760), (5.3, 1480), (6.2, 1480), (7.0, 1740), (11.6, 1740), (13.2, 1580), (16.3, 1580), (17.8, 1660), (19.2, 1740), (24.8, 1740),
         (26.4, 1820), (29.2, 1820), (30.8, 1740), (32.2, 1560), (33.5, 1500), (37.7, 1500)]                    # source second -> crop width in source px, height = 16/9 of it

def smooth(a, s):
    """Gaussian over output frames, odd reflection: pans keep their speed at both ends"""
    p = int(4*s); a = np.asarray(a, float); return gaussian_filter1d(np.concatenate([2*a[0]-a[p:0:-1], a, 2*a[-1]-a[-2:-p-2:-1]]), s, axis=0)[p:-p]

def steady(P, target, lo, hi, eps, rho=.02, n=3000):
    """camera path y inside lo..hi that makes |second difference of (y-P)|^2 + eps |y-target|^2 as small as possible: as steady as the picture edges allow (ADMM on a banded system)"""
    N = len(P); d = np.zeros((N-2, N)); i = np.arange(N-2); d[i, i], d[i, i+1], d[i, i+2] = 1, -2, 1; Q = d.T@d; b = Q@P+eps*target; A = Q+(eps+rho)*np.eye(N)
    ab = np.zeros((3, N)); ab[2] = np.diag(A); ab[1, 1:] = np.diag(A, 1); ab[0, 2:] = np.diag(A, 2); c = (cholesky_banded(ab), False); z = np.clip(target, lo, hi); u = np.zeros(N)
    for _ in range(n): y = cho_solve_banded(c, b+rho*(z-u)); z = np.clip(y+u, lo, hi); u += y-z
    return z

def motion(a, b, box, top=0.):
    """background motion between two consecutive gray uint8 pictures (any size) -> dx, dy at the picture centre in source px, roll in rad, share of inliers. The diver's box and the
    upper part `top` of the picture are left out"""
    s = W/a.shape[1]; m = np.full(a.shape, 255, np.uint8); m[:int(top*a.shape[0])] = 0; x0, y0, x1, y1 = (np.asarray(box)/s+np.array([-12, -12, 12, 12])).astype(int); m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 0; M = None
    p = cv2.goodFeaturesToTrack(a, 600, .004, 9, mask=m)
    if p is not None and len(p) > 12: q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(25, 25), maxLevel=4); k = st.ravel() > 0; M, inl = cv2.estimateAffinePartial2D(p[k], q[k], ransacReprojThreshold=1.) if k.sum() > 12 else (None, None)
    if M is None: return 0., 0., 0., 0.
    c = np.array([a.shape[1]/2, a.shape[0]/2]); d = M[:, :2]@c+M[:, 2]-c; return d[0]*s, d[1]*s, float(np.arctan2(M[1, 0], M[0, 0])), float(inl.mean())

TOPS = (0., .4, .5, .6)                                                        # motion is measured on the whole picture and on its lower part: under the surface the reflections move, the rocks do not
def settle(C):
    """C: n x len(TOPS) x 4 (dx, dy, roll, share of inliers), the same step measured several times. The answers that follow each other smoothly and have many supporters win (dynamic
    programming); what still jumps for one moment without a second witness is filled in from its neighbours -> n x 4, bool filled. A real jolt has witnesses and stays"""
    n, m, _ = C.shape; u = 12*(1-C[..., 3]); K = np.zeros((n, m), int); c = u[0].copy()
    for i in range(1, n): t = c[:, None]+np.minimum(np.abs(C[i][None, :, :2]-C[i-1][:, None, :2]).sum(-1), 40); K[i] = t.argmin(0); c = t.min(0)+u[i]
    p = np.zeros(n, int); p[-1] = c.argmin()
    for i in range(n-1, 0, -1): p[i-1] = K[i][p[i]]
    V = C[np.arange(n), p].copy(); near = np.array([np.median(np.delete(V[max(0, i-4):i+5, :2], min(i, 4), 0), 0) for i in range(n)]); d = np.abs(V[:, :2]-near).max(1); second = np.sort(np.abs(C[..., :2]-V[:, None, :2]).max(-1), 1)[:, 1]
    bad = (V[:, 3] < .12) | ((d > 8) & (V[:, 3] < .4) & (second > 3)); f = np.arange(n)
    for k in range(3): V[bad, k] = np.interp(f[bad], f[~bad], V[~bad, k])
    return V, bad

def drift(a, b, box, top=0.):
    """median flow a -> b of the background corners that are found again on the way back, in px of these pictures, or nan: an independent measure for the finished film"""
    m = np.full(a.shape, 255, np.uint8); x0, y0, x1, y1 = np.asarray(box).astype(int); m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 0; m[:int(top*a.shape[0])] = 0; p = cv2.goodFeaturesToTrack(a, 500, .003, 7, mask=m)
    if p is None or len(p) < 15: return np.nan, np.nan
    f = dict(winSize=(31, 31), maxLevel=5); q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **f); r, t, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **f); k = (s.ravel() > 0) & (t.ravel() > 0) & (np.linalg.norm((r-p).reshape(-1, 2), axis=1) < .5)
    return tuple(np.median((q-p).reshape(-1, 2)[k], 0)) if k.sum() >= 15 else (np.nan, np.nan)

def camera(P, boxes=BOX, roll=None, ex=1e-3, ey=2e-5, most=.025, cut=.1, side=6, free=.05, feet=.05):
    """P: cumulative background motion of the picture centre at the 750 source positions U (n x 2, source px), roll: the same for the rotation (rad); boxes: {source frame: (x0, y0, x1, y1)} of the diver
    -> crop width (n), crop centre (n x 2) in source px, crop angle (n), scene position under the crop centre (n x 2). x follows the diver and keeps the head side `free` of the width inside, y holds the scene still and may cut off up to
    `cut` of the diver's height when the camera jolts; where the diver is wider than the crop, hands and head stay in and only the feet leave"""
    t = U/FPS; w = smooth(PchipInterpolator([a for a, _ in WIDTH], [b for _, b in WIDTH])(t), 6); h = w*OH/OW; f = np.array(sorted(boxes)); B = np.array([boxes[i] for i in f], float); b = np.stack([np.interp(U, f, B[:, k]) for k in range(4)], 1); n = len(U)
    roll = np.zeros(n) if roll is None else np.asarray(roll, float); a = steady(roll, np.zeros(n), np.full(n, -most), np.full(n, most), 1e-4) if roll.any() else roll
    room = .92*w; tx = smooth(np.where(b[:, 2]-b[:, 0] > room, b[:, 2]-room/2, (b[:, 0]+b[:, 2])/2), .5*OUT_FPS); ty = smooth((b[:, 1]+b[:, 3])/2, .8*OUT_FPS); Q = np.asarray(P, float); tall = b[:, 3]-b[:, 1]; r = np.diff(roll, prepend=roll[0])
    wide = b[:, 2]-b[:, 0]; xl, xh = smooth(b[:, 2]-.03*wide-w/2, side), smooth(np.maximum(b[:, 0]+feet*wide+w/2, b[:, 2]+free*w-w/2), side)      # the crop centre stays between: head side inside, not more empty water in front of it than needed
    for again in range(2):
        mx, my = w/2+4+h/2*np.abs(a), h/2+4+w/2*np.abs(a); x1, x2 = np.clip(xl, mx, W-mx), np.clip(xh, mx, W-mx); x1, x2 = np.where(x1 > x2, (x1+x2)/2, x1), np.where(x1 > x2, (x1+x2)/2, x2); x = steady(Q[:, 0], np.clip(tx, x1, x2), x1, x2, ex); lo, hi = np.minimum(my, H/2-1), np.maximum(H-my, H/2+1)
        l2, h2 = np.maximum(lo, np.minimum(b[:, 3]-cut*tall-h/2, hi)), np.minimum(hi, np.maximum(b[:, 1]+.3*cut*tall+h/2, lo)); bad = l2 > h2; l2[bad], h2[bad] = lo[bad], hi[bad]; y = steady(Q[:, 1], np.clip(ty, lo, hi), l2, h2, ey)
        Q = np.asarray(P, float)+np.cumsum(np.stack([-r*(y-H/2), r*(x-W/2)], 1), 0)                              # the crop centre is not the picture centre: a roll shifts it too
    return w, np.stack([x, y], 1), a, Q

if __name__ == '__main__':
    T = timeline(); a, b = pictures(); k = [x[0] for x in T]; print(f'{len(T)} output frames = {len(T)/OUT_FPS} s, last source frame {U[-1]:g} ({U[-1]/FPS:.2f} s) |', {q: k.count(q) for q in ('real', 'rife', 'mean')}, f'| pictures to mask and grade {len(a)}, extra frames for the means {len(b)}')
    print('photo -> output frame', {p: int(np.flatnonzero(U == i)[0]) for p, i in REF.items()}); j = 0
    for s, n in RUNS: print(f'  {s/2:5}x  {n:3d} frames | out {j/OUT_FPS:5.2f}-{(j+n)/OUT_FPS:5.2f} s | source {U[j]/FPS:5.2f}-{U[j+n]/FPS:5.2f} s'); j += n

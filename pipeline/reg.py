"""Seabed registration.  A plain homography leaves up to 10 px here (lens, seabed relief, in-camera stabilisation; residuals of neighbouring points correlate at .98), so every
consecutive step = RANSAC homography + robust cubic warp, fitted both ways on LK matches of the contrast-stretched half-res luma (diver box left out) -> work/steps.npz.
Maps live on a coarse grid (G half-res px) and are composed over time:  Reg().grid(i, j) = position in frame j (half-res px) of every grid node of frame i.
   python -m pipeline.reg k n   |   --merge"""
import sys
import numpy as np, cv2
from .common import WORK
from . import plan as PL
N, HH, HW, G = PL.NSRC, 1680, 1920, 16; GX, GY = HW // G + 1, HH // G + 1
Y = np.load(WORK / "y2.npy", mmap_mode="r") if (WORK / "y2.npy").exists() else None
NODES = np.stack(np.meshgrid(np.arange(GX) * float(G), np.arange(GY) * float(G)), -1)


def hpass(i):
    g = Y[i].astype(np.float32) / 256; lo = cv2.resize(cv2.GaussianBlur(cv2.resize(g, (480, 420), interpolation=cv2.INTER_AREA), (0, 0), 10), (HW, HH), interpolation=cv2.INTER_LINEAR); return cv2.GaussianBlur(g, (0, 0), 1.0) - lo


e8 = lambda h, k=14: np.clip(h * k + 128, 0, 255).astype(np.uint8)


def bgmask(i, m=60):
    b = PL.box_at(i) / 2; M = np.full((HH, HW), 255, np.uint8); M[max(int(b[1] - m), 0):int(b[3] + m), max(int(b[0] - m), 0):int(b[2] + m)] = 0; return M


def lk(A, B, p, init=None, win=31, lev=4):
    f = dict(winSize=(win, win), maxLevel=lev, criteria=(3, 40, .005)); g = lambda a, b, x, y: cv2.calcOpticalFlowPyrLK(a, b, x, None if y is None else y.copy(), **f, **({} if y is None else dict(flags=cv2.OPTFLOW_USE_INITIAL_FLOW)))
    q, s1, _ = g(A, B, p, init); r, s2, _ = g(B, A, q, None if init is None else p); return q, (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm(r - p, axis=2)[:, 0] < .4)


def terms(p, deg, lim):
    """2-D polynomial terms; positions are clamped to the area that has matches (no wild extrapolation into open water)"""
    u, v = (np.clip(p[..., 0], lim[0], lim[2]) - 960) / 960, (np.clip(p[..., 1], lim[1], lim[3]) - 840) / 960; return np.stack([u ** a * v ** b for a in range(deg + 1) for b in range(deg + 1 - a)], -1)


proj = lambda p, H: cv2.perspectiveTransform(np.asarray(p, np.float64).reshape(-1, 1, 2), H).reshape(np.shape(p))


def warpfit(a, b, deg=3, scale=1.2, lam=1e-4):
    """robust map a -> b: homography, then a polynomial of the residual (Tukey weights)"""
    H, _ = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=2000); lim = np.array([*np.percentile(a, .5, 0), *np.percentile(a, 99.5, 0)]); r = b - proj(a, H); T = terms(a, deg, lim); w = (np.linalg.norm(r, axis=1) < 14).astype(float); C = np.zeros((T.shape[1], 2))
    for it in range(14):
        C = np.linalg.solve((T * w[:, None]).T @ T + lam * w.sum() * np.eye(T.shape[1]), (T * w[:, None]).T @ r); e = np.linalg.norm(r - T @ C, axis=1); s = max(1.48 * np.median(e[w > 0]) if (w > 0).any() else 1, .3) * 3 * scale * (3 if it < 4 else 1); w = np.where(e < s, (1 - (e / s) ** 2) ** 2, 0)
    return H, C, lim, float((w > 0).mean()), float(np.median(e[w > 0]))


def apply(p, m): H, C, lim = m; return proj(p, H) + terms(p, 3, lim) @ C


def step(i):
    A, B = e8(hpass(i)), e8(hpass(i + 1)); m = cv2.min(bgmask(i), bgmask(i + 1)); p = cv2.goodFeaturesToTrack(A, 2500, .008, 12, mask=m, blockSize=9); q, ok = lk(A, B, p); a, b = p[ok][:, 0].astype(float), q[ok][:, 0].astype(float); return warpfit(a, b), warpfit(b, a), len(a)


def sample(F, p):
    """bilinear sample of a node map F (GY, GX, 2) at half-res positions p; linear continuation outside the frame"""
    x, y = p[..., 0] / G, p[..., 1] / G; x0, y0 = np.clip(np.floor(x).astype(int), 0, GX - 2), np.clip(np.floor(y).astype(int), 0, GY - 2); fx, fy = np.clip(x - x0, -3, 4)[..., None], np.clip(y - y0, -3, 4)[..., None]
    return (F[y0, x0] * (1 - fx) + F[y0, x0 + 1] * fx) * (1 - fy) + (F[y0 + 1, x0] * (1 - fx) + F[y0 + 1, x0 + 1] * fx) * fy


class Reg:
    def __init__(s): z = np.load(WORK / "steps.npz"); s.F, s.B = z["F"], z["B"]; s.c = {}

    def grid(s, i, j):
        """nodes of frame i -> half-res position in frame j (composed steps, cached along the way)"""
        if i == j: return NODES.copy()
        if (i, j) not in s.c: d = 1 if j > i else -1; P = s.grid(i, j - d); s.c[i, j] = sample(s.F[j - 1] if d > 0 else s.B[j], P)
        return s.c[i, j]

    def clear(s): s.c = {}


def dense(P, x0, y0, w, h, k=1.0):
    """node map -> cv2.remap maps for a window of a frame whose pixels are k half-res px wide: window origin and output positions in that frame's own px"""
    M = np.array([[k / G, 0, ((x0 + .5) * k - .5) / G], [0, k / G, ((y0 + .5) * k - .5) / G]], np.float64); o = cv2.warpAffine(P.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); return (o + .5) / k - .5


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "--merge":
        R = {}
        for f in WORK.glob("steps_*.npz"): z = np.load(f); R.update({int(i): (a, b, q) for i, a, b, q in zip(z["i"], z["F"], z["B"], z["q"])})
        assert sorted(R) == list(range(N - 1)); q = np.stack([R[i][2] for i in range(N - 1)]); np.savez(WORK / "steps.npz", F=np.stack([R[i][0] for i in range(N - 1)]), B=np.stack([R[i][1] for i in range(N - 1)]), q=q)
        print("matches median %d min %d | used share median %.2f min %.2f | median err %.2f max %.2f half-res px" % (np.median(q[:, 0]), q[:, 0].min(), np.median(q[:, 1]), q[:, 1].min(), np.median(q[:, 2]), q[:, 2].max()))
        P = np.stack([sample(R[i][1], R[i][0]) - NODES for i in range(N - 1)]); print("forward-backward loop error: median %.3f p99 %.3f px" % (np.median(np.linalg.norm(P[:, 45:], axis=-1)), np.percentile(np.linalg.norm(P[:, 45:], axis=-1), 99)))
    else:
        k, n = int(sys.argv[1]), int(sys.argv[2]); fr = list(range(N - 1))[k::n]; F, B, Q = [], [], []
        for i in fr: f, b, m = step(i); F.append(apply(NODES, f[:3])); B.append(apply(NODES, b[:3])); Q.append((m, f[3], f[4]))
        np.savez(WORK / f"steps_{k}.npz", i=np.array(fr), F=np.stack(F).astype(np.float32), B=np.stack(B).astype(np.float32), q=np.array(Q))

"""5. stabilised camera: mask centroid (low-passed) + tracked motion (high-passed) -> camera.plan; roll jitter only. work/cam.npz: per frame inverse 2x3 (output px -> source px)"""
from shell.base import *
from shell import camera as K
from scipy.ndimage import gaussian_filter1d as G, minimum_filter1d as MN
SIG = 6.
def build(cen=None):
    """cen: {frame: (cx, cy)} centroid of the whole-shell mask in source px"""
    n = 495; m = np.load(WORK / "motion.npy"); I = np.cumsum(np.r_[[[0, 0]], m[:, :2]], 0)
    if cen is None: c0 = track()[:, :2]
    else: k = np.array(sorted(cen)); v = np.array([cen[i] for i in k]); e = v - I[k]; c0 = I + np.stack([np.interp(np.arange(n), k, e[:, j]) for j in (0, 1)], 1)
    c = I + G(c0 - I, SIG, axis=0, mode="nearest"); x0, y0, w, h = K.plan(c[:, 0], c[:, 1]); r = np.r_[0, np.cumsum(m[:, 2])]; th = np.clip(r - G(r, 9, mode="nearest"), -1.5, 1.5)      # image content turned by +th too far -> sample along +th
    def mat(i, t):
        s = w[i] / OW; a = np.radians(t); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s; p = np.array([c[i, 0], c[i, 1]]); u0 = (p - [x0[i], y0[i]]) / s; return np.c_[R, p - R @ u0]
    lim = np.ones(n)
    for i in range(n):
        for f in np.linspace(1, 0, 41):
            q = mat(i, th[i] * f) @ np.array([[0, 0, 1], [OW, 0, 1], [0, OH, 1], [OW, OH, 1]]).T
            if (q[0] >= -.01).all() and (q[0] <= W + .01).all() and (q[1] >= -.01).all() and (q[1] <= H + .01).all(): break
        lim[i] = f
    lim = np.minimum(G(MN(lim, 9), 2.5, truncate=1.6), lim); return np.stack([mat(i, th[i] * lim[i]) for i in range(n)]), c, th * lim
def warp(img, M, o, interp=cv2.INTER_LANCZOS4):
    """img: crop with origin o; M maps output edge-coordinates to source edge-coordinates"""
    A = M.copy(); A[:, 2] += A[:, :2] @ [.5, .5] - .5 - np.array(o); return cv2.warpAffine(img, A, (OW, OH), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
if __name__ == "__main__":
    M, c, th = build(); s = M[:, 0, 0]; U = used(); bad = []
    for i in U:
        o = np.array(origin(i)); q = M[i] @ np.array([[0, 0, 1], [OW, 0, 1], [0, OH, 1], [OW, OH, 1]]).T - o[:, None]
        if (q < -.5).any() or (q[0] > CW + .5).any() or (q[1] > CH + .5).any(): bad.append((i, q.min(1).round(), q.max(1).round()))
    print("frames whose crop leaves the stored window", bad[:8], len(bad)); print("roll corr max", np.abs(th).max()); v = np.array([(np.linalg.inv(np.r_[M[i], [[0, 0, 1]]]) @ [*c[i], 1])[:2] for i in range(495)]); print("shell in output x", v[:, 0].min().round(1), v[:, 0].max().round(1), "y%", (v[::30, 1] / 19.2).round(1))

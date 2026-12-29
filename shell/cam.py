"""5. stabilised camera: mask centroid (low-passed) + sub-pixel motion tracked on the shell (high-passed; the bed track differs by parallax) -> camera.plan; roll jitter from the static scene. work/cam.npz: per frame inverse 2x3 (output px -> source px)"""
from shell.base import *
from shell import camera as K
from scipy.ndimage import gaussian_filter1d as G, minimum_filter1d as MN

ALLOW, WJ, WP = 40., 40., 2.
def smooth_curve(lo, hi):
    """smoothest cubic spline p(t) with lo <= p <= hi, drawn to 50 %, at rest at both ends (exact QP)"""
    import clarabel, scipy.sparse as sp; from scipy.interpolate import BSpline
    N, dt = len(lo), 6.; m = int(np.ceil((N - 1) / dt)) + 3; t = (np.arange(m + 4) - 3) * dt; B = np.stack([BSpline(t, np.eye(m)[r], 3, extrapolate=True)(np.arange(N, dtype=float)) for r in range(m)], 1); E = np.eye(m)
    A = np.vstack([np.diff(E, 3, axis=0) * WJ, np.diff(E, 2, axis=0) * WJ / 10, E * WP, np.diff(E, axis=0)[[0, 1, 2, -3, -2, -1]] * 30]); b = np.r_[np.zeros(2 * m - 5), np.full(m, .5 * WP), np.zeros(6)]; st = clarabel.DefaultSettings(); st.verbose = False
    r = clarabel.DefaultSolver(sp.csc_matrix(np.triu(A.T @ A)), -A.T @ b, sp.csc_matrix(np.vstack([B, -B])), np.r_[hi, -lo], [clarabel.NonnegativeConeT(2 * N)], st).solve(); assert str(r.status) == "Solved", r.status; return B @ np.array(r.x)
def build(cen=None):
    """cen: {frame: (cx, cy)} centroid of the whole-shell mask in source px"""
    n = 495; m = np.load(WORK / "motion.npy"); I = np.cumsum(np.r_[[[0, 0]], m[:, :2]], 0)
    if cen is None: c0 = track()[:, :2]
    else:
        k = np.array(sorted(cen)); t = np.load(WORK / "shelltrack.npz"); assert (t["U"] == k).all(); J = np.cumsum(np.r_[[[0, 0]], t["R"][:, :2]], 0); D = J - I[k]; I = I + np.stack([np.interp(np.arange(n), k, D[:, j]) for j in (0, 1)], 1); v = np.array([cen[i] for i in k]); e = v - I[k]; from scipy.ndimage import median_filter as MF; e = MF(e, (7, 1), mode="nearest"); c0 = I + np.stack([np.interp(np.arange(n), k, e[:, j]) for j in (0, 1)], 1)
    from shell.timemap import build as tm
    u = tm()[0]; j = np.arange(len(u)); at = lambda v: np.interp(np.arange(n), u, v)      # output-time curve -> source frames
    c = I + np.stack([at(G(np.interp(u, np.arange(n), (c0 - I)[:, q]), 8., mode="nearest")) for q in (0, 1)], 1)
    x0, _, w, h = K.plan(c[:, 0], c[:, 1]); r = np.r_[0, np.cumsum(m[:, 2])]; th = np.clip(r - G(r, 9, mode="nearest"), -1.5, 1.5)      # image content turned by +th too far -> sample along +th
    # height of the shell in the picture: 50 %, lower only where the source ends. camera.plan slides in source time, which the speed ramp turns into drops; here: the smoothest curve in OUTPUT time inside the limits
    I_ = lambda v: np.interp(u, np.arange(n), v); lo = I_(1 - (H - c[:, 1]) / h); oy = np.array([origin(i)[1] + 22. for i in range(n)]); hi = I_((c[:, 1] - oy) / h)
    if cen is not None:      # the shell's lowest point stays inside the picture; where the source itself cuts it, the picture ends (almost) with the source. ALLOW: px of tip that may leave right next to those frames,
        # where the corridor closes: 0 px costs 5 px of bobbing, 40 px about 1
        tip = np.array([(np.nonzero((np.load(WORK / f"zone/{i:04d}.npz")["S"] > 100).any(1))[0].max() + 1) * 4. + origin(i)[1] for i in k]); ct = I_(np.interp(np.arange(n), k, (tip >= H - 6).astype(float))); tp = np.interp(np.arange(n), k, tip); hi = np.minimum(hi, np.where(ct > .01, lo + .05, I_(1 - (tp - c[:, 1]) / h) + (ALLOW - np.minimum(24, .1 * I_((H - tp).clip(0)))) / OH))
    lo = np.maximum(lo, .05); hi = np.maximum(np.minimum(hi, .95), lo + 1e-5); q = smooth_curve(lo, hi); py = at(q); y0 = np.clip(c[:, 1] - py * h, 0, H - h)
    def mat(i, t):
        s = w[i] / OW; a = np.radians(t); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s; p = np.array([c[i, 0], c[i, 1]]); u0 = (p - [x0[i], y0[i]]) / s; return np.c_[R, p - R @ u0]
    build.info = dict(lo=lo, hi=hi, p=q)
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
    import json; q = json.loads((WORK / "qa.json").read_text()); cen = {int(k): tuple(v["c"]) for k, v in q.items()}; M, c, th = build(cen); np.savez(WORK / "cam.npz", M=M, c=c); U = sorted(cen); t = np.load(WORK / "shelltrack.npz")["R"]; inv = lambda i, p: (np.linalg.inv(np.r_[M[i], [[0, 0, 1]]]) @ [*p, 1])[:2]
    v = np.array([inv(i, cen[i]) for i in U]); T_ = np.array(cen[U[0]]) + np.cumsum(np.r_[[[0, 0]], t[:, :2]], 0); w = np.array([inv(i, p) for i, p in zip(U, T_)]); d = np.diff(w - np.array([inv(i, c[i]) for i in U]), axis=0); print("mask centroid in output x", np.percentile(v[:, 0], [0, 5, 95, 100]).round(1), "| shell-track step against the camera, px: p95", np.percentile(np.hypot(*d.T), 95).round(2), "max", np.hypot(*d.T).max().round(2), "| roll max", np.abs(th).max().round(2)); print("frame of max", U[int(np.hypot(*d.T).argmax())], "y% ", (v[::28, 1] / 19.2).round(1))
    bad = [i for i in U for q_ in [M[i] @ np.array([[0, 0, 1], [OW, 0, 1], [0, OH, 1], [OW, OH, 1]]).T - np.array(origin(i))[:, None]] if q_.min() < -.5 or q_[0].max() > CW + .5 or q_[1].max() > CH + .5]; print("crop leaves the stored window:", bad); P_ = build.info; y = P_["p"] * OH; print("height curve % every 30 outputs", (100 * P_["p"][::30]).round(1), "max speed px/frame", np.abs(np.diff(y)).max().round(2), "max accel", np.abs(np.diff(y, 2)).max().round(3), "slack min lo/hi", (P_["p"] - P_["lo"]).min().round(4), (P_["hi"] - P_["p"]).min().round(4))

"""camera motion on the static scene around the shell (shell itself excluded): local translation of the shell point and roll, frame to frame, sub-pixel. work/motion.npy: dx,dy (source px, at the shell centre), roll (deg), scale, inliers"""
from shell.base import *
from concurrent.futures import ThreadPoolExecutor
if __name__ == "__main__":
    cv2.setNumThreads(1); X = np.load(WORK / "prox.npy", mmap_mode="r"); T = track(); cl = lambda: cv2.createCLAHE(4, (8, 8))
    def pair(i):
        c = cl(); g = lambda x: c.apply((np.clip(luma(x.astype(np.float32) / 255), 0, 1) ** .5 * 255).astype(np.uint8)); a, b = g(X[i]), g(X[i + 1]); cx, cy, w, h = T[i] / 4
        yy, xx = np.mgrid[:840, :960]; sh = (np.abs(xx - cx) < .85 * w + 6) & (np.abs(yy - cy) < .8 * h + 6); near = np.hypot(xx - cx, yy - cy) < 330; m = (near & ~sh).astype(np.uint8) * 255
        p = cv2.goodFeaturesToTrack(a, 900, .004, 7, mask=m, blockSize=5)
        if p is None: return [np.nan] * 5
        d = dict(winSize=(25, 25), maxLevel=5, criteria=(3, 40, .003)); q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **d); r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **d); ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(r - p).max((1, 2)) < .3)
        P, Q = p[ok, 0] - [cx, cy], q[ok, 0] - [cx, cy]
        # homography near the shell -> exact displacement at the shell point; similarity -> roll
        Hm, ih = cv2.findHomography(P, Q, cv2.RANSAC, 1.); M, _ = cv2.estimateAffinePartial2D(P, Q, ransacReprojThreshold=1.5); J = Hm / Hm[2, 2]; t = J[:2, 2]; A = J[:2, :2] - np.outer(t, J[2, :2]); roll = np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
        return [t[0] * 4, t[1] * 4, roll, np.sqrt(abs(np.linalg.det(A))), float(ih.sum())]
    with ThreadPoolExecutor(4) as E: R = np.array(list(E.map(pair, range(494))))
    np.save(WORK / "motion.npy", R); c = np.cumsum(np.r_[[[0, 0]], R[:, :2]], 0); e = c - (T[:, :2] - T[0, :2]); print("inliers min/median", R[:, 4].min(), np.median(R[:, 4])); print("drift vs blob track (px)", np.round(np.ptp(e, 0)), "roll total", np.round(np.cumsum(R[:, 2])[::50], 1)); print("step noise |track - blob| median", np.round(np.median(np.abs(np.diff(e, axis=0)), 0), 2)); r = np.cumsum(R[:, 2]); from scipy.ndimage import gaussian_filter1d as G; print("fast roll residual max/std", np.abs(r - G(r, 10)).max().round(2), (r - G(r, 10)).std().round(2))

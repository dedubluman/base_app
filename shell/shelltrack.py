"""sub-pixel motion of the shell itself between consecutive used frames (LK on shell + its rim, full resolution luma), for the steady centre. -> work/shelltrack.npz: frames, step (source px at the shell centre), n"""
import json
from concurrent.futures import ThreadPoolExecutor
from shell.base import *
if __name__ == "__main__":
    cv2.setNumThreads(1); q = {int(k): v for k, v in json.loads((WORK / "qa.json").read_text()).items()}; U = sorted(q); G = {}
    def gray(i, r):
        a = np.load(WORK / f"den/{i:04d}.npy", mmap_mode="r"); ox, oy = origin(i); c = q[i]["c"]; x0, y0 = [int(v) for v in (max(c[0] - ox - r, 0), max(c[1] - oy - r, 0))]; p = f16(np.asarray(a[y0:y0 + 2 * r, x0:x0 + 2 * r])); g = (np.clip(luma(p), 0, 1) ** .5 * 255).astype(np.uint8); return cv2.copyMakeBorder(g, 0, 2 * r - g.shape[0], 0, 2 * r - g.shape[1], cv2.BORDER_REPLICATE), (x0 + ox, y0 + oy)
    def pair(k):
        i, j = U[k], U[k + 1]; r = int(np.clip(.9 * q[i]["w"] + 60, 220, 760)); (A, oa), (B, ob) = gray(i, r), gray(j, r); ca = np.array(q[i]["c"]) - oa; z = np.load(WORK / f"zone/{i:04d}.npz")["S"]; o = np.array(origin(i)); m = cv2.resize(z, (CW, CH), interpolation=cv2.INTER_LINEAR)[oa[1] - o[1]:oa[1] - o[1] + A.shape[0], oa[0] - o[0]:oa[0] - o[0] + A.shape[1]]; m = cv2.copyMakeBorder(m, 0, A.shape[0] - m.shape[0], 0, A.shape[1] - m.shape[1], cv2.BORDER_CONSTANT); m = cv2.erode((m > 127).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
        p = cv2.goodFeaturesToTrack(A, 400, .01, 5, mask=m, blockSize=7)
        if p is None or len(p) < 8: return [np.nan] * 3
        g = (np.array(q[j]["c"]) - ob) - ca; p0 = (p + g.astype(np.float32)).astype(np.float32); d = dict(winSize=(31, 31), maxLevel=3, criteria=(3, 50, .002), flags=cv2.OPTFLOW_USE_INITIAL_FLOW); r, s, _ = cv2.calcOpticalFlowPyrLK(A, B, p, p0.copy(), **d); b, s2, _ = cv2.calcOpticalFlowPyrLK(B, A, r, p.copy(), **d); ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(b - p).max((1, 2)) < .5)
        if ok.sum() < 6: return [np.nan] * 3
        M, inl = cv2.estimateAffinePartial2D(p[ok, 0] - ca.astype(np.float32), r[ok, 0] - ca.astype(np.float32), ransacReprojThreshold=2.); t = M[:, 2] + np.array(ob) - np.array(oa); return [t[0], t[1], int(inl.sum())]
    with ThreadPoolExecutor(2) as E: R = np.array(list(E.map(pair, range(len(U) - 1))), float)
    np.savez(WORK / "shelltrack.npz", U=U, R=R); print("missing", int(np.isnan(R[:, 0]).sum()), "inliers p5/median", np.nanpercentile(R[:, 2], [5, 50])); C = np.array([q[i]["c"] for i in U]); I = C[0] + np.cumsum(np.r_[[[0, 0]], np.nan_to_num(R[:, :2])], 0); e = C - I; print("mask centroid minus shell track, step noise p50/p95", np.percentile(np.hypot(*np.diff(e, axis=0).T), [50, 95]).round(2))
    m = np.load(WORK / "motion.npy"); J = np.cumsum(np.r_[[[0, 0]], m[:, :2]], 0)[U]; print("scene track vs shell track, step diff p50/p95", np.nanpercentile(np.hypot(*(np.diff(J, axis=0) - R[:, :2]).T), [50, 95]).round(2))

"""steadiness of the shell in a finished video: frame-to-frame motion of the shell (dx, dy at its centre, roll) with independent trackers on decoded frames, then path minus its smoothed path (sigma 4 frames).
python -m shell.jerk FILE [maskdir] [a b]   -> work/jerk_NAME.json"""
import sys, json
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as G
from shell.base import *
from shell.timemap import build as tm
def dec(F, j0, n):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(j0 - .5, 0) / 30:.5f}", "-i", F, "-frames:v", str(n), "-vf", "scale=in_range=tv:out_range=full:in_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout; return np.frombuffer(p, np.uint8).reshape(-1, OH, OW, 3)
def wt(u, d="grdw"): i = int(np.floor(u)); t = u - i; r = lambda k: np.load(WORK / f"{d}/{k:04d}.npy")[..., :2].astype(np.float32) / 255; return r(i) if t == 0 else (1 - t) * r(i) + t * r(i + 1)
def lk(A, B, m, c, win=31):
    """similarity at point c from forward-backward checked LK features inside m"""
    p = cv2.goodFeaturesToTrack(A, 500, .008, 5, mask=m, blockSize=7)
    if p is None or len(p) < 8: return [np.nan] * 3
    d = dict(winSize=(win, win), maxLevel=3, criteria=(3, 40, .003)); r, s, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **d); q, s2, _ = cv2.calcOpticalFlowPyrLK(B, A, r, None, **d); ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(q - p).max((1, 2)) < .5)
    if ok.sum() < 6: return [np.nan] * 3
    M, _ = cv2.estimateAffinePartial2D(p[ok, 0] - c, r[ok, 0] - c, ransacReprojThreshold=2.); return [float(M[0, 2]), float(M[1, 2]), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))]
def ecc(A, B, m, c, s0):
    """intensity alignment (ECC, rigid) of the shell window, blur-tolerant; start s0"""
    ys, xs = np.nonzero(m); x0, y0, x1, y1 = [int(v) for v in (max(xs.min() - 6, 0), max(ys.min() - 6, 0), min(xs.max() + 6, A.shape[1]), min(ys.max() + 6, A.shape[0]))]; a, b, k = A[y0:y1, x0:x1], B[y0:y1, x0:x1], m[y0:y1, x0:x1]; f = 2 if (x1 - x0) > 300 else 1; h, w = a.shape; z = lambda v, i=cv2.INTER_AREA: cv2.resize(v, (w // f, h // f), interpolation=i) if f > 1 else v
    a, b, k = z(a).astype(np.float32), z(b).astype(np.float32), z(k, cv2.INTER_NEAREST); q = (np.array(c) - [x0, y0]) / f; r = np.radians(s0[2]) if np.isfinite(s0).all() else 0.; t = np.array(s0[:2]) / f if np.isfinite(s0).all() else np.zeros(2); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); M = np.c_[R, q + t - R @ q].astype(np.float32)
    try: _, M = cv2.findTransformECC(a, b, M, cv2.MOTION_EUCLIDEAN, (3, 40, 1e-5), k, 5)
    except cv2.error: return [np.nan] * 3
    d = M[:, :2] @ q + M[:, 2] - q; return [float(d[0] * f), float(d[1] * f), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))]
def pair(A, B, S, rock, j):
    """motion of the shell between two luma pictures: LK on the shell, LK on shell + near stone, ECC on the shell, LK on the near stone"""
    k5 = np.ones((5, 5), np.uint8); mo = cv2.moments(S, True); c = np.float32([mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]); sz = np.sqrt(mo["m00"]); near = (cv2.distanceTransform(1 - S, cv2.DIST_L2, 5) < .35 * sz) & (S == 0); near = (near & (rock > .6) if rock is not None else near).astype(np.uint8)
    ys, xs = np.nonzero(near | S); x0, y0, x1, y1 = [int(v) for v in (max(xs.min() - 24, 0), max(ys.min() - 24, 0), min(xs.max() + 25, OW), min(ys.max() + 25, OH))]; W_ = np.s_[y0:y1, x0:x1]; A, B, S, near = [np.ascontiguousarray(v[W_]) for v in (A, B, S, near)]; full = c.copy(); c = c - np.float32([x0, y0]); s1 = lk(A, B, cv2.erode(S, k5) * 255, c)
    return dict(j=j, c=[float(v) for v in full], shell=s1, both=lk(A, B, (cv2.erode(S, k5) | near) * 255, c), ecc=ecc(A, B, cv2.dilate(S, k5) * 255, c, s1), rock=lk(A, B, near * 255, c))
def chunk(a):
    F, D, j0, n = a; cv2.setNumThreads(1); u = tm()[0]; X = dec(F, j0, n + 1); g = [(luma(x.astype(np.float32) / 255).clip(0, 1) * 255).astype(np.uint8) for x in X]; R = []
    for k in range(min(n, len(X) - 1)): w = wt(u[j0 + k], D); R.append(pair(g[k], g[k + 1], (w[..., 1] > .5).astype(np.uint8), w[..., 0], j0 + k))
    return R
def dev(st, sg=4.): p = np.cumsum(np.r_[np.zeros((1, st.shape[1])), np.nan_to_num(st)], 0); return p - G(p, sg, axis=0, mode="nearest"), p
def report(R, name=""):
    for t in ("shell", "both", "ecc", "rock"):
        st = np.array([r[t] for r in R], float); e, p = dev(st); h = np.hypot(e[:, 0], e[:, 1]); s = st - G(np.nan_to_num(st), 4., axis=0, mode="nearest"); hs = np.hypot(s[:, 0], s[:, 1]); runs = lambda v, th: (lambda q: [(int(a[0]), int(a[-1])) for a in np.split(q, np.flatnonzero(np.diff(q) > 3) + 1)] if len(q) else [])(np.flatnonzero(v > th))
        print(f"{t:5s} lost {int(np.isnan(st[:, 0]).sum())} | path dev max {h.max():.2f} at {int(h.argmax())} (x {np.abs(e[:, 0]).max():.2f} at {int(np.abs(e[:, 0]).argmax())}) p95 {np.percentile(h, 95):.2f} >1.5 at {runs(h, 1.5)} | step dev max {np.nanmax(hs):.2f} at {int(np.nanargmax(hs))} >1.5 at {runs(np.nan_to_num(hs), 1.5)} | roll dev max {np.abs(e[:, 2]).max():.2f} at {int(np.abs(e[:, 2]).argmax())} >.3 at {runs(np.abs(e[:, 2]), .3)}")
if __name__ == "__main__":
    F = sys.argv[1]; D = sys.argv[2] if len(sys.argv) > 2 else "grdw"; a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 449)
    with Pool(4) as P: R = sum(P.map(chunk, [(F, D, j, min(16, b - j)) for j in range(a, b, 16)], chunksize=1), [])
    (WORK / f"jerk_{Path(F).stem}.json").write_text(json.dumps(R)); report(R)

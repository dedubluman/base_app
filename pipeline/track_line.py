"""Frame-to-frame background motion (translation + rotation) on the 960x840 proxies of all source frames: diver box, selfie stick, sun and white
foam are masked out; LK + RANSAC refined by masked ECC on low-frequency structure, which ignores drifting particles.
There is no surface line in this clip: work/line.json holds -1 for every frame.
   python -m pipeline.track_line k n   (chunk k of n -> work/track_k.npz)   |   python -m pipeline.track_line --join n   (-> work/track.npz: dx, dy, theta in full-res px)"""
import json, sys, time
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from .common import *
from . import plan as PL, tested as TS
P = np.load(WORK / "proxy.npy", mmap_mode="r"); N = PL.NSRC; S = 4; C0 = np.array([480, 420.])
gray = lambda i: (P[i].astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32))
YY, XX = np.mgrid[0:840, 0:960].astype(np.float32) * S


def keep(i):
    """uint8 mask of trackable background"""
    t = i / PL.FPS; m = np.ones((840, 960), bool)
    if t < PL.GONE + .4:
        b = PL.box_at(i); g = 240 if t < 6.7 else 160; m &= ~((XX > b[0] - g) & (XX < b[2] + g) & (YY > b[1] - g) & (YY < b[3] + g)); m &= ~((YY > 1250) & (XX > 1890 + (YY - 1500) * .15) & (XX < 2520 + (YY - 1500) * .5))      # him, the stick
    y = TS.lin(P[i].astype(np.float32) / 255) + 2e-3; r = np.log(y[..., 1] / y[..., 0]); g = gray(i); w = (r < np.median(r[m]) - .35) & (g > np.median(g[m])) | (g > 225)                                                              # foam, sun: whiter than the water
    if t < 17.3: m &= cv2.dilate(cv2.morphologyEx(w.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((17, 17), np.uint8)) == 0
    else: m &= cv2.dilate((g > 235).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    return m.astype(np.uint8)


def prep(i):
    g = gray(i); lo = cv2.GaussianBlur(g, (0, 0), 2.5); return np.clip(g, 0, 255).astype(np.uint8), (lo - cv2.GaussianBlur(g, (0, 0), 28)).astype(np.float32)


def pair(A, B, m):
    W0 = np.eye(2, 3, dtype=np.float32); inl = 0; nin = 0
    pts = cv2.goodFeaturesToTrack(cv2.GaussianBlur(A[0], (0, 0), 1.5), 800, .002, 9, mask=m * 255, blockSize=9)
    if pts is not None and len(pts) >= 20:
        n1, st, _ = cv2.calcOpticalFlowPyrLK(A[0], B[0], pts, None, winSize=(31, 31), maxLevel=4); bk, s2, _ = cv2.calcOpticalFlowPyrLK(B[0], A[0], n1, None, winSize=(31, 31), maxLevel=4)
        ok = (st[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm(bk - pts, axis=2)[:, 0] < .7)
        if ok.sum() >= 15:
            M, il = cv2.estimateAffinePartial2D(pts[ok][:, 0], n1[ok][:, 0], method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=2000)
            if M is not None and il.mean() > .35: th = np.arctan2(M[1, 0], M[0, 0]); inl = float(il.mean()); nin = int(il.sum()); d = M[:, :2] @ C0 + M[:, 2] - C0; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); W0 = np.concatenate([R, (C0 + d - R @ C0)[:, None]], 1).astype(np.float32)
    try: cc, W1 = cv2.findTransformECC(A[1], B[1], W0.copy(), cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5), m, 1)
    except cv2.error: cc, W1 = 0.0, W0
    f = lambda M: (M[:, :2] @ C0 + M[:, 2] - C0); gap = np.linalg.norm(f(W1) - f(W0))
    if gap > 6 and inl > .5: W1 = W0
    d = f(W1); return [d[0] * S, d[1] * S, np.arctan2(W1[1, 0], W1[0, 0])], [cc, inl, gap * S, nin, float(m.mean())]


def chunk(k, n):
    cv2.setNumThreads(1); idx = np.array_split(np.arange(1, N), n)[k]; res, q = np.zeros((N, 3)), np.zeros((N, 5)); A, ka = prep(idx[0] - 1), keep(idx[0] - 1); t0 = time.time(); D = PL.dups()
    for i in idx:
        if i in D: q[i] = [1, 1, 0, 0, 1]; continue                                   # an exact duplicate: no motion, the reference stays the same picture
        B, kb = prep(i), keep(i); res[i], q[i] = pair(A, B, ka & kb); A, ka = B, kb
    np.savez(WORK / f"track_{k}.npz", d=res, q=q); print(f"[track{k}] {len(idx)} frames {time.time() - t0:.0f}s", flush=True)


def join(n):
    Z = [np.load(WORK / f"track_{k}.npz") for k in range(n)]; res = sum(z["d"] for z in Z); q = sum(z["q"] for z in Z); np.savez(WORK / "track.npz", d=res, q=q); (WORK / "line.json").write_text(json.dumps({str(i): -1.0 for i in range(N)})); C = np.cumsum(res, 0); D = np.array([i in PL.dups() for i in range(N)]); D[0] = True
    print("ECC cc median %.3f p5 %.3f; LK inlier median %.2f, points median %d; |ECC-LK| median %.1f px p95 %.1f" % (np.median(q[~D, 0]), np.percentile(q[~D, 0], 5), np.median(q[~D, 1]), np.median(q[~D, 3]), np.median(q[~D, 2]), np.percentile(q[~D, 2], 95)))
    for a, b in ((0, 1.5), (1.5, 2.5), (2.5, 6), (6, 11), (11, 16.2), (16.2, 17.5), (17.5, 19.3), (19.3, 21), (21, 24), (24, 26.8)):
        k = slice(int(a * PL.FPS), int(b * PL.FPS)); h = (C - gaussian_filter1d(C, 12, axis=0, mode="nearest"))[k]; g = ~D[k]; print((a, b), "path range x %.0f y %.0f px, roll %.1f deg | jitter rms x %.1f y %.1f px, roll %.3f deg | cc median %.2f min %.2f, LK %.2f, |ECC-LK| p90 %.0f, area %.2f" % (np.ptp(C[k, 0]), np.ptp(C[k, 1]), np.degrees(np.ptp(C[k, 2])), h[:, 0].std(), h[:, 1].std(), np.degrees(h[:, 2].std()), np.median(q[k][g, 0]), q[k][g, 0].min(), np.median(q[k][g, 1]), np.percentile(q[k][g, 2], 90), np.median(q[k][g, 4])))


if __name__ == "__main__":
    join(int(sys.argv[2])) if sys.argv[1] == "--join" else chunk(int(sys.argv[1]), int(sys.argv[2]))

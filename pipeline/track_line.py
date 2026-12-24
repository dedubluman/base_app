"""On the 960x840 proxies of all source frames: (1) surface line = row where ripple texture (|d luma/dy|) drops to open-water level,
searched around the clip-facts prior and smoothed over time -> work/line.json {frame: fraction of height};
(2) frame-to-frame background motion (translation + rotation), diver box and surface excluded: LK + RANSAC refined by masked ECC
on low-frequency structure, which ignores particles -> work/track.npz (dx, dy, theta per frame, full-res px)."""
import json, sys, time
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, median_filter
from .common import *
from . import plan as PL
cv2.setNumThreads(2)
P = np.load(WORK / "proxy.npy", mmap_mode="r"); N = 936; S = 4
PRI = [(0, -.2), (16.2, -.06), (17, 0.0), (20, .32), (23, .32), (28.3, .35), (30, .40), (31.2, .54), (33, .7)]
prior = lambda t: float(np.interp(t, [p[0] for p in PRI], [p[1] for p in PRI]))
gray = lambda i: (P[i].astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32))


def lines():
    raw = {}; conf = {}
    for i in range(int(16.4 * PL.FPS), N):
        g = cv2.GaussianBlur(gray(i), (0, 0), 1.0); e = np.abs(np.diff(g, axis=0)); b = PL.box_at(i) / S; e[:, int(max(b[0] - 40, 0)):int(b[2] + 40)] = np.nan
        prof = np.log(np.nanmean(np.minimum(e, 6), axis=1) + .02); prof = gaussian_filter1d(prof, 5); d = -np.gradient(gaussian_filter1d(prof, 5)); p = prior(i / PL.FPS) * 840
        a, z = int(max(p - 90, 4)), int(max(p + 90, 30)); k = a + int(np.argmax(d[a:z] * np.exp(-.5 * ((np.arange(a, z) - p) / 60) ** 2))); raw[i] = k / 840; conf[i] = float(d[k])
    fr = np.array(sorted(raw)); v = np.array([raw[i] for i in fr]); m = median_filter(v, 15, mode="nearest"); s = gaussian_filter1d(m, 6, mode="nearest")
    for t in (17, 18, 19, 20, 21.5, 23, 25, 26, 27, 28.33, 29, 30, 31.2):
        j = int(np.argmin(abs(fr - t * PL.FPS))); print(f"t {t}: raw {v[j]:.3f} smooth {s[j]:.3f} prior {prior(t):.3f}")
    out = {str(i): prior(i / PL.FPS) for i in range(PL.NSRC)}
    for i, x in zip(fr, s):                                      # before it enters (t < 17.3) follow the prior, then the measurement
        w = np.clip((i / PL.FPS - 17.0) / .6, 0, 1); out[str(i)] = float((1 - w) * prior(i / PL.FPS) + w * x)
    (WORK / "line.json").write_text(json.dumps(out)); print("raw-smooth rms %.4f of H" % np.std(v - s))


def track():
    line = json.loads((WORK / "line.json").read_text()); yy, xx = np.mgrid[0:840, 0:960]; res = np.zeros((N, 3)); q = np.zeros((N, 3)); t0 = time.time()
    def prep(i):
        g = gray(i); lo = cv2.GaussianBlur(g, (0, 0), 2.5); return np.clip(g, 0, 255).astype(np.uint8), (lo - cv2.GaussianBlur(g, (0, 0), 28)).astype(np.float32)
    A = prep(0)
    for i in range(1, N):
        B = prep(i); m = np.ones((840, 960), np.uint8)
        for j in (i - 1, i):
            b = PL.box_at(j) / S; m[int(max(b[1] - 40, 0)):int(b[3] + 40), int(max(b[0] - 40, 0)):int(b[2] + 40)] = 0; m[:int(max(line[str(j)] * 840 + 25, 0))] = 0
        W0 = np.eye(2, 3, dtype=np.float32); inl = 0
        pts = cv2.goodFeaturesToTrack(cv2.GaussianBlur(A[0], (0, 0), 1.5), 800, .002, 9, mask=m * 255, blockSize=9)
        if pts is not None and len(pts) >= 20:
            n1, st, _ = cv2.calcOpticalFlowPyrLK(A[0], B[0], pts, None, winSize=(31, 31), maxLevel=4); bk, s2, _ = cv2.calcOpticalFlowPyrLK(B[0], A[0], n1, None, winSize=(31, 31), maxLevel=4)
            ok = (st[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm(bk - pts, axis=2)[:, 0] < .7)
            if ok.sum() >= 15:
                M, il = cv2.estimateAffinePartial2D(pts[ok][:, 0], n1[ok][:, 0], method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=2000)
                if M is not None and il.mean() > .35: th = np.arctan2(M[1, 0], M[0, 0]); inl = float(il.mean()); c = np.array([480, 420.]); d = M[:, :2] @ c + M[:, 2] - c; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); W0 = np.concatenate([R, (c + d - R @ c)[:, None]], 1).astype(np.float32)
        try: cc, W1 = cv2.findTransformECC(A[1], B[1], W0.copy(), cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5), m, 1)
        except cv2.error: cc, W1 = 0.0, W0
        c = np.array([480, 420.]); f = lambda M: (M[:, :2] @ c + M[:, 2] - c)
        if np.linalg.norm(f(W1) - f(W0)) > 6 and inl > .5: W1 = W0
        d = f(W1); res[i] = [d[0] * S, d[1] * S, np.arctan2(W1[1, 0], W1[0, 0])]; q[i] = [cc, inl, np.linalg.norm(f(W1) - f(W0)) * S]; A = B
    np.savez(WORK / "track.npz", d=res, q=q); C = np.cumsum(res, 0)
    print("tracked %.0fs; ECC cc median %.3f min %.3f; LK inlier median %.2f; |ECC-LK| median %.1f px p95 %.1f" % (time.time() - t0, np.median(q[1:, 0]), q[1:, 0].min(), np.median(q[1:, 1]), np.median(q[1:, 2]), np.percentile(q[1:, 2], 95)))
    for a, b in ((0, 14), (14, 17), (17, 25.5), (25.6, 31.2)):
        k = slice(int(a * PL.FPS), int(b * PL.FPS)); h = C[k] - gaussian_filter1d(C, 12, axis=0, mode="nearest")[k]; print((a, b), "path range x %.0f y %.0f | jitter rms x %.1f y %.1f px, roll %.3f deg | cc min %.2f" % (np.ptp(C[k, 0]), np.ptp(C[k, 1]), h[:, 0].std(), h[:, 1].std(), np.degrees(h[:, 2].std()), q[k, 0].min()))


if __name__ == "__main__":
    lines(); track()

"""shell pose (position, roll) in every used frame, measured on shell texture and the stone right around it: each raw frame is aligned to the running average of its neighbours (robust Gauss-Newton on locally normalised luma), again and again, so that no frame-to-frame error adds up. Works in the stabilised view of cam.npz (work/stab_L.npy).
python -m shell.lock [rounds] [resume] -> work/lock.npz: J output time, X (n,2) px, th deg, sz"""
import sys, json
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as G
from shell.base import *
from shell.timemap import build as tm
cv2.setNumThreads(1)      # OpenCV threads do not survive the fork of a pool
U = [int(i) for i in used()]; n = len(U); LL = np.load(WORK / "stab_L.npy", mmap_mode="r"); P = 320; C0 = (P - 1) / 2; J = np.interp(U, tm()[0], np.arange(450.)); SG = 3.2; H2, W2 = OH // 2, OW // 2
yy, xx = np.mgrid[:P, :P].astype(np.float32); X_, Y_ = xx - C0, yy - C0
def patch(img, p, sz, f=1., border=0, inter=cv2.INTER_LINEAR):
    """square patch around pose p = (x, y, deg, log scale), sz = px of the picture per patch px; f = size of img relative to the output"""
    a = np.radians(p[2]); s = sz * np.exp(p[3]); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s * f; t = np.array([(p[0] + .5) * f - .5, (p[1] + .5) * f - .5]) - R @ [C0, C0]; return cv2.warpAffine(img, np.c_[R, t], (P, P), flags=inter | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
def norm(I, ok, s0=1.2, s1=9.):
    okb = blur(ok, s1); lo = blur(I * ok, s1) / np.maximum(okb, .05); d = (blur(I * ok, s0) / np.maximum(blur(ok, s0), .05) - lo) * ok; e = np.sqrt(blur(d * d, s1) / np.maximum(okb, .05)); return d / (e + 2.)
def sample(a):
    k, p, sz = a; I = patch(np.array(LL[k]), p, sz).astype(np.float32); ok = patch(np.full((OH, OW), 255, np.uint8), p, sz).astype(np.float32) / 255; return norm(I, (ok > .99).astype(np.float32)).astype(np.float16), (cv2.erode(ok, np.ones((5, 5))) > .99)
def align(a):
    """correction of pose k against the average of its neighbours"""
    k, p, sz, wm = a; cv2.setNumThreads(1); T = 0; w = 0
    for q in range(n):
        if q == k or abs(J[q] - J[k]) > 2.6 * SG: continue
        g = np.exp(-.5 * ((J[q] - J[k]) / SG) ** 2) * DT[q]; T = T + g * NN[q].astype(np.float32) * OK[q]; w = w + g * OK[q]
    T = (T / np.maximum(w, 1e-3)).astype(np.float32); T = blur(T, .8); W0 = wm * (w > .2 * np.max(w)); Tx, Ty = cv2.Sobel(T, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(T, cv2.CV_32F, 0, 1) / 8; SD = np.stack([Tx, Ty, X_ * Ty - Y_ * Tx, X_ * Tx + Y_ * Ty], -1); p = np.array(p, float); L = np.array(LL[k]); full = np.full((OH, OW), 255, np.uint8)
    for it in range(14):
        I = patch(L, p, sz).astype(np.float32); ok = (patch(full, p, sz) > 252).astype(np.float32); A = blur(norm(I, ok), .8); ww = W0 * ok; g = (ww * A * T).sum() / max((ww * T * T).sum(), 1e-3); r = A - g * T; c = 1.5 * np.sqrt((ww * r * r).sum() / max(ww.sum(), 1)); v = (ww / (1 + (r / c) ** 2))[..., None] * SD * g; M = (v.reshape(-1, 4).T @ (SD * g).reshape(-1, 4)); M[3, 3] *= 3.; M += np.diag([1e-3 * np.trace(M) / 4] * 2 + [1e-3 * M[2, 2], 1e-3 * M[3, 3]]); d = np.linalg.solve(M, (v * r[..., None]).sum((0, 1)))
        # inverse composition: the picture content sits at -d in the patch
        s = sz * np.exp(p[3]); a_ = np.radians(p[2]); R = np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) * s; p[:2] -= R @ d[:2] * .9; p[2] -= np.degrees(d[2]) * .9; p[3] -= np.clip(d[3], -.02, .02) * .9
        if np.hypot(d[0], d[1]) * s < .01 and abs(np.degrees(d[2])) < .003: break
    q = float((ww * A * T).sum() / np.sqrt(max((ww * A * A).sum() * (ww * T * T).sum(), 1e-6))); return p, q
def smooth(v, sg):
    """Gaussian in output time on the uneven frame times"""
    w = np.exp(-.5 * ((J[:, None] - J[None]) / sg) ** 2) * DT[None]; w /= w.sum(1, keepdims=True); m = w @ v; return m
DT = np.gradient(J); DT = np.clip(DT, .2, 3)
if __name__ == "__main__":
    GS = np.load(WORK / "guide_S.npy", mmap_mode="r"); st = []
    ar = np.array([(GS[k] > 127).sum() * 4. for k in range(n)]); bb = np.array([[np.ptp(np.nonzero((GS[k] > 127).any(a))[0]) * 2 for a in (0, 1)] for k in range(n)], float); sz = np.exp(smooth(np.log(bb.max(1) * 1.30 / P), 4.)); cen = np.array([[np.average(np.arange(W2), weights=(GS[k] > 127).sum(0)) * 2 + .5, np.average(np.arange(H2), weights=(GS[k] > 127).sum(1)) * 2 + .5] for k in range(n)]); X = np.c_[smooth(cen, 5.), np.zeros((n, 2))]
    from shell.jerk import lk, ecc
    res = "resume" in sys.argv; old = np.load(WORK / "lock.npz") if res else None
    # start: chained steps of the stabilised raw frames give the roll; positions start at the smoothed centre of the outline
    def pre(k): A, B = [cv2.GaussianBlur(np.array(LL[q]), (0, 0), 1.2) for q in (k, k + 1)]; S = (cv2.resize(np.array(GS[k]), (OW, OH)) > 127).astype(np.uint8); ys, xs = np.nonzero(S); y0, y1, x0, x1 = max(ys.min() - 40, 0), min(ys.max() + 40, OH), max(xs.min() - 40, 0), min(xs.max() + 40, OW); w = np.s_[y0:y1, x0:x1]; c = np.float32(X[k, :2] - [x0, y0]); a, b, s = [np.ascontiguousarray(v[w]) for v in (A, B, S)]; r = lk(a, b, s * 255, c); e = ecc(a, b, cv2.dilate(s, np.ones((15, 15), np.uint8)) * 255, c, r); return [np.nanmedian([r[2], e[2]]) if np.isfinite([r[2], e[2]]).any() else 0.]
    if res: X = np.c_[old["X"], old["th"], old["ls"]]
    else:
        with Pool(4) as Q: ro = np.array(Q.map(pre, range(n - 1), chunksize=8))[:, 0]
        X[:, 2] = np.r_[0, np.cumsum(ro)]
    log = []; its = int(sys.argv[1]) if len(sys.argv) > 1 else 6; q_ = np.ones(n)
    for it in range(its):
        with Pool(4) as Q: r = Q.map(sample, [(k, X[k], sz[k]) for k in range(n)], chunksize=8)
        NN = [a for a, _ in r]; OK = [b.astype(np.float32) for _, b in r]
        def wmask(k): s = patch(np.array(GS[k]), X[k], sz[k], .5).astype(np.float32) / 255; o = cv2.distanceTransform((s < .5).astype(np.uint8), cv2.DIST_L2, 3); return np.where(s > .5, 1., .35 * np.clip(1 - o / (.12 * P), 0, 1)).astype(np.float32)
        with Pool(4) as Q: r = Q.map(align, [(k, X[k], sz[k], wmask(k)) for k in range(n)], chunksize=4)
        N = np.array([p for p, _ in r]); q_ = np.array([q for _, q in r]); d = N - X; X = X + d * (.8 if it < its - 1 else .8); X[:, 3] -= smooth(X[:, 3:4], 8.)[:, 0]; print(it, "step px p50/p95/max", np.percentile(np.hypot(d[:, 0], d[:, 1]), [50, 95, 100]).round(2), "roll", np.percentile(np.abs(d[:, 2]), [50, 95, 100]).round(2), "fit p5/p50", np.percentile(q_, [5, 50]).round(3), flush=True)
    np.savez(WORK / "lock.npz", J=J, X=X[:, :2], th=X[:, 2], ls=X[:, 3], sz=sz, q=q_, cen=cen, U=U)
    e = X[:, :2] - smooth(X[:, :2], 4.); t = X[:, 2] - smooth(X[:, 2:3], 4.)[:, 0]; h = np.hypot(*e.T); top = np.argsort(-h)[:24]; print("v1 shake found (output frame: px x,y, roll)", [(int(J[k].round()), e[k].round(1).tolist(), round(float(t[k]), 2)) for k in sorted(top)])

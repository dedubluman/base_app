"""independent test of lock.npz: for every pair of consecutive outputs the best shift and roll between the two locked pictures, by exhaustive masked correlation (no start value, no local minimum). python -m shell.lockcheck [lock file] [step]"""
import sys, json
from multiprocessing import Pool
from shell.lock import *
from shell.timemap import build as tm
LK_ = np.load(WORK / (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".npz") else "lock.npz")); POSE = np.c_[LK_["X"], LK_["th"], LK_["ls"]]; SZ = LK_["sz"]; GS = np.load(WORK / "guide_S.npy", mmap_mode="r"); u = tm()[0]; F2 = np.fft.rfft2; I2 = np.fft.irfft2; N_ = 384
def img(k, dr=0.):
    p = POSE[k].copy(); p[2] += dr; I = patch(np.array(LL[k]), p, SZ[k]).astype(np.float32); ok = (patch(np.full((OH, OW), 255, np.uint8), p, SZ[k]) > 252).astype(np.float32); return norm(I, ok, 2.2, 14.), ok
def match(A, oa, w, b, s_, R=np.arange(-4, 4.01, .5), fine=.5):
    """best (x px, y px, roll, score, score at zero) of picture b against the picture A with weights w (shell); all in the frame of the patch"""
    w = blur((w > .5).astype(np.float32), 3.) * oa; Aw = F2(A * w, (N_, N_)); W = F2(w, (N_, N_)); na = (A * A * w).sum(); get = b if callable(b) else lambda r: img(b, r)
    def score(r): B, ob = get(r); c = I2(np.conj(Aw) * F2(B, (N_, N_))); e = I2(np.conj(W) * F2(B * B, (N_, N_))); s = c / np.sqrt(np.maximum(e, .05 * na) * na); s = np.fft.fftshift(s)[N_ // 2 - 20:N_ // 2 + 21, N_ // 2 - 20:N_ // 2 + 21]; y, x = np.unravel_index(int(s.argmax()), s.shape); f = lambda m, q: 0. if not 0 < q < 40 else float(.5 * (m[0] - m[2]) / (m[0] - 2 * m[1] + m[2] - 1e-9)); return float(s.max()), x - 20 + f(s[y, x - 1:x + 2] if 0 < x < 40 else [0, 1, 0], x), y - 20 + f(s[y - 1:y + 2, x] if 0 < y < 40 else [0, 1, 0], y), float(s[20, 20])
    q = [score(r) for r in R]; i = int(np.argmax([v[0] for v in q])); R2 = R[i] + np.arange(-fine, fine + .01, .1); q2 = [score(r) for r in R2]; v = np.array([t[0] for t in q2]); i2 = int(v.argmax()); fr = 0. if not 0 < i2 < len(v) - 1 else .5 * (v[i2 - 1] - v[i2 + 1]) / (v[i2 - 1] - 2 * v[i2] + v[i2 + 1] - 1e-9); t = q2[i2]; return t[1] * s_, t[2] * s_, float(R2[i2] + .1 * fr), t[0], score(0.)[3]
def pair(j, st=1):
    cv2.setNumThreads(1); a, b = [int(np.abs(np.array(U) - u[min(q, 449)]).argmin()) for q in (j, j + st)]
    if a == b: return j, 0., 0., 0., 1., 1.
    A, oa = img(a); return (j, *match(A, oa, patch(np.array(GS[a]), POSE[a], SZ[a], .5).astype(np.float32) / 255, b, SZ[a]))
if __name__ == "__main__":
    st = int(sys.argv[-1]) if len(sys.argv) > 1 and sys.argv[-1].isdigit() else 1
    with Pool(int(os.environ.get("PROCS", 4))) as Q: R = np.array(Q.starmap(pair, [(j, st) for j in range(450 - st)], chunksize=6))
    h = np.hypot(R[:, 1], R[:, 2]); print("best shift between locked neighbours px p50/p95/max", np.percentile(h, [50, 95, 100]).round(2), "roll", np.percentile(np.abs(R[:, 3]), [50, 95, 100]).round(2)); print("over 1 px or .3 deg:", [(int(r[0]), r[1:4].round(1).tolist(), f"{r[4]:.2f}/{r[5]:.2f}") for r in R[(h > 1.) | (np.abs(R[:, 3]) > .3)]]); np.save(WORK / f"lockcheck{st}.npy", R)

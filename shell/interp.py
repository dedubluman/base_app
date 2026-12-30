"""6. frames at the exact fractional times: RIFE 4.26 between the two real graded+stabilised frames; fine detail matched to them. python -m shell.interp k n threads [check] -> work/syn/JJJ.npy"""
import sys, time
from shell.base import *
from shell.timemap import build as tm
def real(i): return f16(np.load(WORK / f"grd{TAG}/{i:04d}.npy"))
def bands(y): b = [y, blur(y, .7), blur(y, 1.4), blur(y, 2.8)]; return [b[k] - b[k + 1] for k in range(3)]
def match_detail(x, a, b, t):
    """luma detail energy of the synthetic frame (local, sigma 20 px) raised to the time-weighted energy of its two real neighbours"""
    e = lambda q: blur(q * q, 20.); X, A, B = [bands(luma(v).astype(np.float32)) for v in (x, a, b)]; d = 0
    for p, q, r in zip(X, A, B): g = np.sqrt(((1 - t) * e(q) + t * e(r)) / (e(p) + 1e-9)); d = d + p * (np.clip(g, .9, 1.7) - 1)
    return np.clip(x + d[..., None], 0, 1)
if __name__ == "__main__":
    import torch; from shell.rife import RIFE
    k, n, th = map(int, sys.argv[1:4]); torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); R = RIFE(); (WORK / f"syn{TAG}").mkdir(exist_ok=True); u = tm()[0]
    if "check" in sys.argv:         # rebuild real frames from their neighbours at distance 1
        C = [210, 229, 250, 275, 292, 310, 330, 350, 365, 380][k::n]
        for i in C:
            a, b, c = real(i - 1), real(i + 1), real(i); x = match_detail(R.interp(a, b, .5), a, b, .5); w = np.load(WORK / f"grdw{TAG}/{i:04d}.npy")[..., 1].astype(np.float32) / 255; edge = cv2.morphologyEx((w > .5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((13, 13), np.uint8)) > 0
            q = np.abs(luma(x) - luma(c)); base = np.abs(luma((a + b) / 2) - luma(c)); print(i, "MAE all", round(float(q.mean()) * 255, 2), "outline", round(float(q[edge].mean()) * 255, 2), "| plain blend outline", round(float(base[edge].mean()) * 255, 2), "worst 32px block", round(float(cv2.blur(q, (32, 32)).max()) * 255, 1), flush=True)
        raise SystemExit
    J = [j for j in range(len(u)) if u[j] != np.floor(u[j]) and not (WORK / f"syn{TAG}/{j:03d}.npy").exists()][k::n]; t0 = time.time()
    for c, j in enumerate(J):
        i = int(np.floor(u[j])); t = float(u[j] - i); a, b = real(i), real(i + 1); x = match_detail(R.interp(a, b, t), a, b, t); f = WORK / f"syn{TAG}/tmp{k}.npy"; np.save(f, u16(x)); f.rename(WORK / f"syn{TAG}/{j:03d}.npy")
        if c % 20 == 0: e = (time.time() - t0) / (c + 1); print(k, j, f"{e:.1f}s each, ETA {e * (len(J) - c - 1) / 60:.0f} min", flush=True)
    print(k, "done", flush=True)

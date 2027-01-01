"""per used frame, smoothed in output time: outline shift, edge blur (rho), sharpening scale, strength of the far-shell mix. Needs work/edges.json (zcache, rho). python -m shell.plan2 -> work/plan_look.json"""
import json
from multiprocessing import Pool
from scipy.ndimage import median_filter as MF
from shell.base import *
from shell.timemap import build as tm
FIX = (84, 420)      # between these outputs the picture changes only along the outline
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
TARGET = (36.8, -6.7)      # crust of the far shell: L at least, b at least (brief: L 35-43, b -4..-7)
def crust(a):
    """median L, b of crust + rim of one frame for several shares of rock look, on every second raw pixel; the outer 14 px carry the stronger share"""
    i, s = a; cv2.setNumThreads(1); from shell import zcache as ZC, grade as GR; from shell.edgefix import fill; from shell.masks import lab, sdf; S, R, Z, al, kb, (X0, Y0, w, h) = ZC.get(i); p = int(30 * s); q = np.s_[max(Y0 - p, 0):Y0 + h + p:2, max(X0 - p, 0):X0 + w + p:2]; x = blur(den(i), .8)[q]; S, R = S[q], R[q]; d = sdf(S > .5) * 2 / s; z = np.zeros((CH, CW, 4), np.float32); z[Y0:Y0 + h, X0:X0 + w] = np.stack([Z[k] for k in ZC.ZK], -1); z = z[q]; K, Rb = kb[0], kb[1] / 2
    if K > .02: ab = np.clip(z[..., 0], 0, 1); n_ = lambda v: blur(x * v[..., None], Rb) / np.maximum(blur(v, Rb), 1e-4)[..., None]; iF, iB = [v.astype(np.float32) for v in ((ab > .97) & (d > 1), (ab < .03) & (d > 1))]; x = np.clip(x - ab[..., None] * (n_(iF) - n_(iB)) * (ss(.02, .2, blur(iF, Rb)) * ss(.02, .2, blur(iB, Rb)) * ss(.02, .4, K))[..., None], 0, 1).astype(np.float32)      # bowl light smeared over the crust, as in grade2.layers
    A = lab(x); m, _ = GR.load_look(); c = z[..., 3:] * GR.apply(A, m["crust"], "lum") + z[..., 2:3] * GR.apply(A, m["rim"], "lum"); c /= np.maximum(z[..., 2:3] + z[..., 3:], 1e-3); k = GR.apply(A, m["rock"], "scene"); rg = (d < -8) & (d > -26); sc = np.where(R[..., None] > .5, k, GR.apply(A, m["bed"], "scene")).astype(np.float32); k[..., 0] = fill(sc, rg, 7. * s)[..., 0]; q = (z[..., 2] + z[..., 3] > .8) & (d > 3); e = ss(14, 0, d); dbw = -sdf(z[..., 0] + z[..., 1] > .5) * 2 / s; e = e * (.35 + .65 * ss(1, 9, dbw)); out = []
    for v in (.35, .45, .55): t = np.clip(v + (.8 - v) * e, 0, 1)[..., None]; y = c * (1 - t) + k * t; out += [float(v_) for v_ in np.median(y[q], 0)[[0, 2]]] if q.sum() > 50 else [np.nan] * 2
    return out
def build():
    U = [int(i) for i in used()]; J = np.interp(U, tm()[0], np.arange(450.)); DT = np.clip(np.gradient(J), .2, 3); E = {int(k): v for k, v in json.loads((WORK / "edges.json").read_text()).items()}; f = lambda n: np.array([np.nan if E[i][n] is None else E[i][n] for i in U], float)
    def sm(v, s): w = np.exp(-.5 * ((J[:, None] - J[None]) / s) ** 2) * DT[None]; w /= w.sum(1, keepdims=True); return w @ v
    off = f("off"); ok = np.isfinite(off); off = np.interp(J, J[ok], off[ok]); off = np.clip(sm(MF(off, 7, mode="nearest"), 2.5), 0, 2.5); wd = sm(MF(f("w"), 5, mode="nearest"), 4.)
    # rho: edge blur read off the raw outline (rho.py); sharpening: 1 on sharp frames, 0 on smeared ones (K of masks.smear: fine against coarse gradients along the worst direction)
    rr = f("rho_raw"); ok = np.isfinite(rr); rho = np.clip(sm(np.interp(J, J[ok], rr[ok]), 1.), 1.2, 2.5); hold = ss(FIX[0] - 18, FIX[0], J) * (1 - ss(FIX[1], FIX[1] + 10, J)); sharp = sm(1 - ss(.1, .7, f("K")), 1.5); sharp = sharp + (1 - sharp) * hold
    far = 1 - ss(240, 450, wd); inside = far * (1 - ss(FIX[0] - 4, FIX[0], J) * (1 - ss(FIX[1], FIX[1] + 14, J)))
    # share of rock look and lift that bring the crust of the far shell into the target range
    M = np.load(WORK / "cam.npz")["M"]; k = np.flatnonzero(inside > 0); MX, LF = np.full(len(U), .35), np.zeros(len(U))
    with Pool(4) as P: C = np.array(P.map(crust, [(U[a], float(np.hypot(*M[U[a]][:, 0]))) for a in k], chunksize=4))
    for a, c in zip(k, C):
        if not np.isfinite(c).all(): MX[a] = LF[a] = np.nan; continue
        MX[a] = np.interp(TARGET[1], c[1::2], (.35, .45, .55)) if c[1] < TARGET[1] else .35; LF[a] = np.clip(TARGET[0] - np.interp(MX[a], (.35, .45, .55), c[::2]), 0, 6)
    # what the rendered frames showed (precheck.py): the estimate above is a little high where the shell fades out of the far range
    cf = WORK / "lift_cal.json"; cal = {int(k): v for k, v in json.loads(cf.read_text()).items()} if cf.exists() else {}; LF = LF + np.array([cal.get(i, 0.) for i in U])
    lip = 1 - ss(FIX[0], FIX[0] + 26, J) * (1 - ss(FIX[1], FIX[1] + 14, J))      # width of the rim kept between bowl and stone
    strip = ss(55, 78, J) * (1 - ss(226, 262, J)); own = np.where((J <= 55) | (J >= 262), 1., ss(130, 157, J) * (1 - ss(202, 226, J)))      # contact shadow around the shell (grade2.layers): strength, and how far the frame's own rock mask decides
    # contact shadow of a few L right outside the outline where the rendered frames were brighter there than on both sides (ringcal.py); reaches two frames to either side, then smooth
    cf = WORK / "ring_cal.json"; cal = {int(k): v for k, v in json.loads(cf.read_text()).items()} if cf.exists() else {}; dim = np.array([cal.get(i, 0.) for i in U]); dim = sm(np.array([dim[np.abs(J - j) <= 2.6].max() for j in J]), 1.5)
    fl = lambda v: np.interp(J, J[np.isfinite(v)], v[np.isfinite(v)]); q = inside > 0; first = J < FIX[0]
    for v in (MX, LF): v[:] = fl(v)
    MX, LF = [np.where(q, sum(np.where(g, sm(np.where(g, v, np.interp(J, J[g & q], v[g & q])), 3.), 0) for g in (first, ~first)), v) for v in (MX, LF)]
    return {int(i): dict(dim=round(float(dim[k]), 2), strip=round(float(strip[k]), 3), own=round(float(own[k]), 3), lip=round(float(lip[k]), 3), mix=round(float(MX[k]), 3), lift=round(float(LF[k]), 2), J=round(float(J[k]), 3), off=round(float(off[k]), 3), w=round(float(wd[k]), 1), K=E[i]["K"], rho=round(float(rho[k]), 3), sharp=round(float(sharp[k]), 3), far=round(float(far[k]), 3), inside=round(float(inside[k]), 3)) for k, i in enumerate(U)}
if __name__ == "__main__":
    P = build(); (WORK / "plan_look.json").write_text(json.dumps(P)); K_ = sorted(P); u = tm()[0]
    for n in ("off", "w", "K", "rho", "sharp", "far", "inside", "mix", "lift", "dim"): print(n, [(j, round(float(np.interp(u[j], K_, [P[i][n] for i in K_])), 2)) for j in (0, 5, 10, 15, 20, 30, 40, 45, 50, 55, 60, 66, 72, 80, 84, 100, 125, 162, 200, 250, 300, 350, 380, 390, 400, 410, 420, 425, 430, 435, 440, 445, 449)])

"""edge blur (sigma, output px) of the raw picture at the shell outline itself: L profile across the outline, averaged along it, gradient at two scales. python -m shell.rho -> adds rho_raw to work/edges.json"""
import json
from multiprocessing import Pool
from shell.base import *
from shell import zcache as ZC, cam as CM
from shell.masks import sdf
U = [int(i) for i in used()]; M = np.load(WORK / "cam.npz")["M"]; E = {int(k): v for k, v in json.loads((WORK / "edges.json").read_text()).items()}
def one(k):
    cv2.setNumThreads(1); i = U[k]; y = np.load(WORK / "stab_L.npy", mmap_mode="r")[k].astype(np.float32); S = CM.warp(ZC.get(i)[0], M[i], origin(i), cv2.INTER_LINEAR) > .5; ys, xs = np.nonzero(S); p = 50; q = np.s_[max(ys.min() - p, 0):ys.max() + p, max(xs.min() - p, 0):xs.max() + p]; y, S = y[q], S[q]; c = max(cv2.findContours(S.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(np.float32); n = len(c); w = lambda v, s: cv2.GaussianBlur(np.r_[v[-60:], v, v[:60]].astype(np.float32), (1, 0) if False else (1, int(6 * s) | 1), sigmaX=1e-6, sigmaY=s)[60:-60]
    cs = w(c, 4.); t = np.roll(cs, -3, 0) - np.roll(cs, 3, 0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6; nn = np.c_[t[:, 1], -t[:, 0]]; d = sdf(S); pr = cs + 6 * nn; sg = np.sign(np.median(d[np.clip(pr[:, 1], 0, d.shape[0] - 1).astype(int), np.clip(pr[:, 0], 0, d.shape[1] - 1).astype(int)])); nn = -nn * sg      # outwards
    r = np.arange(-14, 14.01, .5, np.float32); X = (cs[:, None, 0] + r[None] * nn[:, None, 0]).astype(np.float32); Y = (cs[:, None, 1] + r[None] * nn[:, None, 1]).astype(np.float32); P = cv2.remap(y, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); ins = (Y.min(1) > 1) & (Y.max(1) < y.shape[0] - 2) & (X.min(1) > 1) & (X.max(1) < y.shape[1] - 2)
    g = lambda s: np.gradient(cv2.GaussianBlur(P, (0, 1) if False else (int(12 * s) | 1, 1), sigmaX=2 * s, sigmaY=1e-6), axis=1) * 2; s1, s2 = 1., 3.; a, b = g(s1), g(s2); mid = np.abs(r) <= 6; b_ = np.where(mid, -b, -9); j = b_.argmax(1); I = np.arange(n); pk = b_[I, j]; aa = np.maximum.reduce([-a[I, np.clip(j + o, 0, len(r) - 1)] for o in (-2, -1, 0, 1, 2)]); ok = ins & (pk > .9) & (np.abs(r[j]) < 5.5)
    if ok.sum() < 40: return i, None, None, int(ok.sum())
    q_ = np.clip(aa[ok] / pk[ok], 1.001, s2 / s1 * .999) ** 2; s = np.sqrt(np.clip((s2 ** 2 - q_ * s1 ** 2) / (q_ - 1), 0, 100)); return i, round(float(np.median(s)), 2), [round(float(v), 2) for v in np.percentile(s, [20, 80])], round(float(ok.mean()), 2)
if __name__ == "__main__":
    with Pool(3) as P: R = P.map(one, range(len(U)), chunksize=8)
    for i, a, b, c in R: E[i]["rho_raw"] = a; E[i]["rho_pct"] = b
    (WORK / "edges.json").write_text(json.dumps(E)); from shell.timemap import build as tm; u = tm()[0]; J = np.interp(U, u, np.arange(450.)); Q = {r[0]: r for r in R}; sh = {int(k): v for k, v in json.loads((WORK / "sharp.json").read_text()).items()}
    print([(round(float(j)), i, "K", round(E[i]["K"], 2), "rho", Q[i][1], Q[i][2], "sig", sh[i]["sig"], sh[i]["sigb"]) for j, i in zip(J, U)][::9])

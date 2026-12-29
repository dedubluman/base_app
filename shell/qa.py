"""mask QA of every used frame (numbers only). python -m shell.qa [procs] -> work/qa.json; work/zone/IIII.npz caches the small masks"""
import sys, json
from multiprocessing import Pool
from shell.base import *
from shell.masks import zones, sdf, lab, load
Q = 4
def small(i):
    """1/4-size shell, bowl, luma of the stored window + centroid (source px) + ring colour checks"""
    x = den(i); z = zones(i, x); X0, Y0, w, h = z["win"]; ox, oy = origin(i); S = z["shell"]; r = lambda v: cv2.resize(v, (CW // Q, CH // Q), interpolation=cv2.INTER_AREA); b = np.zeros_like(S); b[Y0:Y0 + h, X0:X0 + w] = z["zone"]["bowl"] * z["a"]; ap = np.zeros_like(S); ap[Y0:Y0 + h, X0:X0 + w] = z["zone"]["aper"] * z["a"]
    n, lb, st, _ = cv2.connectedComponentsWithStats((z["sam"]).astype(np.uint8)); mo = cv2.moments(S); c = (mo["m10"] / mo["m00"] + ox + .5, mo["m01"] / mo["m00"] + oy + .5); s = np.s_[max(Y0 - 30, 0):Y0 + h + 30, max(X0 - 30, 0):X0 + w + 30]; L = lab(blur(x[s], 1.)); d = sdf(S[s] > .5); cr = np.zeros_like(S); cr[Y0:Y0 + h, X0:X0 + w] = z["zone"]["crust"] + z["zone"]["aper"]; k = z["a"].sum()
    nb = lambda m, sg: blur(L * m[..., None].astype(np.float32), sg) / np.maximum(blur(m.astype(np.float32), sg), 1e-3)[..., None]; B = nb((d < -9) & (d > -30), 9); F = nb(d > 5, 7); D = F - B; a = ((L - B) * D).sum(-1) / ((D * D).sum(-1) + 9.); ok = np.linalg.norm(D, axis=-1) > 6.
    blob = lambda m: (lambda t: max(t[1:, 4].max(), 0) if len(t) > 1 else 0)(cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))[2])
    out = blob(ok & (d < -2.5) & (d > -8.5) & (a > .7)); inn = blob(ok & (d > 2) & (d < 6) & (a < .15) & (np.abs(L - B).max(-1) < 3.)); Hh = (cv2.resize(luma(x), (CW // Q, CH // Q), interpolation=cv2.INTER_AREA).clip(0, 1) ** .5 * 255).astype(np.uint8)
    Lz = L[..., 0]; hi = np.percentile(Lz[d > 0], 97); t = cv2.connectedComponentsWithStats(((Lz > .62 * hi) & (d > 0)).astype(np.uint8))[2]; sharp = float(cv2.Laplacian(luma(x[s]), cv2.CV_32F).std() * 1e3)
    o = load(i); np.savez(WORK / f"zone/{i:04d}.npz", S=(r(S) * 255).astype(np.uint8), b=(r(b) * 255).astype(np.uint8), g=Hh, c=c); return i, dict(comp=round(float(st[1:, 4].max() / max(st[1:, 4].sum(), 1)), 3), area=float(S.sum()), bowl=float(b.sum()), aper=float(ap.sum()), rock=float(z["rock"].sum()), c=c, blob=float(t[1:, 4].max()), sharp=sharp, spill=int(out), miss=int(inn), w=float(np.ptp(np.nonzero((S > .5).any(0))[0])), info=[round(float(v), 2) for v in (*o["info1"], *o["info2"])])
def iou(a, b): return float((a & b).sum() / max((a | b).sum(), 1))
def pair(t):
    i, j = t; A, B = [np.load(WORK / f"zone/{k:04d}.npz") for k in (i, j)]; dis = cv2.DISOpticalFlow_create(1); f = dis.calc(A["g"], B["g"], None); h, w = A["g"].shape; gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); v = [round(iou(A[k] > 127, cv2.remap(B[k], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR) > 127), 3) for k in "Sb"]; return i, j, v
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4; (WORK / "zone").mkdir(exist_ok=True); cv2.setNumThreads(1); U = [int(i) for i in used() if (WORK / f"sam/{i:04d}.npz").exists()]; f = WORK / "qa.json"; redo = {int(p.stem) for p in (WORK / "sam_fix").glob("*.npz") if p.stat().st_mtime > f.stat().st_mtime} if f.exists() else set(); old = {} if "all" in sys.argv or not f.exists() else {int(k): v for k, v in json.loads(f.read_text()).items()}; new = [i for i in U if i not in old or i in redo]
    with Pool(n) as P:
        q = dict(old); q.update(P.imap_unordered(small, new)); prs = [(a, b) for a, b in zip(U, U[1:]) if b - a <= 3]; R = P.map(pair, prs)
    for i in U: q[i]["iou"], q[i]["biou"] = [], []
    for i, j, v in R:
        for k in (i, j): q[k]["iou"].append(v[0]); q[k]["biou"].append(v[1])
    from scipy.ndimage import gaussian_filter1d as G, median_filter as MF
    k = np.array(U); 
    for n_ in ("area", "bowl"):
        la = np.log([max(q[i][n_], 1) for i in U]); tr = G(np.interp(np.arange(495), k, MF(la, 9, mode="nearest")), 3)[k]
        for i, v in zip(U, np.exp(np.abs(la - tr)) - 1): q[i]["d" + n_] = round(float(v), 3)
    sh = np.array([q[i]["sharp"] for i in U]); rs = sh / np.interp(k, k, MF(sh, 25, mode="nearest")); br = np.array([q[i]["bowl"] / q[i]["blob"] for i in U])          # the bright area may or may not include the white ridge
    for i, a, b in zip(U, rs, br): q[i]["blur"], q[i]["ratio"] = round(float(a), 2), round(float(b), 2)
    bad = {}
    for i in U:
        v = q[i]; th = .9 if v["w"] >= 250 else .8; r = [n for n, t in (("comp", v["comp"] < .985), ("iou", bool(v["iou"]) and max(v["iou"]) < th or bool(v["iou"]) and min(v["iou"]) < th - .06), ("area", v["darea"] > (.1 if v["blur"] > .75 else .2)), ("bowl", not (.8 < v["bowl"] / v["blob"] < 1.25 or .8 < (v["bowl"] + v["aper"]) / v["blob"] < 1.25) or bool(v["biou"]) and max(v["biou"]) < th - .1), ("spill", v["spill"] > max(.0015 * v["area"], 40)), ("miss", v["miss"] > max(.0015 * v["area"], 40)))  if t]
        if r: bad[i] = r
    f.write_text(json.dumps({str(i): q[i] for i in U})); (WORK / "bad.json").write_text(json.dumps(bad)); I = [min(q[i]["iou"]) for i in U if q[i]["iou"]]; print(len(U), "frames; IoU min/median", min(I), np.median(I), "bowl IoU min", min(min(q[i]["biou"]) for i in U if q[i]["biou"]), "failed", len(bad)); print({i: (r, q[i]["iou"], q[i]["darea"], q[i]["blur"], q[i]["ratio"], q[i]["biou"], q[i]["spill"], q[i]["miss"]) for i, r in list(bad.items())[:30]})

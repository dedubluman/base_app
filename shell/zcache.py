"""final masks and zones of every used frame, stored once (uint8, source px, inside the stored window) + edge measurements: offset between outline and raw brightness edge, smear, sharpness. python -m shell.zcache [frames|all] -> work/zc/IIII.npz, work/edges.json"""
import sys, json, time
from multiprocessing import Pool
from shell.base import *
from shell.masks import zones, load, sdf
from shell import grade2 as G2, camera as K
ZK = ("bowl", "aper", "rim", "crust"); u8 = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
def one(i):
    cv2.setNumThreads(1); x = den(i); o = load(i); z = zones(i, x, o); X0, Y0, w, h = z["win"]; p = 60; ya, yb, xa, xb = max(Y0 - p, 0), min(Y0 + h + p, CH), max(X0 - p, 0), min(X0 + w + p, CW); q = np.s_[ya:yb, xa:xb]; S = z["shell"]; s = float(K.crop_height(i)) / OH; d = sdf(S[q] > .5).astype(np.float32) / s; r = z["rock"][q] / np.maximum(1 - S[q], 1e-3) > .6; off, prof = G2.edge_offset(x[q], d, r); xs = np.nonzero((S > .5).any(0))[0]
    np.savez(WORK / f"zc/t{i}.npz", win=np.array(z["win"]), a=u8(z["a"]), Z=np.stack([u8(z["zone"][k]) for k in ZK], -1), rock=u8(z["rock"]), K=z["K"], Rb=z["Rb"]); (WORK / f"zc/t{i}.npz").rename(WORK / f"zc/{i:04d}.npz"); m = S > .5; mo = cv2.moments(m.astype(np.uint8), True); ox, oy = origin(i); ys = np.nonzero(m.any(1))[0]
    return int(i), dict(off=None if not np.isfinite(off) else round(float(off), 2), prof=[None if not np.isfinite(v) else round(float(v), 2) for v in prof], K=round(float(z["K"]), 3), Rb=round(float(z["Rb"]), 2), w=round(float(np.ptp(xs)) / s, 1), area=int(m.sum()), c=[mo["m10"] / mo["m00"] + ox + .5, mo["m01"] / mo["m00"] + oy + .5], tip=int(ys[-1] + 1 + oy), top=int(ys[0] + oy), x0=int(xs[0] + ox), x1=int(xs[-1] + 1 + ox))
def get(i):
    """-> shell, rock (float, stored crop), zone dict, (K, Rb), window"""
    d = np.load(WORK / f"zc/{i:04d}.npz"); X0, Y0, w, h = [int(v) for v in d["win"]]; a = d["a"].astype(np.float32) / 255; S = np.zeros((CH, CW), np.float32); S[Y0:Y0 + h, X0:X0 + w] = a; Z = d["Z"].astype(np.float32) / 255; return S, d["rock"].astype(np.float32) / 255, {k: Z[..., j] for j, k in enumerate(ZK)}, a, (float(d["K"]), float(d["Rb"])), (X0, Y0, w, h)
if __name__ == "__main__":
    (WORK / "zc").mkdir(exist_ok=True); f = WORK / "edges.json"; E = {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}; L = [int(v) for v in sys.argv[1].split(",")] if sys.argv[1] != "all" else [int(i) for i in used()]; age = lambda i: max((WORK / f"{d}/{i:04d}.npz").stat().st_mtime for d in ("sam", "sam_fix") if (WORK / f"{d}/{i:04d}.npz").exists()); L = [i for i in L if i not in E or not (WORK / f"zc/{i:04d}.npz").exists() or (WORK / f"zc/{i:04d}.npz").stat().st_mtime < age(i) or "force" in sys.argv]; t = time.time()
    with Pool(next((int(v[1:]) for v in sys.argv[2:] if v[0] == "p"), 4)) as P:
        for c, (i, v) in enumerate(P.imap_unordered(one, L)):
            E[i] = v
            if c % 40 == 39: f.write_text(json.dumps(E)); print(c + 1, f"{time.time() - t:.0f}s", flush=True)
    f.write_text(json.dumps({k: E[k] for k in sorted(E)})); print("done", len(L), f"{time.time() - t:.0f}s")

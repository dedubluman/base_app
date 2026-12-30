"""v2: one warp with the new camera, two clean layers, far-shell mix. python -m shell.frames2 [frames|all] [procs] -> work/grd2/IIII.npy, work/grdw2/IIII.npy (rock, shell, bowl, aperture)"""
import sys, time, json
from multiprocessing import Pool
from shell.base import *
from shell import cam as CM, grade as GR, grade2 as G2, zcache as ZC
def warped(i, Mc):
    x = den(i); S, R, Zc, a, kb, (X0, Y0, w, h) = ZC.get(i); o = origin(i); L = cv2.INTER_LINEAR; p = np.clip(CM.warp(x, Mc, o), 0, 1); S = CM.warp(S, Mc, o, L); R = CM.warp(R, Mc, o, L); Z = {}
    for k, v in Zc.items(): t = np.zeros((CH, CW), np.float32); t[Y0:Y0 + h, X0:X0 + w] = v * a; Z[k] = CM.warp(t, Mc, o, L)
    s = sum(Z.values()); Z = {k: v / np.maximum(s, 1e-4) * S for k, v in Z.items()}; R = np.minimum(R, 1 - S); return p, dict(bed=(1 - S - R).clip(0, 1), rock=R, **Z), (kb[0], kb[1] / np.hypot(*Mc[:, 0]))
def cams(): return np.load(WORK / "cam2.npz")["M"]
def look(): return {int(k): v for k, v in json.loads((WORK / "plan_look.json").read_text()).items()}
def make(i, Mc, p, **over):
    x, W, kb = warped(i, Mc); m, g = GR.load_look(); p = {**p, **over}; return (x, W, kb), G2.render(x, W, m, g, np.hypot(*Mc[:, 0]), kb, p)
def one(i):
    cv2.setNumThreads(1); (x, W, kb), (y, m, r2, info) = make(i, cams()[i], look()[i]); b, ap = np.zeros_like(r2), np.zeros_like(r2); b[info["q"]] = info["Z"]["bowl"]; ap[info["q"]] = info["Z"]["aper"]; b *= m; ap *= m; np.save(WORK / f"grd2/t{i}.npy", u16(y)); (WORK / f"grd2/t{i}.npy").rename(WORK / f"grd2/{i:04d}.npy"); S = blur(m.astype(np.float32), .8); np.save(WORK / f"grdw2/{i:04d}.npy", (np.stack([np.minimum(r2, 1 - S), S, b, ap], -1).clip(0, 1) * 255 + .5).astype(np.uint8)); return i
if __name__ == "__main__":
    for d in ("grd2", "grdw2"): (WORK / d).mkdir(exist_ok=True)
    U = [int(v) for v in sys.argv[1].split(",")] if sys.argv[1] != "all" else [i for i in used() if not (WORK / f"grd2/{i:04d}.npy").exists()]; t = time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as P:
        for c, i in enumerate(P.imap_unordered(one, U)):
            if c % 60 == 0: print(c, i, f"{time.time() - t:.0f}s", flush=True)
    print("done", len(U), f"{time.time() - t:.0f}s")

"""5+4. one warp (picture + masks) to 1080x1920, then the fixed grade. python -m shell.frames [frames|all]   -> work/grd/IIII.npy, work/grdw/IIII.npy (rock, shell)"""
import sys, time
from multiprocessing import Pool
from shell.base import *
from shell import cam as CM, grade as GR
from shell.masks import zones
def warped(i, Mc):
    x = den(i); z = zones(i, x); o = origin(i); X0, Y0, w, h = z["win"]; L = cv2.INTER_LINEAR; p = np.clip(CM.warp(x, Mc, o), 0, 1); S = CM.warp(z["shell"], Mc, o, L); R = CM.warp(z["rock"], Mc, o, L); Z = {}
    for k, v in z["zone"].items(): t = np.zeros((CH, CW), np.float32); t[Y0:Y0 + h, X0:X0 + w] = v * z["a"]; Z[k] = CM.warp(t, Mc, o, L)
    s = sum(Z.values()); Z = {k: v / np.maximum(s, 1e-4) * S for k, v in Z.items()}; R = np.minimum(R, 1 - S); return p, dict(bed=(1 - S - R).clip(0, 1), rock=R, **Z), (z["K"], z["Rb"] / np.hypot(*Mc[:, 0]))
def cams(): return np.load(WORK / "cam.npz")["M"]
def one(i):
    cv2.setNumThreads(1); Mc = cams()[i]; x, W, kb = warped(i, Mc); m, g = GR.load_look(); y = GR.render(x, W, m, g, np.hypot(*Mc[:, 0]), kb); np.save(WORK / f"grd/t{i}.npy", u16(y)); (WORK / f"grd/t{i}.npy").rename(WORK / f"grd/{i:04d}.npy"); S = 1 - W["bed"] - W["rock"]; np.save(WORK / f"grdw/{i:04d}.npy", (np.stack([W["rock"], S], -1).clip(0, 1) * 255 + .5).astype(np.uint8)); return i
if __name__ == "__main__":
    for d in ("grd", "grdw"): (WORK / d).mkdir(exist_ok=True)
    U = [int(v) for v in sys.argv[1].split(",")] if sys.argv[1] != "all" else [i for i in used() if not (WORK / f"grd/{i:04d}.npy").exists()]; t = time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as P:
        for c, i in enumerate(P.imap_unordered(one, U)):
            if c % 60 == 0: print(c, i, f"{time.time() - t:.0f}s", flush=True)
    print("done", len(U), f"{time.time() - t:.0f}s")

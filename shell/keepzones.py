"""between outputs 84 and 420 only the outline may differ from version 1: bowl, aperture, rim, crust and rock of these frames go back to the SAM answers version 1 used (put on the grid of the present window), the corrected shell outline stays. python -m shell.keepzones [write] -> sam_fix/IIII.npz"""
import sys
from shell.base import *
from shell.chain import regrid
from shell.choose import V1
from shell.guide import grid2half
from shell.plan2 import FIX
from shell.timemap import build as tm
Q = ("bowl", "aper", "rim", "crust"); R_ = ("rock", "rock2", "y0")
def rd(i, fs): return next(dict(np.load(f)) for f in fs if f.exists())
def back(i):
    """-> npz contents with the inner zones of version 1, or None when nothing differs"""
    s = f"{i:04d}.npz"; o, n = rd(i, (V1 / s, WORK / "sam" / s)), rd(i, (WORK / "sam_fix" / s, WORK / "sam" / s)); same = np.array_equal(o["win"], n["win"])
    if same and all(np.array_equal(o[k], n[k]) for k in Q + R_): return None
    r = dict(n); e8 = lambda z: np.clip(np.round(z * 8), -127, 127).astype(np.int8)
    for k in R_: r[k] = o[k]
    if same: r.update({k: o[k] for k in Q + ("axis", "bc")}); return r
    for k in Q: r[k] = e8(regrid(np.clip(o[k].astype(np.float32) / 8, -8, 8), i, o["win"], n["win"]))
    T = np.r_[grid2half(i, n["win"]), [[0, 0, 1]]] @ np.linalg.inv(np.r_[grid2half(i, o["win"]), [[0, 0, 1]]]); r["bc"] = T[:2, :2] @ o["bc"] + T[:2, 2]; r["axis"] = T[:2, :2] @ o["axis"]      # old grid px -> new grid px
    new = (np.minimum(n["shell"], n["shell2"]) > 0) & (regrid(np.minimum(o["shell"], o["shell2"]).astype(np.float32) / 8, i, o["win"], n["win"]) <= 0); r["crust"] = np.where(new, np.maximum(r["crust"], n["crust"]), r["crust"]); return r      # crust the old outline had cut off
if __name__ == "__main__":
    U = [int(i) for i in used()]; J = np.interp(U, tm()[0], np.arange(450.)); L = [i for i, j in zip(U, J) if FIX[0] - .01 <= j <= FIX[1] + .01]; c = []
    for i in L:
        r = back(i)
        if r is None: continue
        c.append(i)
        if "write" in sys.argv: np.savez_compressed(WORK / f"sam_fix/t{i}.npz", **r); (WORK / f"sam_fix/t{i}.npz").rename(WORK / f"sam_fix/{i:04d}.npz")
    print(len(c), "frames back to the inner zones of version 1:", c)

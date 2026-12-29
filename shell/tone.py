"""temporal check on the graded real frames: mean Lab per region, high-passed. python -m shell.tone"""
import json; from multiprocessing import Pool; from scipy.ndimage import gaussian_filter1d as G; from shell.base import *; from shell.masks import lab
def one(i):
    cv2.setNumThreads(1); y = lab(cv2.GaussianBlur(f16(np.load(WORK / f"grd/{i:04d}.npy")), (0, 0), 1.5)[::2, ::2]); w = np.load(WORK / f"grdw/{i:04d}.npy")[::2, ::2] / 255.; S = w[..., 1] > .6; am = S & (y[..., 0] > 58); r = [y[m].mean(0).tolist() if m.sum() > 20 else [np.nan] * 3 for m in (am, S & ~am, w[..., 0] > .8, w.sum(-1) < .1)]; return i, r, float(am.sum() / max(S.sum(), 1))
if __name__ == "__main__":
    U = [i for i in used() if (WORK / f"grd/{i:04d}.npy").exists()]
    with Pool(4) as P: R = P.map(one, U)
    v = np.array([r for _, r, _ in R]); np.save(WORK / "tone.npy", v); f = np.array([a for *_, a in R])
    for k, n in enumerate(("shell bright", "shell dark", "rock", "bed")): x = v[:, k]; e = np.abs(x - G(x, 2.5, axis=0, mode="nearest")); print(n, "median", np.nanmedian(x, 0).round(1), "| residual p95", np.nanpercentile(e, 95, axis=0).round(2), "max", np.nanmax(e, 0).round(2), "at", [U[j] for j in np.nanargmax(e, 0)]); print("    every ~30th:", [tuple(int(q) for q in np.round(z)) for z in x[::30]])

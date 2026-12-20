"""Turn the reference stills + SAM masks into a compact, smooth 'look' description -> work/look.json"""
import sys, json, glob; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
W = Path("/home/user/base_app/work"); M = W / "ref_masks"
def srgb2lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def U(name, prefix, ids=None):
    ms = [cv2.imread(f, 0) > 127 for f in sorted(glob.glob(str(M / f"{name}__{prefix}__*.png"))) if ids is None or Path(f).stem.split("__")[-1] in ids]
    ms = [m for m in ms if m.sum() >= 300]; return np.any(ms, 0) if ms else None
acc = {k: [] for k in ["water_prof", "cols", "diver", "vig"]}
LP = {"L": [], "a": [], "b": [], "Y": []}
for name in ["ref1", "ref2"]:
    im = cv2.imread(str(M / f"{name}__img.png")); H, Wd = im.shape[:2]
    rgb = im[..., ::-1].astype(np.float32) / 255.; lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    Y = srgb2lin(rgb) @ np.array([.2126, .7152, .0722], np.float32)
    dv = U(name, "person"); cl = [m for m in (U(name, "stone_column"), U(name, "colpt", ["7"])) if m is not None]; cl = np.any(cl, 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); excl = cv2.dilate(dv.astype(np.uint8) | cl.astype(np.uint8), k) > 0
    # warm seabed / ruins (not blue water): b* > -4 in the lower 45% of the frame
    yy = np.arange(H)[:, None] * np.ones((1, Wd)); xx = np.arange(Wd)[None, :] * np.ones((H, 1))
    ruins = (lab[..., 2] > -3) & (yy > H * 0.55) & (lab[..., 0] > 6)
    ruins = cv2.morphologyEx(ruins.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    water = (~excl) & (~(cv2.dilate(ruins.astype(np.uint8), k) > 0)) & (lab[..., 2] < -6)
    # --- vertical profile of blue water (16 bands)
    nb = 16; prof = []
    for b in range(nb):
        mm = water & (yy >= b * H / nb) & (yy < (b + 1) * H / nb)
        prof.append([float(lab[..., c][mm].mean()) if mm.sum() > 300 else np.nan for c in range(3)] + [float(Y[mm].mean()) if mm.sum() > 300 else np.nan])
    prof = np.array(prof); LP["L"].append(prof[:, 0]); LP["a"].append(prof[:, 1]); LP["b"].append(prof[:, 2]); LP["Y"].append(prof[:, 3])
    # --- vignette: log Y = f(v) + g(r)  (alternating least squares on water pixels)
    v = (yy / H); r = np.hypot((xx - Wd / 2) / (Wd / 2), (yy - H / 2) / (H / 2)) / np.sqrt(2)
    vi = np.clip((v[water] * 16).astype(int), 0, 15); ri = np.clip((r[water] * 12).astype(int), 0, 11); ly = np.log(Y[water] + 1e-5)
    f = np.zeros(16); g = np.zeros(12)
    for _ in range(25):
        for q in range(12):
            s = ri == q
            if s.sum() > 50: g[q] = np.mean(ly[s] - f[vi[s]])
        for q in range(16):
            s = vi == q
            if s.sum() > 50: f[q] = np.mean(ly[s] - g[ri[s]])
    g -= g[:3].mean(); acc["vig"].append(g.copy())
    # --- region L CDFs + chroma(L) curves
    def region(mask, name_):
        px = lab[mask]; q = np.percentile(px[:, 0], np.linspace(0, 100, 101))
        bins = np.arange(0, 101, 5); ca, cb, cn = [], [], []
        for lo in bins[:-1]:
            s = (px[:, 0] >= lo) & (px[:, 0] < lo + 5); cn.append(int(s.sum()))
            ca.append(float(px[s, 1].mean()) if s.sum() > 30 else np.nan); cb.append(float(px[s, 2].mean()) if s.sum() > 30 else np.nan)
        return {"Lq": q.tolist(), "chroma_L_bins": bins[:-1].tolist(), "a": ca, "b": cb, "n": cn, "mean": px.mean(0).tolist(), "std": px.std(0).tolist()}
    er = lambda m: cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    acc["cols"].append(region(er(cl), "cols"))
    acc["diver"].append(region(er(dv), "diver"))
    # ray measure on the top 55%
    Lc = lab[..., 0]; hp = cv2.GaussianBlur(Lc, (0, 0), 3) - cv2.GaussianBlur(Lc, (0, 0), 60); top = water & (yy < H * .55)
    acc.setdefault("ray", []).append(float(hp[top].std()))
def merge_regions(rs):
    out = {"Lq": np.mean([r["Lq"] for r in rs], 0).tolist(), "chroma_L_bins": rs[0]["chroma_L_bins"], "mean": np.mean([r["mean"] for r in rs], 0).tolist(), "std": np.mean([r["std"] for r in rs], 0).tolist()}
    for c in ("a", "b"):
        w = np.array([r["n"] for r in rs], float); v = np.array([r[c] for r in rs], float)
        out[c] = np.where(w.sum(0) > 60, np.nansum(np.nan_to_num(v) * w, 0) / np.maximum(w.sum(0), 1), np.nan).tolist()
    return out
look = {}
for key, src in (("columns", acc["cols"]), ("diver", acc["diver"])): look[key] = merge_regions(src)
# fill / smooth chroma curves (nearest valid, extrapolate flat), light smoothing
for key in ("columns", "diver"):
    for c in ("a", "b"):
        v = np.array(look[key][c], float); ok = ~np.isnan(v); v = np.interp(np.arange(len(v)), np.nonzero(ok)[0], v[ok]); look[key][c] = gaussian_filter1d(v, 1.0, mode="nearest").tolist()
wp = {c: np.nanmean(np.array(LP[c]), 0) for c in LP}
for c in wp: 
    v = wp[c]; ok = ~np.isnan(v); wp[c] = gaussian_filter1d(np.interp(np.arange(16), np.nonzero(ok)[0], v[ok]), 1.0, mode="nearest").tolist()
look["water_profile"] = {"v": ((np.arange(16) + .5) / 16).tolist(), **wp}
g = np.mean(acc["vig"], 0); look["vignette"] = {"r": ((np.arange(12) + .5) / 12).tolist(), "log_gain": g.tolist(), "gain": np.exp(g).tolist()}
look["ray_std"] = float(np.mean(acc["ray"]))
json.dump(look, open(W / "look.json", "w"), indent=1)
print("water profile L:", np.round(wp["L"], 1).tolist()); print("a:", np.round(wp["a"], 1).tolist()); print("b:", np.round(wp["b"], 1).tolist())
print("vignette gain by r:", np.round(np.exp(g), 3).tolist(), " ray std", round(look["ray_std"], 3))
for key in ("columns", "diver"):
    print(key, "mean", np.round(look[key]["mean"], 1).tolist(), "std", np.round(look[key]["std"], 1).tolist(), "Lq(5,25,50,75,95)", [round(look[key]["Lq"][i], 1) for i in (5, 25, 50, 75, 95)])
    print("   a(L):", np.round(look[key]["a"], 1).tolist()); print("   b(L):", np.round(look[key]["b"], 1).tolist())

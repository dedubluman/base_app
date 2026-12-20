"""Measure the reference look (and the paired ungraded source stills) -> work/ref_targets.json"""
import sys, json, glob; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
W = Path("/home/user/base_app/work"); M = W / "ref_masks"

def srgb2lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def to_lab(bgr8):  # cv2 float Lab (L 0..100, a,b ~ -127..127) from 0..1 BGR
    return cv2.cvtColor(bgr8.astype(np.float32) / 255., cv2.COLOR_BGR2Lab)
def stats(lab, m):
    px = lab[m]
    if len(px) < 50: return None
    return {"n": int(len(px)), "mean": px.mean(0).round(2).tolist(), "std": px.std(0).round(2).tolist(),
            "L_pct": np.percentile(px[:, 0], [1, 5, 25, 50, 75, 95, 99]).round(2).tolist()}
def load_union(name, key_prefix, minarea=300):
    ms = [cv2.imread(f, 0) > 127 for f in sorted(glob.glob(str(M / f"{name}__{key_prefix}__*.png")))]
    ms = [m for m in ms if m.sum() >= minarea]
    return np.any(ms, 0) if ms else None

out = {}
for name in ["ref1", "ref2", "src1", "src2"]:
    im = cv2.imread(str(M / f"{name}__img.png")); H, Wd = im.shape[:2]
    lab = to_lab(im); Y = srgb2lin(im[..., ::-1].astype(np.float32) / 255.) @ np.array([.2126, .7152, .0722], np.float32)
    # masks: use the ref's masks for the pair (same framing) when the src run found nothing
    pair = name.replace("src", "ref")
    def U(prefix, ids=None):
        fs = sorted(glob.glob(str(M / f"{name}__{prefix}__*.png")))
        ms = [cv2.imread(f, 0) > 127 for f in fs if (ids is None or Path(f).stem.split("__")[-1] in ids)]
        ms = [m for m in ms if m.sum() >= 300]
        return np.any(ms, 0) if ms else None
    diver = U("person") if U("person") is not None else U("colpt", ["0"])
    cl = [m for m in (U("stone_column"), U("colpt", ["7"])) if m is not None]
    cols = np.any(cl, 0) if cl else None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    excl = np.zeros((H, Wd), np.uint8)
    for m in (diver, cols):
        if m is not None: excl |= cv2.dilate(m.astype(np.uint8), k)
    water = excl == 0
    yy = np.arange(H)[:, None] * np.ones((1, Wd)); bands = {"top": yy < H / 3, "mid": (yy >= H / 3) & (yy < 2 * H / 3), "bottom": yy >= 2 * H / 3}
    r = {"size": [Wd, H]}
    r["water"] = {b: stats(lab, water & bm) for b, bm in bands.items()}
    r["water"]["all"] = stats(lab, water)
    r["columns"] = stats(lab, cv2.erode(cols.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if cols is not None else None
    if diver is not None:
        dm = cv2.erode(diver.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        skin = dm & (lab[..., 0] > 28) & (lab[..., 1] > -4)
        r["skin"] = stats(lab, skin); r["diver_dark"] = stats(lab, dm & (lab[..., 0] <= 28)); r["diver_all"] = stats(lab, dm)
        ys, xs = np.nonzero(diver); r["diver_bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    # global luminance distribution
    r["Y_pct"] = np.percentile(Y, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]).round(5).tolist()
    r["L_pct_all"] = np.percentile(lab[..., 0], [1, 5, 25, 50, 75, 95, 99]).round(2).tolist()
    r["Y_mean_water"] = float(Y[water].mean())
    # vignette: radial profile of water luminance (normalised radius: 1 = half-diagonal from image centre)
    xx = np.arange(Wd)[None, :] * np.ones((H, 1)); rr = np.hypot((xx - Wd / 2) / (Wd / 2), (yy - H / 2) / (H / 2)) / np.sqrt(2)
    edges = np.linspace(0, 1, 11); prof = []
    for a, b in zip(edges[:-1], edges[1:]):
        mm = water & (rr >= a) & (rr < b); prof.append(float(Y[mm].mean()) if mm.sum() > 100 else None)
    r["vignette_profile_Y"] = [None if p is None else round(p, 6) for p in prof]
    cen = np.nanmean([p for p in prof[:3] if p is not None]); cor = np.nanmean([p for p in prof[-2:] if p is not None])
    r["vignette_corner_over_center"] = round(cor / cen, 4)
    r["vignette_corner_stops"] = round(float(np.log2(cor / cen)), 3)
    # god-ray strength: high-pass luminance contrast in the top half of the water
    Lc = lab[..., 0].copy(); lp = cv2.GaussianBlur(Lc, (0, 0), 60); hp = (cv2.GaussianBlur(Lc, (0, 0), 3) - lp)
    top = water & (yy < H * 0.55)
    r["ray_contrast_L_std"] = round(float(hp[top].std()), 3)
    out[name] = r
# pair relation: tone shift src -> ref on water (in stops) per band
rel = {}
for a, b in [("src1", "ref1"), ("src2", "ref2")]:
    rel[a + "->" + b] = {bd: {"dL": round(out[b]["water"][bd]["mean"][0] - out[a]["water"][bd]["mean"][0], 2),
                              "d_a": round(out[b]["water"][bd]["mean"][1] - out[a]["water"][bd]["mean"][1], 2),
                              "d_b": round(out[b]["water"][bd]["mean"][2] - out[a]["water"][bd]["mean"][2], 2)} for bd in ["top", "mid", "bottom"]}
    rel[a + "->" + b]["Y_stops_median"] = round(float(np.log2(np.median(out[b]["Y_pct"][4]) / np.median(out[a]["Y_pct"][4]))), 2)
    rel[a + "->" + b]["Y_stops_water_mean"] = round(float(np.log2(out[b]["Y_mean_water"] / out[a]["Y_mean_water"])), 2)
out["pair_shift"] = rel
# averaged target = mean of the two refs
def avg(path):
    vals = []
    for n in ["ref1", "ref2"]:
        v = out[n]
        for p in path: v = None if v is None else v.get(p)
        if v is not None: vals.append(v)
    return vals
tg = {}
for reg in ["top", "mid", "bottom", "all"]:
    v = avg(["water", reg]); tg[f"water_{reg}"] = {"mean": np.mean([x["mean"] for x in v], 0).round(2).tolist(), "std": np.mean([x["std"] for x in v], 0).round(2).tolist(), "L_pct": np.mean([x["L_pct"] for x in v], 0).round(2).tolist()}
for reg in ["columns", "skin", "diver_dark"]:
    v = avg([reg])
    if v: tg[reg] = {"mean": np.mean([x["mean"] for x in v], 0).round(2).tolist(), "std": np.mean([x["std"] for x in v], 0).round(2).tolist(), "L_pct": np.mean([x["L_pct"] for x in v], 0).round(2).tolist()}
tg["Y_pct"] = np.mean([out[n]["Y_pct"] for n in ["ref1", "ref2"]], 0).round(5).tolist()
tg["vignette_corner_stops"] = round(float(np.mean([out[n]["vignette_corner_stops"] for n in ["ref1", "ref2"]])), 3)
tg["vignette_profile_Y"] = np.nanmean(np.array([[np.nan if p is None else p for p in out[n]["vignette_profile_Y"]] for n in ["ref1", "ref2"]], float), 0).round(6).tolist()
tg["ray_contrast_L_std"] = round(float(np.mean([out[n]["ray_contrast_L_std"] for n in ["ref1", "ref2"]])), 3)
out["target"] = tg
json.dump(out, open(W / "ref_targets.json", "w"), indent=1)
print(json.dumps({"target": tg, "pair_shift": rel, "src_vignette_stops": [out[n]["vignette_corner_stops"] for n in ["src1", "src2"]], "src_ray": [out[n]["ray_contrast_L_std"] for n in ["src1", "src2"]]}, indent=0)[:3500])

"""Calibration on the two paired moments (source frames 50 ~ REF_2 flex, 100 ~ REF_1 descending)."""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
import grade as G
from grade import *
import mask_refine as MR
PAIRS = [(50, "ref2"), (100, "ref1")]
meta = json.load(open(W / "interp_meta.json")); fj = np.array([m[1] + m[3] for m in meta])
def jfor(k): return int(np.argmin(np.abs(fj - k)))
def dev_masks():
    P = json.load(open(W / "plan.json")); cx, cy = map(np.array, P["centre"]); (W / "masks_final").mkdir(exist_ok=True)
    for k, _ in PAIRS:
        j = jfor(k); i = int(round(k / 3) * 3); fs = list(W.glob(f"maskA/diver_*_{i:04d}.npy"))
        m = np.unpackbits(np.load(fs[0]))[:882 * 1008].reshape(882, 1008).astype(np.uint8); m = cv2.resize(m, (3840, 3360), interpolation=cv2.INTER_NEAREST)
        s = np.float32([[1, 0, 540 - cx[k]], [0, 1, 960 - cy[k]]]); M = cv2.warpAffine(m, s, (OW, OH), flags=cv2.INTER_NEAREST) > 0
        a, M2, _ = MR.refine_one(j, M); a = cv2.GaussianBlur(a, (0, 0), 1.2); cv2.imwrite(str(MD / f"{j:04d}_d.png"), np.clip(a * 255 + .5, 0, 255).astype(np.uint8))
        MR.cols([j]); print("[dev] masks for k", k, "-> output frame", j, "fj", fj[j])
def derive_curves():
    CP = json.load(open(W / "clip_params.json")) if (W / "clip_params.json").exists() else None
    if CP is None: CP = G.clip_params([jfor(k) for k in (50, 100)]); json.dump(CP, open(W / "clip_params.json", "w"))
    pool = {"diver": [], "columns": []}
    for k, _ in PAIRS:
        j = jfor(k); ad, ac = masks(j); Ld = prep(frame_i(j), ad, ac, CP)
        pool["diver"].append(Ld[ad > 0.5]); pool["columns"].append(Ld[ac > 0.5])
    out = {}
    for name, smin, smax in (("diver", 0.6, 1.8), ("columns", 0.8, 3.2)):
        px = np.concatenate(pool[name]); qs = np.percentile(px, np.linspace(0, 100, 101)) + 1e-3 * np.arange(101); qr = np.array(LOOK[name]["Lq"])
        slopes = np.clip(np.diff(qr) / np.diff(qs), smin, smax); g = np.zeros(101); g[50] = qr[50]
        for i in range(50, 100): g[i + 1] = g[i] + slopes[i] * (qs[i + 1] - qs[i])
        for i in range(49, -1, -1): g[i] = g[i + 1] - slopes[i] * (qs[i + 1] - qs[i])
        xs = np.concatenate([[qs[0] - 60], qs, [qs[-1] + 60]]); ys = np.concatenate([[g[0] - 60 * 1.0], g, [g[-1] + 60 * 1.0]])
        out[name] = {"x": xs.tolist(), "y": np.maximum(ys, 0.5).tolist(), "src_q": [round(float(v), 1) for v in qs[[5, 25, 50, 75, 95]]], "mapped_mean": float(np.mean(np.interp(px, xs, ys)))}
        print(f"[curves] {name}: n={len(px)} src L pct(5,25,50,75,95) {out[name]['src_q']} -> mapped mean {out[name]['mapped_mean']:.1f} (target {LOOK[name]['mean'][0]:.1f})")
    json.dump(out, open(W / "curves.json", "w"))
def dev_stat(j):
    Ld = np.load(CACHE / f"L_{j:04d}.npy").astype(np.float32); ad, ac = masks(j); aw = np.clip(1 - ad - ac, 0, 1)
    base = nconv(Ld, aw, 110.0); row = (base * aw).sum(1) / (aw.sum(1) + 1e-3); bv = np.linspace(0.06, 0.94, 8)
    wb = np.array([row[np.abs((np.arange(OH) + .5) / OH - b) < 0.06].mean() for b in bv], np.float32)
    big = lambda x: np.full(1000, x, np.float32)
    return {"band_v": bv.tolist(), "water_base_smooth": np.tile(wb, (1000, 1)), "Vbar_col": big((ac * V).sum() / max(ac.sum(), 1)), "Vbar_dv": big((ad * V).sum() / max(ad.sum(), 1))}
TG = json.load(open(W / "ref_targets.json"))["target"]
ART = {"water_top": (-1.0, 0, 0), "water_mid": (-2.3, 0, 0), "water_bottom": (-4.4, 0, 0), "columns": (1.3, 2.4, 6.0), "skin": (-2.5, 2.9, 0.3)}   # art-directed offsets of the revision pass vs the measured reference
def targets(art=True):
    t = targets_ref()
    if art:
        for k, (dl, da, db) in ART.items(): t[k] = [float(t[k][0] + dl), float(t[k][1] + da), float(t[k][2] + db)]
    return t
def targets_ref():
    L, a, b = np.array(WP["L"]), np.array(WP["a"]), np.minimum(np.array(WP["b"]), -10.0); t = {}
    for nm, sl in (("water_top", slice(0, 5)), ("water_mid", slice(5, 11)), ("water_bottom", slice(11, 16))): t[nm] = [float(L[sl].mean()), float(a[sl].mean()), float(b[sl].mean())]
    t["columns"] = TG["columns"]["mean"]; t["skin"] = TG["skin"]["mean"]; return t
def measure(u8, ad, ac, Ld=None, ps=None):
    lab = cv2.cvtColor(u8[..., ::-1].astype(np.float32) / 255., cv2.COLOR_BGR2Lab) if False else cv2.cvtColor(u8.astype(np.float32) / 255., cv2.COLOR_RGB2Lab)
    aw = 1 - np.maximum(cv2.dilate(ad, np.ones((9, 9), np.uint8)), cv2.dilate(ac, np.ones((9, 9), np.uint8)))
    v = (np.arange(OH)[:, None] + .5) / OH * np.ones((1, OW)); r = {}
    for nm, lo, hi in (("water_top", 0, 1 / 3), ("water_mid", 1 / 3, 2 / 3), ("water_bottom", 2 / 3, 1)):
        m = (aw > 0.98) & (v >= lo) & (v < hi); r[nm] = lab[m].mean(0).tolist()
    Lc = lab[..., 0]; hp = cv2.GaussianBlur(Lc, (0, 0), 3) - cv2.GaussianBlur(Lc, (0, 0), 60); top = (aw > 0.98) & (v < .22); r["ray"] = float(hp[top].std())
    m = ac > 0.6; r["columns"] = lab[m].mean(0).tolist() if m.sum() > 100 else None
    m = (((ad if ps is None else ps) > 0.7) & (Ld > 48)) if Ld is not None else ((ad > 0.7) & (lab[..., 0] > 28) & (lab[..., 1] > -4))      # skin = bright skin in the SOURCE (no selection bias from the grade)
    r["skin"] = lab[m].mean(0).tolist() if m.sum() > 100 else None
    return r
def dE(a, b): return float(np.linalg.norm(np.array(a) - np.array(b)))
def evaluate(save_panel=False, it=0):
    CP = json.load(open(W / "clip_params.json")); tg = targets(); allr = {}
    for k, ref in PAIRS:
        j = jfor(k); im = frame_i(j); ad, ac = masks(j); Ld = prep(im, ad, ac, CP); np.save(CACHE / f"L_{j:04d}.npy", Ld.astype(np.float16)); As = G._LAST_A.copy()
        st = dev_stat(j); PA = G.load_alphas(j) if G.USE_PARTS else None
        out, aw = G.grade_frame(Ld, ad, ac, j, {**st, "Vbar_col": st["Vbar_col"], "Vbar_dv": st["Vbar_dv"]}, As, PA); out = G.sharpen(out, ad, ac, PA); u8 = G.finish(out, j)
        cv2.imwrite(str(W / f"dev_{k}.png"), u8[..., ::-1]); allr[k] = measure(u8, ad, ac, Ld, PA[0] if PA is not None else None)
    print(f"[eval it{it}] region          Lab(mean over the 2 frames)         target                 dE76")
    sums = {}; RT = {50: 0.59 * 1.35, 100: 1.09 * 1.35}      # (+35 %: god rays brought back) ref hp-std of L in the clean top 22% of water (diver/columns excluded)
    ray = float(np.mean([allr[k]["ray"] / RT[k] for k in allr])); sums["_ray"] = ray
    print("   god-ray hp-std (top 22% water) graded/ref:", {k: (round(allr[k]["ray"], 2), RT[k]) for k in allr}, f"ratio {ray:.2f}")
    for nm in tg:
        ms = [allr[k][nm] for k in allr if allr[k][nm] is not None]; m = np.mean(ms, 0); sums[nm] = m
        print(f"   {nm:13s} {np.round(m,1).tolist()}  {np.round(tg[nm],1).tolist()}   {dE(m, tg[nm]):.1f}")
    return sums, tg
def fit_trims(iters=3):
    for it in range(iters):
        sums, tg = evaluate(it=it); P = {}
        if (W / "grade_params.json").exists(): P = json.load(open(W / "grade_params.json"))
        cur = lambda k, d: P.get(k, d)
        tw = list(cur("trim_water_L", [0, 0, 0]));
        for i, nm in enumerate(("water_top", "water_mid", "water_bottom")): tw[i] += 0.9 * (tg[nm][0] - sums[nm][0])
        P["trim_water_L"] = tw
        P["g_mid"] = float(np.clip(cur("g_mid", G.PRM["g_mid"]) * (1 + 0.9 * (1.0 / max(sums["_ray"], 0.2) - 1)), 0.3, 5.0))
        P["trim_water_a"] = cur("trim_water_a", 0.0) + 0.9 * np.mean([tg[n][1] - sums[n][1] for n in ("water_top", "water_mid", "water_bottom")])
        P["trim_water_b"] = cur("trim_water_b", 0.0) + 0.9 * np.mean([tg[n][2] - sums[n][2] for n in ("water_top", "water_mid", "water_bottom")])
        for nm, key in (("columns", "trim_col"), ("skin", "trim_dv")):
            if sums.get(nm) is not None:
                t = list(cur(key, [0, 0, 0])); 
                for c in range(3): t[c] += 0.9 * (tg[nm][c] - sums[nm][c])
                P[key] = t
        json.dump(P, open(W / "grade_params.json", "w")); G.PRM.update(P)
    evaluate(it=iters)
if __name__ == "__main__":
    {"masks": dev_masks, "curves": derive_curves, "eval": evaluate, "fit": fit_trims}[sys.argv[1]]()

"""Pass-3 numeric acceptance tests on 12 frames (measured on the pre-grain float render).  usage: qa3.py [frames] | qa3.py series (flicker+cadence on frames_G3)"""
import sys, os, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
os.environ["USE_PARTS"] = "1"
import grade3 as H
from scipy.ndimage import distance_transform_edt
from skimage.color import deltaE_ciede2000
G = H.G; W = H.W
FR = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 and sys.argv[1] != "series" else [11, 53, 100, 150, 192, 230, 260, 281, 304, 330, 363, 390]
REF_COL = np.array([17.2, 1.1, 8.0]); REF_W = {"top": np.array([18.0, -5.2, -13.4]), "mid": np.array([11.9, -4.0, -11.9]), "bottom": np.array([10.1, -4.3, -10.0])}
def de00(a, b): return float(deltaE00(a, b))
def deltaE00(a, b): return float(deltaE_ciede2000(np.array(a, np.float64).reshape(1, 1, 3), np.array(b, np.float64).reshape(1, 1, 3))[0, 0])
def Cstar(lab): return np.hypot(lab[..., 1], lab[..., 2])
def nc(x, m, s): return cv2.GaussianBlur(x * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-4)

def rings(a, lab, other, label):
    hard = a > 0.5
    if hard.sum() < 3000: return None
    do = distance_transform_edt(~hard); di = distance_transform_edt(hard); ok = other < 0.02
    L, C = lab[..., 0], Cstar(lab); r = {}
    on = (do >= 1) & (do <= 3) & ok; of = (do >= 8) & (do <= 12) & ok; inn = (di >= 1) & (di <= 3); inf = (di >= 6) & (di <= 10)
    if on.sum() > 200 and of.sum() > 200: r["out"] = (float(L[on].mean() - L[of].mean()), float(C[on].mean() - C[of].mean()))
    if inn.sum() > 200 and inf.sum() > 200: r["in"] = (float(L[inn].mean() - L[inf].mean()), float(C[inn].mean() - C[inf].mean()))
    return r

R = {"halo_d_out": [], "halo_c_out": [], "halo_d_in": [], "halo_c_in": [], "col_lab": [], "tex": [], "spill": [], "hairp5": [], "maxL": [], "paint": [], "water": {"top": [], "mid": [], "bottom": []}}
for j in FR:
    srgb = H.render(j); lab = G.rgb2lab(srgb); ad, ac = H.masks3(j); PA = H.parts3(j); src = G.rgb2lab(G.frame_i(j))
    rd = rings(ad, lab, ac, "d"); rc = rings(ac, lab, ad, "c")
    for nm, r in (("d", rd), ("c", rc)):
        if r:
            for k in ("out", "in"):
                if k in r: R[f"halo_{nm}_{k}"].append((j,) + r[k])
    mc = ac > 0.6
    if mc.sum() > 3000: R["col_lab"].append((j, lab[mc].mean(0)))
    # column texture
    inner = cv2.erode((ac > 0.98).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(np.float32)
    if inner.sum() > 4000:
        hg = lab[..., 0] - nc(lab[..., 0], np.ones_like(inner), 2.0); hs = src[..., 0] - nc(src[..., 0], np.ones_like(inner), 2.0); m = inner > 0
        R["tex"].append((j, float(np.corrcoef(hg[m], hs[m])[0, 1]), float(hg[m].std() / max(hs[m].std(), 1e-6))))
    # ambient spill in the skin
    ms = (PA[0] > 0.7) & (ad > 0.95)
    if ms.sum() > 3000:
        L = lab[..., 0][ms]; b = lab[..., 2][ms]; o = np.argsort(L); n = len(o); R["spill"].append((j, float(b[o[:int(.3 * n)]].mean() - b[o[-int(.3 * n):]].mean())))
    mh = ((PA[1] + PA[2]) > 0.7)
    if mh.sum() > 300: R["hairp5"].append((j, float(np.percentile(lab[..., 0][mh], 5))))
    mx = {}
    for nm, k in (("lens", 2), ("fins", 4), ("shorts", 3)):
        m = PA[k] > 0.5
        if m.sum() > 100: mx[nm] = (float(lab[..., 0][m].max()), float(np.percentile(lab[..., 0][m], 99.9)))
    R["maxL"].append((j, mx))
    # painterly: 8x8 blocks fully inside skin+shorts
    mm = ((PA[0] + PA[3]) > 0.9) & (ad > 0.98); Lc = lab[..., 0]
    bl = []
    for y in range(0, H.OH - 8, 8):
        for x in range(0, H.OW - 8, 8):
            if mm[y:y + 8, x:x + 8].all(): bl.append(Lc[y:y + 8, x:x + 8].std())
    if bl: R["paint"].append((j, float((np.array(bl) < 0.6).mean()), len(bl)))
    aw = 1 - np.maximum(cv2.dilate(ad, np.ones((9, 9), np.uint8)), cv2.dilate(ac, np.ones((9, 9), np.uint8))); v = np.arange(H.OH)[:, None] * np.ones((1, H.OW)) / H.OH
    for nm, lo, hi in (("top", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("bottom", 2 / 3, 1.01)):
        m = (aw > 0.98) & (v >= lo) & (v < hi); R["water"][nm].append(lab[m].mean(0))
    print("[qa3] frame", j, "done", flush=True)

def worst(lst, i): return max(abs(x[i]) for x in lst) if lst else float("nan")
rows = []
def row(name, ok, val): rows.append((name, "PASS" if ok else "FAIL", val)); print(f"{name:34s} {'PASS' if ok else 'FAIL'}  {val}")
print("\n==== PASS-3 ACCEPTANCE (12 frames: %s) ====" % FR)
for nm in ("d", "c"):
    o = R[f"halo_{nm}_out"]; i = R[f"halo_{nm}_in"]
    row(f"1 halo OUT {'diver' if nm=='d' else 'column'} |dL|<2 |dC|<3", worst(o, 1) < 2.0 and worst(o, 2) < 3.0, f"max|dL| {worst(o,1):.2f}  max|dC| {worst(o,2):.2f}  (n={len(o)})")
    print("   per-frame OUT (j,dL,dC):", [(a, round(b, 2), round(c, 2)) for a, b, c in o])
    row(f"1 rim IN  {'diver' if nm=='d' else 'column'} |dL|<3 |dC|<4*", worst(i, 1) < 3.0 and worst(i, 2) < 4.0, f"max|dL| {worst(i,1):.2f}  max|dC| {worst(i,2):.2f}  (n={len(i)})")
cl = np.mean([v for _, v in R["col_lab"]], 0) if R["col_lab"] else None
if cl is not None:
    row("2 column dE00<6, C*<=ref+5", deltaE00(cl, REF_COL) < 6 and np.hypot(cl[1], cl[2]) <= np.hypot(REF_COL[1], REF_COL[2]) + 5, f"Lab {np.round(cl,1).tolist()} vs {REF_COL.tolist()}  dE00 {deltaE00(cl, REF_COL):.2f}  C* {np.hypot(cl[1], cl[2]):.1f} (ref {np.hypot(REF_COL[1], REF_COL[2]):.1f})")
tx = R["tex"]; row("3 column texture corr>0.6, energy .8-1.4", bool(tx) and min(t[1] for t in tx) > 0.6 and all(0.8 <= t[2] <= 1.4 for t in tx), f"corr min {min(t[1] for t in tx):.2f} mean {np.mean([t[1] for t in tx]):.2f}; energy ratio min {min(t[2] for t in tx):.2f} max {max(t[2] for t in tx):.2f} (n={len(tx)})" if tx else "no column frames")
sp = R["spill"]; row("4 skin spill (dark30-bright30 b*) <= -5", max(s[1] for s in sp) <= -5, f"worst {max(s[1] for s in sp):.1f}  mean {np.mean([s[1] for s in sp]):.1f}")
hp = R["hairp5"]; mxl = [max(v[1] for v in m.values()) for _, m in R["maxL"] if m]; mxa = [max(v[0] for v in m.values()) for _, m in R["maxL"] if m]
row("5 hair/mask p5 L>=4; max L<=88", min(h[1] for h in hp) >= 4 and max(mxl) <= 88, f"p5 L min {min(h[1] for h in hp):.1f} mean {np.mean([h[1] for h in hp]):.1f}; lens/logo/drawstring p99.9 max {max(mxl):.1f} (abs max {max(mxa):.1f})")
pt = R["paint"]; row("6 painterly: flat 8x8 blocks <15%", max(p[1] for p in pt) < 0.15, f"worst {100*max(p[1] for p in pt):.1f}%  mean {100*np.mean([p[1] for p in pt]):.1f}% (blocks/frame ~{int(np.mean([p[2] for p in pt]))})")
wd = {k: np.mean(v, 0) for k, v in R["water"].items()}; wde = {k: deltaE00(wd[k], REF_W[k]) for k in wd}
row("8 water vs ref dE00<6 per band", max(wde.values()) < 6, " ".join(f"{k}: Lab {np.round(wd[k],1).tolist()} dE00 {wde[k]:.1f}" for k in wd))
json.dump([(a, b, c) for a, b, c in rows], open(W / "qa3_result.json", "w"))

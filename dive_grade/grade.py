"""Cinematic underwater grade, working domain 1080x1920, float32.
   prep : WB + dehaze + S-curve -> cached L* (and clip statistics)
   run  : region mapping (water field / column & diver curves), clarity, vignette, sharpen, grain, 8-bit PNG"""
import sys, json, os, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
cv2.setNumThreads(os.cpu_count())
W = Path("/home/user/base_app/work"); OW, OH = 1080, 1920
LOOK = json.load(open(W / "look.json")); MD = W / "masks_final"; CACHE = W / "grade_cache"; CACHE.mkdir(exist_ok=True)
PRM = {"wb_pow": 0.55, "wb_max": 4.0, "omega": 0.55, "t0": 0.30, "dehaze_diver": 0.4, "scurve": 0.22,
       "k_base": 1.0, "g_mid": 2.6, "g_hi": 0.9, "core": 0.28, "ray_top_boost": 0.8,
       "clar_dv": 0.30, "dv_sh0": 58.0, "dv_sh1": 0.55, "dv_smooth": 0.85, "dv_gf_eps": 0.02, "clar_col": 0.6, "tex_col": 0.25, "col_smooth": 0.9, "col_gf_eps": 0.02, "clar_water": 0.04, "sharp_dv": 0.35, "sharp_col": 0.45,
       "grain": 1.5, "vig_strength": 1.0, "vig_v0": -0.08, "vig_u0": 0.0,
       "trim_water_L": [0, 0, 0], "trim_water_a": 0.0, "trim_water_b": 0.0, "trim_col": [0, 0, 0], "trim_dv": [0, 0, 0], "col_warm": 1.0, "dv_L_gain": 1.0}
if (W / "grade_params.json").exists(): PRM.update(json.load(open(W / "grade_params.json")))
def s2l(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
def l2s(x): x = np.clip(x, 0, None); return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)
def rgb2lab(rgb): return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
def lab2rgb(lab): return cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
def L2Y(L): L = np.asarray(L, np.float32); return np.where(L > 8, ((L + 16) / 116) ** 3, L / 903.3).astype(np.float32)
def Y2L(Y): Y = np.clip(Y, 1e-6, None); return np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y).astype(np.float32)
def gb(x, s): return cv2.GaussianBlur(x, (0, 0), s)
def blur_big(x, s):
    f = int(max(1, s // 6))
    if f == 1: return gb(x, s)
    sm = cv2.resize(x, (OW // f, OH // f), interpolation=cv2.INTER_AREA); return cv2.resize(gb(sm, s / f), (OW, OH), interpolation=cv2.INTER_CUBIC)
def nconv(x, m, s): return blur_big(x * m, s) / (blur_big(m, s) + 1e-4)
def frame_i(j): return cv2.imread(str(W / f"frames_I/{j:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.
def masks(j):
    d = cv2.imread(str(MD / f"{j:04d}_d.png"), 0).astype(np.float32) / 255; c = cv2.imread(str(MD / f"{j:04d}_c.png"), 0).astype(np.float32) / 255
    return d, np.minimum(c, 1 - d)

# ------------------------------------------------------------------ prep (steps 1-3)
def clip_params(sample=range(0, 400, 40)):
    ms = []
    for j in sample:
        im = frame_i(j); ad, ac = masks(j); w = (1 - cv2.dilate(np.maximum(ad, ac), np.ones((31, 31), np.uint8))) > 0.5
        ms.append(s2l(im)[w].mean(0))
    m = np.median(ms, 0); Ym = float(np.exp(np.log(m).mean()))
    g = np.clip((Ym / m) ** PRM["wb_pow"], 0.25, PRM["wb_max"]); g = g / g[1]
    A = m * g
    return {"wb": g.tolist(), "A": A.tolist(), "water_lin_mean": m.tolist()}
def prep(im, ad, ac, CP):
    g, A = np.array(CP["wb"], np.float32), np.array(CP["A"], np.float32)
    lin = s2l(im) * g
    ratio = np.minimum(lin[..., 1] / A[1], lin[..., 2] / A[2]); dc = cv2.erode(ratio, np.ones((15, 15), np.uint8))
    t = 1 - PRM["omega"] * dc
    t = cv2.ximgproc.guidedFilter(np.ascontiguousarray(np.sqrt(np.clip(lin.mean(2), 0, 1))), t.astype(np.float32), 40, 1e-3)
    t = np.clip(t, PRM["t0"], 1.0)
    J = (lin - A) / t[..., None] + A
    s = 1 - (1 - PRM["dehaze_diver"]) * np.clip(gb(ad, 4), 0, 1)                    # weaker dehaze on the diver
    J = np.clip(lin + (J - lin) * s[..., None], 0, 4)
    L = rgb2lab(l2s(np.clip(J, 0, 1)))[..., 0] / 100
    a = PRM["scurve"]; L = L - a * np.sin(2 * np.pi * L) / (2 * np.pi)              # filmic S-curve (deepens shadows, keeps highlights)
    return (L * 100).astype(np.float32)
def run_prep(js=None):
    CP = json.load(open(W / "clip_params.json")) if (W / "clip_params.json").exists() else None
    if CP is None: CP = clip_params(); json.dump(CP, open(W / "clip_params.json", "w")); print("[prep] clip params", CP, flush=True)
    n = len(list(MD.glob("*_d.png"))); t0 = time.time(); st = {}
    for j in (js if js is not None else range(n)):
        im = frame_i(j); ad, ac = masks(j); L = prep(im, ad, ac, CP); np.save(CACHE / f"L_{j:04d}.npy", L.astype(np.float16))
        if j % 50 == 0: print("[prep]", j, f"{time.time()-t0:.0f}s", flush=True)

# ------------------------------------------------------------------ fixed fields
yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32); VV = ((yy + .5) / OH)[:, :1]
def vignette_field():
    u = (xx / OW * 2 - 1) - PRM["vig_u0"]; v = (yy / OH * 2 - 1) - PRM["vig_v0"]; r = np.hypot(u, v) / np.sqrt(2)
    lg = np.interp(r, LOOK["vignette"]["r"], LOOK["vignette"]["log_gain"]) * PRM["vig_strength"]
    return np.exp(lg - np.interp(0.0, LOOK["vignette"]["r"], LOOK["vignette"]["log_gain"]) * PRM["vig_strength"]).astype(np.float32)
V = vignette_field(); Vbar_rows = V.mean(1, keepdims=True)
WP = LOOK["water_profile"]
def water_target():
    L = np.interp(VV, WP["v"], WP["L"]); a = np.interp(VV, WP["v"], WP["a"]); b = np.minimum(np.interp(VV, WP["v"], WP["b"]), -10.0)
    return L.astype(np.float32), a.astype(np.float32), b.astype(np.float32)
TL, TA, TB = water_target()

def lut(region, key, L): return np.interp(L, np.array(LOOK[region]["chroma_L_bins"]) + 2.5, LOOK[region][key]).astype(np.float32)
def curve_apply(name, L):
    C = json.load(open(W / "curves.json"))[name]; return np.interp(L, C["x"], C["y"]).astype(np.float32)

def core(x, tau): return np.sign(x) * np.maximum(np.abs(x) - tau, 0)
def smoothstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def decon(Ld, a, other):
    """edge decontamination: partially covered pixels take the luminance of the nearest interior pixels (colour bleed from inside),
       so no water luminance is pushed through the diver/column curve (no halo); the feathered alpha does the blending."""
    inner = (a > 0.9).astype(np.float32)
    if inner.sum() < 200: return Ld
    fill = nconv(Ld, inner, 3.0); ok = blur_big(inner, 3.0) > 0.02
    return np.where((a < 0.9) & ok, fill, Ld).astype(np.float32)
def grade_frame(Ld, ad, ac, j, STAT):
    aw = np.clip(1 - ad - ac, 0, 1)
    Ld_raw = Ld
    awh = (aw > 0.95).astype(np.float32); Ld = np.where(awh > 0, Ld_raw, nconv(Ld_raw, awh, 7.0)).astype(np.float32)   # water branch sees water only
    Ld_dv = decon(Ld_raw, ad, ac); Ld_col = decon(Ld_raw, ac, ad)
    gsrc = np.ascontiguousarray(Ld_dv / 100, np.float32)                                              # edge-preserving smoothing of the (compression-posterised) skin before tone expansion
    gsc = np.ascontiguousarray(Ld_col / 100, np.float32)                                              # same for the hazy column (codec blocks would otherwise be amplified)
    Ld_col = Ld_col + PRM["col_smooth"] * (cv2.ximgproc.guidedFilter(gsc, gsc, 6, PRM["col_gf_eps"] ** 2) * 100 - Ld_col)
    Ld_dv = Ld_dv + PRM["dv_smooth"] * (cv2.ximgproc.guidedFilter(gsrc, gsrc, 4, PRM["dv_gf_eps"] ** 2) * 100 - Ld_dv)
    # ---------------- water: target gradient (L,a,b by height) + physical-exposure-scaled source structure
    base = nconv(Ld, aw, 110.0); bm = np.interp(VV, STAT["band_v"], STAT["water_base_smooth"][j])       # temporally-smoothed band mean of source
    mid = nconv(Ld, aw, 7.0) - base; hi = Ld - nconv(Ld, aw, 7.0)
    Lt = TL + PRM["trim_water_L"][0] * 0 + np.interp(VV, [0, .5, 1], PRM["trim_water_L"]).astype(np.float32)
    Yt = L2Y(Lt) / Vbar_rows; Lw0 = Y2L(Yt)
    comp = np.clip(Lw0 / np.maximum(base, 8.0), 0.05, 1.0)                                            # exposure compression (L* units, physical)
    rays = np.where(mid > 0, mid, 0.6 * mid) * (1 + PRM["ray_top_boost"] * (1 - smoothstep(0.08, 0.8, VV)))
    Lw = Lw0 + PRM["k_base"] * comp * (base - bm) + PRM["g_mid"] * comp * rays + PRM["g_hi"] * comp * core(hi, PRM["core"])
    aW = TA + PRM["trim_water_a"]; bW = TB + PRM["trim_water_b"]
    # ---------------- columns: fixed source->reference L curve, chroma(L) colourisation (warm), clarity first
    Lc = Ld_col + PRM["clar_col"] * (Ld_col - nconv(Ld_col, np.maximum(ac, 1e-3), 22.0)) + PRM["tex_col"] * (Ld_col - nconv(Ld_col, np.maximum(ac, 1e-3), 2.5)) * 0.5
    Lcm = curve_apply("columns", Lc) + PRM["trim_col"][0]
    Lcm = Y2L(L2Y(Lcm) / STAT["Vbar_col"][j])
    aC = lut("columns", "a", Lcm) * PRM["col_warm"] + PRM["trim_col"][1]; bC = lut("columns", "b", Lcm) * PRM["col_warm"] + PRM["trim_col"][2]
    # ---------------- diver
    Ldv = Ld_dv + PRM["clar_dv"] * (Ld_dv - nconv(Ld_dv, np.maximum(ad, 1e-3), 12.0))
    Ldm = curve_apply("diver", Ldv) * PRM["dv_L_gain"]
    Ldm = np.where(Ldm > PRM["dv_sh0"], PRM["dv_sh0"] + (Ldm - PRM["dv_sh0"]) * PRM["dv_sh1"], Ldm) + PRM["trim_dv"][0]    # highlight shoulder: no blown skin
    Ldm = Y2L(L2Y(Ldm) / STAT["Vbar_dv"][j])
    aD = lut("diver", "a", Ldm) + PRM["trim_dv"][1]; bD = lut("diver", "b", Ldm) + PRM["trim_dv"][2]
    Lf = aw * Lw + ac * Lcm + ad * Ldm; af = aw * aW + ac * aC + ad * aD; bf = aw * bW + ac * bC + ad * bD
    # final clarity (L only, mask-weighted)
    wcl = 0.30 * ad + 0.45 * ac + PRM["clar_water"] * aw
    Lf = Lf + wcl * (Lf - blur_big(Lf, 26.0))
    Lf = np.clip(Lf, 1.0, 100)
    rgb = lab2rgb(np.stack([Lf, af, bf], -1))
    # vignette in linear light
    lin = s2l(rgb) * V[..., None]
    out = l2s(lin)
    return out, aw
def sharpen(out, ad, ac):
    Y = out @ np.array([.2126, .7152, .0722], np.float32); d = Y - gb(Y, 1.1)
    w = PRM["sharp_dv"] * ad + PRM["sharp_col"] * ac; add = np.clip(d * w * 1.0, -0.05, 0.05)           # halo limiter
    return np.clip(out + add[..., None], 0, 1)
def finish(out, j):
    rng = np.random.default_rng(1234 + j)
    g = gb(rng.standard_normal((OH, OW)).astype(np.float32), 0.6); g /= g.std()
    Yl = out @ np.array([.2126, .7152, .0722], np.float32)
    amp = PRM["grain"] / 255. * (0.65 + 0.35 * np.clip(Yl * 6, 0, 1))                                      # luminance-only grain, a touch lighter in deep shadows
    out = out + (g * amp)[..., None]
    dith = (rng.random((OH, OW, 1), dtype=np.float32) + rng.random((OH, OW, 1), dtype=np.float32) - 1.0)    # TPDF dither
    return np.clip(np.floor(out * 255 + 0.5 + dith * 0.9), 0, 255).astype(np.uint8)

def stats_all(n):
    """temporally-smoothed statistics from cached L* + final masks (computed once, not per frame)"""
    bv = np.linspace(0.06, 0.94, 8); wb = np.zeros((n, 8), np.float32); vc = np.zeros(n, np.float32); vd = np.zeros(n, np.float32)
    for j in range(n):
        Ld = np.load(CACHE / f"L_{j:04d}.npy").astype(np.float32); ad, ac = masks(j); aw = np.clip(1 - ad - ac, 0, 1)
        base = nconv(Ld, aw, 110.0); row = (base * aw).sum(1) / (aw.sum(1) + 1e-3)       # row-wise water base mean
        rows_ok = aw.sum(1) > 40
        for b in range(8):
            sel = (np.abs((np.arange(OH) + .5) / OH - bv[b]) < 0.06) & rows_ok; wb[j, b] = row[sel].mean() if sel.any() else np.nan
        vc[j] = (ac * V).sum() / ac.sum() if ac.sum() > 300 else np.nan; vd[j] = (ad * V).sum() / ad.sum() if ad.sum() > 300 else np.nan
    for b in range(8):
        col = wb[:, b]; ok = ~np.isnan(col); wb[:, b] = np.interp(np.arange(n), np.nonzero(ok)[0], col[ok]) if ok.any() else 50
    wbs = gaussian_filter1d(wb, 25, axis=0, mode="nearest")
    def sm(x, dflt):
        ok = ~np.isnan(x); x = np.interp(np.arange(n), np.nonzero(ok)[0], x[ok]) if ok.any() else np.full(n, dflt); return gaussian_filter1d(x, 15, mode="nearest").astype(np.float32)
    return {"band_v": bv.tolist(), "water_base_smooth": wbs, "Vbar_col": sm(vc, 0.7), "Vbar_dv": sm(vd, 0.9)}
def run(js=None, outdir="frames_G"):
    n = len(list(MD.glob("*_d.png"))); (W / outdir).mkdir(exist_ok=True); STAT = stats_all(n); t0 = time.time()
    for j in (js if js is not None else range(n)):
        Ld = np.load(CACHE / f"L_{j:04d}.npy").astype(np.float32); ad, ac = masks(j)
        out, aw = grade_frame(Ld, ad, ac, j, STAT); out = sharpen(out, ad, ac); u8 = finish(out, j)
        cv2.imwrite(str(W / outdir / f"{j:04d}.png"), u8[..., ::-1])
        if j % 25 == 0: print("[grade]", j, f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "prep": run_prep([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)
    elif sys.argv[1] == "run": run([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)

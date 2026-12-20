"""Cinematic underwater grade, working domain 1080x1920, float32.
   prep : WB + dehaze + S-curve -> cached L* (and clip statistics)
   run  : region mapping (water field / column & diver curves), clarity, vignette, sharpen, grain, 8-bit PNG"""
import sys, json, os, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
cv2.setNumThreads(os.cpu_count())
W = Path("/home/user/base_app/work"); OW, OH = 1080, 1920
LOOK = json.load(open(W / "look.json")); MD = W / os.environ.get("MASKS_DIR", "masks_final2"); CACHE = W / "grade_cache"; CACHE.mkdir(exist_ok=True)
PRM = {"wb_pow": 0.55, "wb_max": 4.0, "omega": 0.55, "t0": 0.30, "dehaze_diver": 0.4, "scurve": 0.22,
       "k_base": 1.0, "g_mid": 2.6, "g_hi": 0.9, "core": 0.28, "ray_top_boost": 0.8,
       "clar_dv": 0.45, "dv_sh0": 62.0, "dv_sh1": 0.7, "dv_smooth": 0.15, "dv_gf_eps": 0.02, "clar_col": 0.6, "tex_col": 0.25, "col_smooth": 0.9, "col_gf_eps": 0.02, "clar_water": 0.04, "sharp_dv": 0.35, "sharp_col": 0.45,
       "grain": 1.8, "vig_strength": 1.4, "vig_floor": 0.0016, "depth_gain": 1.3, "g_ray": 6.0, "kappa_dv": 0.55, "kappa_col": 0.6, "dv_fall": 0.10, "dv_relight_max": 14.0, "dv_shadow_detail": 0.6, "dv_lift": 7.0, "dv_sh2": 72.0, "dv_G0": 38.0, "dv_Gs": 1.5, "col_G0": 14.0, "col_Gs": 1.0, "stone_amp": 0.30, "col_top": 0.9, "wrap_dv": 0.6, "a_mod": 0.9, "wrap_col": 1.0, "vig_v0": -0.08, "vig_u0": 0.0,
       "op_skin": 1.0, "sk_lift": 9.0, "op_hair": 0.75, "op_mask": 0.85, "op_shorts": 0.8, "op_fins": 0.75, "op_watch": 0.9, "hair_lift": 3.2, "hair_detail": 0.9, "mask_knee": 44.0, "mask_comp": 0.35, "sh_deepen": 3.0, "sh_folds": 1.1, "ds_cap": 68.0, "fin_sheen": 6.0, "sharp_fin": 0.5, "wrap_fin_cut": 0.8, "watch_cap": 60.0,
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
def nconv_ms(x, m, fallback, sigs=(16.0, 48.0, 140.0), thr=0.03):
    """multi-scale normalised convolution: finest scale with enough support wins (no collapse to 0 where the mask support is far away)"""
    out = np.zeros_like(x); rem = np.ones_like(x)
    for s in sigs:
        den = blur_big(m, s); cf = np.clip(den / thr, 0, 1); out += rem * cf * (blur_big(x * m, s) / np.maximum(den, 1e-6)); rem = rem * (1 - cf)
    return out + rem * fallback
USE_PARTS = os.environ.get("USE_PARTS", "1") == "1"
FD = os.environ.get("FRAMES_DIR", "frames_I")
def frame_i(j): return cv2.imread(str(W / f"{FD}/{j:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.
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
    labJ = rgb2lab(l2s(np.clip(J, 0, 1))); global _LAST_A; _LAST_A = cv2.GaussianBlur(labJ[..., 1], (0, 0), 2.0).astype(np.float32)
    L = labJ[..., 0] / 100
    a = PRM["scurve"]; L = L - a * np.sin(2 * np.pi * L) / (2 * np.pi)              # filmic S-curve (deepens shadows, keeps highlights)
    return (L * 100).astype(np.float32)
def run_prep(js=None):
    CP = json.load(open(W / "clip_params.json")) if (W / "clip_params.json").exists() else None
    if CP is None: CP = clip_params(); json.dump(CP, open(W / "clip_params.json", "w")); print("[prep] clip params", CP, flush=True)
    n = len(list(MD.glob("*_d.png"))); t0 = time.time(); st = {}
    for j in (js if js is not None else range(n)):
        im = frame_i(j); ad, ac = masks(j); L = prep(im, ad, ac, CP); np.save(CACHE / f"L_{j:04d}.npy", L.astype(np.float16)); np.save(CACHE / f"A_{j:04d}.npy", _LAST_A.astype(np.float16))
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

def decon(Ld, a, other, thr=0.97, sig=3.0):
    """edge decontamination: partially covered pixels take the luminance of the nearest interior pixels (bleed from inside),
       so no water luminance is pushed through the diver/column curve (no halo); the feathered alpha does the blending."""
    inner = (a > thr).astype(np.float32)
    if inner.sum() < 200: return Ld
    fill = nconv(Ld, inner, sig); ok = blur_big(inner, sig) > 0.02
    return np.where((a < thr) & ok, fill, Ld).astype(np.float32)

# ---- hand-built chroma tables (L* -> a, b).  SK/CO = subject specific, GL = shared global split-tone (teal shadows -> warm highlights)
LTAB = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], np.float32)
SK_A = np.array([-2, 0, 4, 9, 13, 15, 15, 13, 9, 5, 3], np.float32);       SK_B = np.array([-6, -2, 6, 14, 19, 22, 22, 20, 15, 9, 6], np.float32)
GL_A = np.array([-3, -2, -1, 1, 3, 5, 6, 6, 5, 3, 2], np.float32);         GL_B = np.array([-10, -8, -4, 0, 5, 9, 12, 13, 12, 9, 6], np.float32)
CO_A = np.array([-2, 0, 4, 8, 9, 9, 8, 6, 4, 2, 1], np.float32);           CO_B = np.array([-6, 4, 18, 31, 37, 38, 35, 28, 20, 12, 6], np.float32)
def tab(L, T): return np.interp(L, LTAB, T).astype(np.float32)

def fbm_stone(seed=7):
    rng = np.random.default_rng(seed); out = np.zeros((OH, OW), np.float32)
    for sx, sy, w in ((1.0, 1.4, 1.0), (2.0, 3.0, 0.9), (4.0, 7.0, 0.8), (9.0, 16.0, 0.7), (22.0, 30.0, 0.5)):
        n = rng.standard_normal((OH, OW)).astype(np.float32); n = cv2.GaussianBlur(n, (0, 0), sigmaX=sx, sigmaY=sy); out += w * n / n.std()
    return (out / out.std()).astype(np.float32)
STONE = fbm_stone()
COLT = json.load(open(W / "col_track.json")); COLD = np.array(COLT["D"]); _meta = json.load(open(W / "interp_meta.json")); FJ = np.array([m[1] + m[3] for m in _meta])
def stone_field(j):
    f = FJ[j]; idx = np.arange(len(COLD)); dx, dy = np.interp(f, idx, COLD[:, 0]), np.interp(f, idx, COLD[:, 1])
    return cv2.warpAffine(STONE, np.float32([[1, 0, dx], [0, 1, dy]]), (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

PART_ORDER = ["skin", "hair", "mask", "shorts", "fins", "watch"]
def load_alphas(j):
    f = W / "parts" / f"{j:04d}.npz"
    if not f.exists(): return None
    z = np.load(f); x0, y0, x1, y1 = z["box"]; a = np.zeros((6, OH, OW), np.float32); a[:, y0:y1, x0:x1] = z["a"].astype(np.float32) / 255.
    return a
def part_grade(Ldm, aD, bD, Ld_dv, PA, ad):
    """subject-part corrections on top of the shared global + diver grade: each part is a full-strength candidate (L,a,b), blended at partial opacity by its soft alpha"""
    p = {k: PA[i] for i, k in enumerate(PART_ORDER)}
    L, a, b = Ldm.copy(), aD.copy(), bD.copy()
    def put(k, Lk, ak, bk):
        w = PRM["op_" + k] * p[k]; L[...] += w * (Lk - Ldm); a[...] += w * (ak - aD); b[...] += w * (bk - bD)
    gA, gB = tab(Ldm, GL_A), tab(Ldm, GL_B); one = lambda x: np.maximum(x, 1e-3)
    # skin: shadow toe lifted a little (no crushed brown blocks under the arms / legs), chroma untouched (teal ambient in the deepest shadows, warm above)
    put("skin", Ldm + PRM["sk_lift"] * (1 - smoothstep(12, 46, Ldm)), aD, bD)
    # hair: deep but detailed blacks (toe lifted slightly, strand texture kept), teal-neutral
    h = p["hair"]
    Lh = Ldm + PRM["hair_lift"] * (1 - smoothstep(3, 20, Ldm)) + PRM["hair_detail"] * (Ld_dv - nconv(Ld_dv, one(h), 2.2)) * (1 - smoothstep(30, 50, Ldm))
    put("hair", np.maximum(Lh, 5.5), 0.5 * gA, 0.9 * gB)
    # dive mask: shape preserved, lens highlights compressed (no white glow), cool glass tint
    m = p["mask"]; kn = PRM["mask_knee"]
    Lm = Ldm + 0.3 * (Ld_dv - nconv(Ld_dv, one(m), 3.0)); Lm = np.where(Lm > kn, kn + (Lm - kn) * PRM["mask_comp"], Lm)
    gl = smoothstep(kn - 10, kn + 6, Ldm)
    put("mask", Lm, 0.4 * aD + (1 - gl) * 0.0 - 1.2 * gl, 0.5 * bD - 5.0 * gl)
    # shorts: rich black, visible folds (local contrast), drawstring off-white and not blown
    s_ = p["shorts"]
    Ls = Ldm - PRM["sh_deepen"] * (1 - smoothstep(8, 30, Ldm)) + PRM["sh_folds"] * (Ld_dv - nconv(Ld_dv, one(s_), 7.0)) + 0.5 * (Ld_dv - nconv(Ld_dv, one(s_), 2.0))
    ds = s_ * smoothstep(9, 20, Ld_dv - nconv(Ld_dv, one(s_), 14.0)); ds = gb(ds, 1.0)
    cap = PRM["ds_cap"]; Ls = np.where(ds > 0, Ls - ds * np.maximum(Ls - cap, 0) * 0.8, Ls)
    as_, bs_ = (0.6 * gA) * (1 - 0.7 * ds), (0.8 * gB) * (1 - 0.7 * ds) + 2.0 * ds
    put("shorts", np.maximum(Ls, 3.5), as_, bs_)
    # fins: dark, subtle blue-ambient sheen on the lit blade face, crisp edges
    f = p["fins"]
    rel = np.clip(Ld_dv - nconv(Ld_dv, one(f), 10.0), 0, 10) / 10.0; sheen = gb(rel, 1.5) * smoothstep(10, 26, Ldm + 4)
    ys = np.nonzero(f.max(1) > 0.3)[0]
    ty = np.clip((np.arange(OH)[:, None] - ys.min()) / max(ys.max() - ys.min(), 1), 0, 1) if len(ys) > 10 else np.ones((OH, 1), np.float32)
    Lf = Ldm + PRM["fin_sheen"] * sheen * (1 - 0.5 * ty) + 0.5 * (Ld_dv - nconv(Ld_dv, one(f), 1.6))
    put("fins", np.maximum(Lf, 4.0), gA - 1.0 - 2.0 * sheen, gB - 2.0 - 9.0 * sheen)
    # wristwatch: neutral, only the highlights clamped
    w_ = p["watch"]; cp = PRM["watch_cap"]
    put("watch", np.where(Ldm > cp, cp + (Ldm - cp) * 0.3, Ldm), 0.15 * aD, 0.15 * bD)
    return L, a, b

def diver_relight(Ld, ad, ads=None):
    """top-lit light falloff on the diver: raise skin that is darker than the torso trend (legs) to a gentle falloff."""
    ads = ad if ads is None else ads; skin = ads * smoothstep(40, 50, Ld)
    rs = gaussian_filter1d(skin.sum(1), 30); ys = np.nonzero(ad.max(1) > 0.5)[0]
    if len(ys) < 50 or rs.max() < 60: return Ld
    y0, y1 = ys.min(), ys.max(); P = gaussian_filter1d((Ld * skin).sum(1), 30) / (rs + 1e-3)
    ok = rs > 0.25 * rs.max(); okr = np.nonzero(ok)[0]; okr = okr[(okr >= y0) & (okr <= y1)]
    if len(okr) < 30: return Ld
    top = np.median(P[okr[:max(int(len(okr) * 0.5), 10)]]); ty = np.clip((np.arange(OH) - y0) / max(y1 - y0, 1), 0, 1)
    T = top * (1 - PRM["dv_fall"] * ty); sh = np.clip(T - P, 0, PRM["dv_relight_max"]); sh[~ok] = np.nan
    last = okr.max(); sh = np.interp(np.arange(OH), np.nonzero(~np.isnan(sh))[0], sh[~np.isnan(sh)]); sh[np.arange(OH) > last] *= np.clip(1 - (np.arange(OH)[np.arange(OH) > last] - last) / 120.0, 0, 1)
    return (Ld + ads * smoothstep(34, 46, Ld) * sh[:, None]).astype(np.float32)

def grade_frame(Ld, ad, ac, j, STAT, Asrc=None, PA=None):
    aw = np.clip(1 - ad - ac, 0, 1)
    Ld_raw = Ld
    awh = (aw > 0.95).astype(np.float32); Ld = np.where(awh > 0, Ld_raw, nconv(Ld_raw, awh, 7.0)).astype(np.float32)   # water branch sees water only
    near = (cv2.dilate(np.maximum(ad, ac), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) > 0.02).astype(np.float32)   # no halo structure within ~22 px of a subject
    far = ((awh > 0) & (near < 0.5)).astype(np.float32); nearw = gb(near, 6.0)
    Ld_dv = decon(Ld_raw, ad, ac, 0.95, 3.0); Ld_col = decon(Ld_raw, ac, ad, 0.985, 6.0)
    gsrc = np.ascontiguousarray(Ld_dv / 100, np.float32); gsc = np.ascontiguousarray(Ld_col / 100, np.float32)
    Ld_col = Ld_col + PRM["col_smooth"] * (cv2.ximgproc.guidedFilter(gsc, gsc, 6, PRM["col_gf_eps"] ** 2) * 100 - Ld_col)
    Ld_dv = Ld_dv + PRM["dv_smooth"] * (cv2.ximgproc.guidedFilter(gsrc, gsrc, 4, PRM["dv_gf_eps"] ** 2) * 100 - Ld_dv)
    # ---------------- water: target gradient (L,a,b by height) + physical-exposure-scaled source structure
    base = nconv(Ld, aw, 110.0); bm = np.interp(VV, STAT["band_v"], STAT["water_base_smooth"][j])       # temporally-smoothed band mean of source
    mid = nconv(Ld, aw, 7.0) - base; hi = Ld - nconv(Ld, aw, 7.0)
    Lt = TL + np.interp(VV, [0, .5, 1], PRM["trim_water_L"]).astype(np.float32)
    Yt = L2Y(Lt) * 2.0 ** (-PRM["depth_gain"] * smoothstep(0.25, 1.0, VV)) / Vbar_rows; Lw0 = Y2L(Yt)    # depth: stronger vertical gradient, near-black bottom
    comp = np.clip(Lw0 / np.maximum(base, 8.0), 0.05, 1.0)                                            # exposure compression (L* units, physical)
    topf = 1 - smoothstep(0.08, 0.8, VV)
    rays = np.where(mid > 0, mid, 0.6 * mid) * (1 + PRM["ray_top_boost"] * topf)
    r2 = np.maximum(nconv(Ld, aw, 12.0) - nconv(Ld, aw, 70.0), 0) * (1 - smoothstep(0.04, 0.8, VV))      # luminance-keyed god-ray beams (source animation kept)
    Lw = Lw0 + PRM["k_base"] * comp * (base - bm) + PRM["g_mid"] * comp * rays + PRM["g_ray"] * comp * r2 + PRM["g_hi"] * comp * core(hi, PRM["core"])
    if far.sum() > 1000: Lw = Lw + nearw * (nconv_ms(Lw, far, Lw) - Lw)                                       # smooth continuation of the final water level into the subject surround
    aW = TA + PRM["trim_water_a"]; bW = TB + PRM["trim_water_b"]
    # ---------------- columns: shared global tone (G) + subject-specific stone grade (S) at kappa_col, golden ochre, top-lit, stone texture
    Lc = Ld_col + PRM["clar_col"] * (Ld_col - nconv(Ld_col, np.maximum(ac, 1e-3), 22.0)) + PRM["tex_col"] * (Ld_col - nconv(Ld_col, np.maximum(ac, 1e-3), 2.5)) * 0.5
    ys = np.nonzero(ac.max(1) > 0.3)[0]
    if len(ys) > 20:
        y0, y1 = ys.min(), ys.max(); tcol = np.clip((np.arange(OH)[:, None] - y0) / max(y1 - y0, 600), 0, 1)
    else: tcol = np.ones((OH, 1), np.float32)
    LS = curve_apply("columns", Lc); LG = PRM["col_G0"] + PRM["col_Gs"] * (Lc - 42.0)
    Lcm = LG + PRM["kappa_col"] * (LS - LG) + PRM["trim_col"][0]
    st = stone_field(j); Y = L2Y(Lcm) * np.clip(1 + PRM["stone_amp"] * st, 0.45, 1.8) * (1 + PRM["col_top"] * (1 - tcol) ** 1.5)    # stone texture + top-lit falloff (multiplicative)
    Lcm = Y2L(Y / STAT["Vbar_col"][j])
    gA, gB = tab(Lcm, GL_A), tab(Lcm, GL_B)
    aC = gA + PRM["kappa_col"] * (tab(Lcm, CO_A) - gA) * PRM["col_warm"] + PRM["trim_col"][1]; bC = gB + PRM["kappa_col"] * (tab(Lcm, CO_B) - gB) * PRM["col_warm"] + PRM["trim_col"][2]
    # ---------------- diver: relight (top-lit, legs), shared global tone (G) + subject S at kappa_dv, split-tone chroma, no crushed blacks
    ads = PA[0] if PA is not None else ad
    Ld_dv = diver_relight(Ld_dv, ad, ads)
    Ldv = Ld_dv + PRM["clar_dv"] * (Ld_dv - nconv(Ld_dv, np.maximum(ad, 1e-3), 12.0))
    Ldv = Ldv + PRM["dv_shadow_detail"] * (Ld_dv - nconv(Ld_dv, np.maximum(ad, 1e-3), 4.0)) * (1 - smoothstep(24, 46, Ld_dv))   # hair / mask / fin detail in the shadows
    LSd = curve_apply("diver", Ldv) * PRM["dv_L_gain"]; LGd = PRM["dv_G0"] + PRM["dv_Gs"] * (Ldv - 50.0)
    Ldm = LGd + PRM["kappa_dv"] * (LSd - LGd) + PRM["trim_dv"][0]
    Ldm = Ldm + PRM["dv_lift"] * (1 - smoothstep(4, 24, Ldm))                                              # lift the blacks (no crushed blob)
    Ldm = np.where(Ldm > PRM["dv_sh0"], PRM["dv_sh0"] + (Ldm - PRM["dv_sh0"]) * PRM["dv_sh1"], Ldm)           # highlight shoulder
    Ldm = np.where(Ldm > PRM["dv_sh2"], PRM["dv_sh2"] + (Ldm - PRM["dv_sh2"]) * 0.35, Ldm)                     # mask-lens glints do not glow white
    Ldm = Y2L(L2Y(Ldm) / STAT["Vbar_dv"][j])
    skinw = np.maximum(ads * smoothstep(14, 30, Ldm), 1e-3); Lloc = nconv(Ldm, skinw, 28.0); Lcc = 0.4 * Ldm + 0.6 * Lloc         # chroma keyed on the local skin level -> torso/calves consistent
    gA, gB = tab(Lcc, GL_A), tab(Lcc, GL_B)
    aD = gA + PRM["kappa_dv"] * (tab(Lcc, SK_A) - gA); bD = gB + PRM["kappa_dv"] * (tab(Lcc, SK_B) - gB)
    wsh = 1 - smoothstep(6, 26, Ldm); aD = (1 - wsh) * aD + wsh * tab(Ldm, GL_A); bD = (1 - wsh) * bD + wsh * tab(Ldm, GL_B)    # deep shadows keep the teal ambient
    if Asrc is not None and PRM["a_mod"] > 0:
        sk0 = np.maximum(ads * smoothstep(40, 50, Ld_raw), 1e-3); am = np.clip(Asrc - nconv(Asrc, sk0, 40.0), -6, 6)
        aD = aD + PRM["a_mod"] * am * smoothstep(20, 36, Ldm)                                                  # real skin-hue variation (restored red) around the smooth chroma
    aD = aD + PRM["trim_dv"][1] * (1 - wsh); bD = bD + PRM["trim_dv"][2] * (1 - wsh)          # chroma trim never touches the teal shadows
    if PA is not None: Ldm, aD, bD = part_grade(Ldm, aD, bD, Ld_dv, PA, ad)
    Lf = aw * Lw + ac * Lcm + ad * Ldm; af = aw * aW + ac * aC + ad * aD; bf = aw * bW + ac * bC + ad * bD
    # final clarity (L only, mask-weighted)
    wcl = 0.25 * ad + 0.35 * ac + PRM["clar_water"] * aw
    Lf = Lf + wcl * (Lf - blur_big(Lf, 26.0))
    Lf = np.clip(Lf, 1.0, 100)
    rgb = lab2rgb(np.stack([Lf, af, bf], -1))
    lin = s2l(rgb)
    # light wrap: the ambient water colour spills a little onto the subject edges (soft integration, no cut-out edge)
    Aw = np.stack([nconv(lin[..., c], (aw > 0.9).astype(np.float32), 7.0) for c in range(3)], -1)
    edge_d = ad * (1 - smoothstep(0.6, 0.97, gb(ad, 3.0))) * ((1 - PRM["wrap_fin_cut"] * PA[4]) if PA is not None else 1.0); edge_c = ac * (1 - smoothstep(0.55, 0.97, gb(ac, 6.0)))
    lin = lin + (PRM["wrap_dv"] * edge_d + PRM["wrap_col"] * edge_c)[..., None] * Aw
    lin = lin * V[..., None] + PRM["vig_floor"] * (1 - V)[..., None]                                       # vignette in linear light with a soft toe (no clipped corners)
    out = l2s(lin)
    return out, aw
def sharpen(out, ad, ac, PA=None):
    Y = out @ np.array([.2126, .7152, .0722], np.float32); d = Y - gb(Y, 1.1)
    inner = smoothstep(0.75, 0.98, ad)                                                                           # no sharpening on the partial-alpha edge pixels (no bright edge line vs water)
    w = PRM["sharp_dv"] * ad * inner + PRM["sharp_col"] * ac + (PRM["sharp_fin"] * PA[4] * inner if PA is not None else 0); add = np.clip(d * w * 1.0, -0.05, 0.05)           # halo limiter
    return np.clip(out + add[..., None], 0, 1)
def finish(out, j):
    rng = np.random.default_rng(1234 + j)
    g = gb(rng.standard_normal((OH, OW)).astype(np.float32), 0.6); g /= g.std()
    Yl = out @ np.array([.2126, .7152, .0722], np.float32)
    amp = PRM["grain"] / 255.                                                                               # uniform luminance grain: subjects and water share one texture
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
        fa = CACHE / f"A_{j:04d}.npy"; As = np.load(fa).astype(np.float32) if fa.exists() else None
        PA = load_alphas(j) if USE_PARTS else None
        out, aw = grade_frame(Ld, ad, ac, j, STAT, As, PA); out = sharpen(out, ad, ac, PA); u8 = finish(out, j)
        cv2.imwrite(str(W / outdir / f"{j:04d}.png"), u8[..., ::-1])
        if j % 25 == 0: print("[grade]", j, f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "prep": run_prep([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)
    elif sys.argv[1] == "run": run([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)

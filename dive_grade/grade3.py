"""PASS 3 grade.  Architecture:  ONE global base transform (WB/3x3 matrix in linear light -> per-frame flat-field exposure -> filmic tone curve on luminance
-> scene light field (depth falloff x vignette, same for every pixel) -> global split-tone in Lab)  +  small, hard-limited local touches per region
(|dL|<=8, hue<=12deg, chroma +-30 %, opacity <=50 % skin/column, <=35 % others)  +  matting-style layered linear-light composite (edge decontamination,
3-6 px light wrap)  +  ONE final unsharp pass over the full frame  +  uniform grain/dither (finish) as the very last step.
usage: grade3.py prep | fit | dev j,j | run [j,j] | qa"""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
os.environ.setdefault("USE_PARTS", "1")
import grade as G
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
OW, OH = 1080, 1920; W = G.W; C3 = W / "grade3_cache"; C3.mkdir(exist_ok=True); MD3 = W / "masks_final3"
LUMW = np.array([.2126, .7152, .0722], np.float32); CP = json.load(open(W / "clip_params.json")); GWB = np.array(CP["wb"], np.float32)
W0 = float((np.array(CP["A"], np.float32) * LUMW).sum())                    # luminance of the (white-balanced) mean water -> flat-field target
ss = G.smoothstep; nconv = G.nconv; gb = G.gb
VV = ((np.arange(OH) + .5) / OH).astype(np.float32); UU = ((np.arange(OW) + .5) / OW).astype(np.float32)
XK = np.array([-10, -5, -4, -3.5, -3, -2.7, -2.4, -2.15, -1.9, -1.6, -1.2, -0.8, -0.4, 0, 1.5], np.float32); LK = np.array([0, 8, 20, 29, 42, 60, 100], np.float32)
DEF = {"kr": 1.0, "kb": 1.0, "kap": 0.3, "Moff": [0.0] * 6, "YK": (3.2 * (XK - np.log2(0.2236)) + np.log2(0.02)).tolist(), "dA": G.tab(LK, G.GL_A).tolist(), "dB": G.tab(LK, G.GL_B).tolist(), "cA": [-10.0, -8.0, -6.0, -5.0, -4.0, -2.0, 0.0], "cB": [-8.0, -16.0, -14.0, -11.0, -8.0, -5.0, -2.0], "w0": 2.0, "w1": 9.0, "Ymax": 0.74, "Yfl": 0.0030, "deep_L": 0.0, "deep_bot": 0.12, "deep_corner": 0.10, "deep_x_bot": 0.16, "deep_x_corner": 0.12, "g_ray": 4.0,
       "amb_b": [0.0, 1.6, 8.5], "amb_a": [0.0, 1.4, 1.0],
       # local touches
       "op_skin": 0.5, "op_col": 0.5, "op_hair": 0.35, "op_mask": 0.35, "op_shorts": 0.35, "op_fins": 0.35, "op_watch": 0.35,
       "mask_lift": 8.0, "sh_lift": 10.0, "sh_floor": 2.5, "ceil_mask": 83.0, "ceil_shorts": 84.0, "ceil_fins": 83.0, "ceil_watch": 75.0, "tgT_skin": 1.9, "tgT_hair": 1.5, "tgT_mask": 1.0, "tgT_shorts": 1.6, "tgT_fins": 1.2, "tg0_skin": 2.0, "tg1_skin": 40.0, "tg0_hair": 2.0, "tg1_hair": 40.0, "tg0_mask": 1.5, "tg1_mask": 20.0, "tg0_shorts": 3.0, "tg1_shorts": 50.0, "tg0_fins": 2.0, "tg1_fins": 30.0,
       "sk_lift": 16.0, "sk_warm_b": 3.0, "sk_cool_b": -6.0, "sk_warm_a": 2.0, "hair_lift": 12.0, "mask_knee": 55.0, "mask_comp": 0.3, "tex_skin": 2.4, "tex_hair": 3.0, "tex_shorts": 5.0, "tex_fins": 3.0, "col_Lgain": 2.4, "col_Loff": 8.5, "col_Lcap": 24.0, "col_op": 0.92, "sh_deepen": 3.0, "sh_folds": 1.5,
       "ds_knee": 55.0, "fin_sheen": 8.0, "fin_lift": 14.0, "fin_knee": 55.0, "watch_cap": 55.0, "col_warm_b": 8.0, "col_warm_a": 2.5, "col_cool_b": 6.0, "col_top": 8.0, "col_tex": 0.65, "col_side": 5.0, "col_round": 2.5, "col_mid": 0.0, "col_ratio": 1.0, "sk_tex": 0.3, "dv_tex": 0.3,
       "clar_dv": 0.22, "clar_col": 0.28, "wrap": 0.2, "wrap_px": 5.0, "wrap_sig": 14.0, "sharp_amt": 0.6, "sharp_sig": 0.9, "sharp_thr": 0.004, "fall_dv": 0.0, "grain": 1.8}
P = dict(DEF)
if (W / "grade3_params.json").exists(): P.update(json.load(open(W / "grade3_params.json")))
for _kv in os.environ.get("P_OVR", "").split():
    _k, _v = _kv.split("="); P[_k] = float(_v)

# ------------------------------------------------------------------ masks / helpers
def masks3(j):
    d = ss(0.40, 0.90, cv2.imread(str(MD3 / f"{j:04d}_d.png"), 0).astype(np.float32) / 255.); c = cv2.imread(str(MD3 / f"{j:04d}_c.png"), 0).astype(np.float32) / 255.
    return d, np.minimum(c, 1 - d)
def parts3(j):
    PA = G.load_alphas(j)
    return PA if PA is not None else np.zeros((6, OH, OW), np.float32)
def lab_of(x_lin):
    sh = x_lin.shape; y = G.l2s(np.clip(x_lin, 0, 1)).reshape(-1, 1, 3) if x_lin.ndim == 2 else G.l2s(np.clip(x_lin, 0, 1))
    return G.rgb2lab(y).reshape(sh)
def lin_of_lab(lab):
    sh = lab.shape; y = lab.reshape(-1, 1, 3) if lab.ndim == 2 else lab
    return G.s2l(np.clip(G.lab2rgb(y), 0, 1)).reshape(sh)

# ------------------------------------------------------------------ per-frame flat-field profile (global exposure normalisation, temporally smoothed)
NB = 24
def water_rows(j):
    x = G.s2l(G.frame_i(j)) * GWB; Y = x @ LUMW; ad, ac = masks3(j)
    w = (cv2.dilate(np.maximum(ad, ac), np.ones((15, 15), np.uint8)) < 0.02).astype(np.float32)
    r = (Y * w).reshape(NB, OH // NB, OW).sum((1, 2)); n = w.reshape(NB, OH // NB, OW).sum((1, 2))
    return np.where(n > 800, r / np.maximum(n, 1), np.nan)
def prep(js=None):
    n = len(list(MD3.glob("*_d.png"))); R = np.full((n, NB), np.nan, np.float32); t0 = time.time()
    for j in range(n):
        R[j] = water_rows(j)
        if j % 100 == 0: print("[prep3]", j, f"{time.time()-t0:.0f}s", flush=True)
    for b in range(NB):                                                                       # fill missing bands (subject covers the whole band): nearest valid in time / space
        col = R[:, b]; ok = ~np.isnan(col)
        R[:, b] = np.interp(np.arange(n), np.nonzero(ok)[0], col[ok]) if ok.any() else np.nan
    for j in range(n):
        ok = ~np.isnan(R[j]); R[j] = np.interp(np.arange(NB), np.nonzero(ok)[0], R[j][ok]) if ok.any() else W0
    Ls = gaussian_filter1d(np.log(R), 2.0, axis=0, mode="nearest"); np.save(C3 / "prof.npy", np.exp(Ls).astype(np.float32))
_PROF = None
def gain_rows(j):
    global _PROF
    if _PROF is None: _PROF = np.load(C3 / "prof.npy")
    p = np.interp(VV * NB - 0.5, np.arange(NB), _PROF[j]); p = gaussian_filter1d(p, 40, mode="nearest")
    return (W0 / p).astype(np.float32)

# ------------------------------------------------------------------ global base transform
RR = np.hypot((UU[None, :] - .5) / .5 * 0.8, (VV[:, None] - .5) / .5).astype(np.float32)
Vg = G.V; VBAR = G.Vbar_rows
Dg = (P["deep_bot"] * ss(0.5, 1.0, VV)[:, None] + P["deep_corner"] * ss(0.5, 1.1, RR) * ss(0.3, 0.8, VV)[:, None]).astype(np.float32)    # slightly deeper bottom / corners: relative L reduction (global, position-only, applied in Lab so the gamut edge of the dark teal does not mute it)
DgR = Dg + (P["deep_x_bot"] * ss(0.5, 1.0, VV)[:, None] + P["deep_x_corner"] * ss(0.5, 1.1, RR) * ss(0.3, 0.8, VV)[:, None]).astype(np.float32)      # render-time extra deepening (pass-3 'slightly deepen corners/bottom'), not part of the fit
def tone_curve(Y, Pp=None):
    Pp = Pp or P; lx = np.log2(np.maximum(Y, 1e-7)); ly = np.interp(lx, XK, np.array(Pp["YK"], np.float32)); Yt = np.exp2(ly)
    Yt = Yt / (1 + (Yt / Pp["Ymax"]) ** 4) ** 0.25
    return np.sqrt(Yt * Yt + Pp["Yfl"] ** 2)                                                     # black pedestal: deepest blacks stay at L~4 (hair/lens/shorts keep their texture)
def Mmat(Pp=None):
    Pp = Pp or P; o = Pp["Moff"]; M = np.diag(np.array([Pp["kr"], 1.0, Pp["kb"]], np.float32)); k = 0
    for r in range(3):
        for c in range(3):
            if r != c: M[r, c] += o[k]; k += 1
    return M.astype(np.float32)
def field_rows(Pp=None):
    """target row-mean level of the water (pass-2 profile) / (vignette row mean x tone(W0)) : the scene light field (depth falloff), identical for every pixel"""
    Pp = Pp or P; Lt = G.TL[:, 0] + np.interp(VV, [0, .5, 1], G.PRM["trim_water_L"]).astype(np.float32) - Pp["deep_L"] * ss(0.45, 1.0, VV)
    Yt = G.L2Y(Lt) * 2.0 ** (-G.PRM["depth_gain"] * ss(0.25, 1.0, VV)) / VBAR[:, 0]
    Aw1 = Mmat(Pp) @ np.array(CP["A"], np.float32); return (Yt / tone_curve(np.array([max(float(Aw1 @ LUMW), 1e-4)], np.float32), Pp)[0]).astype(np.float32)
_FR = None
def base_core(x, fv, Vl, v, Pp, Dl=None):
    """x: linear WB'd, flat-fielded rgb (...,3); fv: scene light field gain; Vl: vignette; v: normalised row coordinate.  returns linear rgb"""
    M = Mmat(Pp); x1 = np.einsum("...c,dc->...d", x, M)
    Y = np.maximum(x1 @ LUMW, 1e-6); Yt = tone_curve(Y, Pp); x2 = x1 * (Yt / Y)[..., None]
    x3 = x2 * (fv * Vl)[..., None] + G.PRM["vig_floor"] * (1 - Vl)[..., None]
    return tint(x3, v, Pp, Dl)
def base(x, rows, cols, gv, Pp=None, field=None):
    """x (h,w,3) for pixel rows/cols (index arrays); gv: flat-field gain per row"""
    Pp = Pp or P; global _FR
    if field is None:
        if _FR is None: _FR = field_rows()
        field = _FR
    return base_core(x * gv[rows][:, None, None], field[rows][:, None], Vg[rows][:, cols], VV[rows][:, None], Pp, DgR[rows][:, cols])
def tint(x, v, Pp=None, dd=None):
    """global split-tone (a colour -> colour map, identical for every pixel): out chroma = kappa * source chroma + (1-kappa) * table, where the table is the COOL table (teal, water-like)
    for neutral / blue-ish pixels and the WARM table (teal shadows -> warm highlights) for pixels that carry warmth (source b* after matrix+tone: skin ~ +10..+35, water ~ 0).
    So bright water / god rays stay teal while skin highlights go warm and skin shadows (no warmth left) keep the teal ambient.  Plus the depth ambient chroma field on the darks."""
    Pp = Pp or P; lab = lab_of(x); L = lab[..., 0]; k = Pp["kap"]; w = ss(Pp["w0"], Pp["w1"], lab[..., 2])
    ta = (1 - w) * np.interp(L, LK, Pp["cA"]) + w * np.interp(L, LK, Pp["dA"]); tb = (1 - w) * np.interp(L, LK, Pp["cB"]) + w * np.interp(L, LK, Pp["dB"]); wd = 1 - ss(15, 38, L)
    lab[..., 1] = k * lab[..., 1] + (1 - k) * ta + wd * np.interp(v, [.17, .5, .83], Pp["amb_a"]); lab[..., 2] = k * lab[..., 2] + (1 - k) * tb + wd * np.interp(v, [.17, .5, .83], Pp["amb_b"])
    if dd is not None: lab[..., 0] = lab[..., 0] * (1 - dd)
    return lin_of_lab(lab)

# ------------------------------------------------------------------ local touches (hard limits)
def limit_lab(lab0, lab1, Lcap=8.0, ccap=0.30, hcap=12.0, cabs=3.0):
    """clamp the total local change: |dL|<=8, hue shift <=12 deg, chroma change <= +-30 % (absolute floor 3 for near-neutral pixels)"""
    dL = np.clip(lab1[..., 0] - lab0[..., 0], -Lcap, Lcap)
    a0, b0, a1, b1 = lab0[..., 1], lab0[..., 2], lab1[..., 1], lab1[..., 2]
    C0 = np.hypot(a0, b0); C1 = np.hypot(a1, b1); h0 = np.arctan2(b0, a0); dh = (np.arctan2(b1, a1) - h0 + np.pi) % (2 * np.pi) - np.pi
    dh = np.clip(dh, -np.deg2rad(hcap), np.deg2rad(hcap)); room = np.maximum(ccap * C0, cabs); C1c = np.clip(C1, np.maximum(C0 - room, 0), C0 + room)
    ap, bp = C1c * np.cos(h0 + dh), C1c * np.sin(h0 + dh)
    wt = ss(1.5, 4.0, C0); da = np.clip(a1 - a0, -cabs, cabs); db = np.clip(b1 - b0, -cabs, cabs)
    return np.stack([lab0[..., 0] + dL, wt * ap + (1 - wt) * (a0 + da), wt * bp + (1 - wt) * (b0 + db)], -1).astype(np.float32)

def nc(x, m, s): return cv2.GaussianBlur(x * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-4)
def local_lc(L, m, s):                                                       # L - masked local mean (no leakage across the mask boundary)
    return L - nc(L, np.maximum(m, 1e-3), s)

def tex_src(Ls, Lo, m, gmin, gmax, T, s=1.6, cap=4.0):
    """texture / local contrast on L from the SOURCE: high-pass (sigma s) of the denoised source L inside the part, expressed relative to the local brightness of the graded output
    (the base transform crushes the veil-level dark gear, so its own high-pass is gone).  Local-contrast normalisation: gain = clip(T / local rms, gmin, gmax) -> flat areas, where the
    denoise/compression removed the detail, are brought up to a minimum texture amplitude T (L units), textured areas get gmin.  No synthetic noise; soft-limited to +-cap L."""
    mm = np.maximum(m, 1e-3); hp = Ls - nc(Ls, mm, s); lvl = (Lo + 16.0) / (nc(Ls, mm, 3.0) + 16.0); u = hp * lvl
    rms = np.sqrt(np.maximum(nc(u * u, mm, 3.0), 0)); d = np.clip(T / (rms + 1e-3), gmin, gmax) * u
    return cap * np.tanh(d / cap)
def softfloor(L, f, k=1.2): return f + k * np.logaddexp(0, (L - f) / k)                       # smooth max(L, f): keeps texture in the blacks, no clipped flat patches
def softceil(L, kn, mx):
    d = mx - kn; return np.where(L > kn, kn + d * np.tanh((L - kn) / d), L)                  # soft shoulder with asymptote mx

def diver_touch(lab, PA, ad, Ls):
    """per-part candidate (L,a,b), applied as  lab + sum_k alpha_k * opacity_k * (cand_k - lab); L-only texture bands (source high-pass) added with the part alpha; then hard-limited
    (|dL|<=8, hue<=12 deg, chroma +-30 %) and per-part soft highlight ceilings (lens/logo/drawstring/watch)."""
    tot = np.maximum(PA.sum(0), 1e-3); Pw = PA / tot[None] * (ad > 0.02)[None]
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]; D = np.zeros_like(lab)
    def put(k, Lk, ak, bk, op):
        w = (Pw[k] * op)[..., None]; D[...] += w * (np.stack([Lk, ak, bk], -1) - lab)
    ws_ = 1 - ss(12, 34, L); wh = ss(22, 52, L)
    put(0, L + P["sk_lift"] * (1 - ss(12, 46, L)), a + P["sk_warm_a"] * wh - 1.5 * ws_, b + P["sk_warm_b"] * wh - P["sk_cool_b"] * ws_, P["op_skin"])
    put(1, L + P["hair_lift"] * (1 - ss(3, 20, L)), a - 0.5, b - 1.5, P["op_hair"])
    kn = P["mask_knee"]; Lm = L + 0.5 * local_lc(L, Pw[2], 3.0); Lm = np.where(Lm > kn, kn + (Lm - kn) * P["mask_comp"], Lm)
    put(2, Lm + P["mask_lift"] * (1 - ss(3, 20, L)), a, b - 2.0 * ss(kn - 10, kn + 10, L), P["op_mask"])
    Lsh = L + P["sh_lift"] * (1 - ss(2, 14, L)); Lsh = np.where(L > P["ds_knee"], P["ds_knee"] + (Lsh - P["ds_knee"]) * 0.4, Lsh)
    put(3, Lsh, a * 0.8, b * 0.8, P["op_shorts"])
    f = Pw[4]; sheen = gb(np.clip(local_lc(L, f, 9.0), 0, 12) / 12.0, 1.5)
    Lf = L + P["fin_lift"] * (1 - ss(2, 14, L)) + P["fin_sheen"] * sheen; Lf = np.where(Lf > P["fin_knee"], P["fin_knee"] + (Lf - P["fin_knee"]) * 0.4, Lf)
    put(4, Lf, a - 1.0 - 2.0 * sheen, b - 2.0 - 7.0 * sheen, P["op_fins"])
    cp = P["watch_cap"]; put(5, np.where(L > cp, cp + (L - cp) * 0.3, L), a * 0.3, b * 0.3, P["op_watch"])
    # texture / local contrast on L (source high-pass), weight = part alpha
    D[..., 0] += (Pw[0] * tex_src(Ls, L, Pw[0], P["tg0_skin"], P["tg1_skin"], P["tgT_skin"]) + Pw[1] * tex_src(Ls, L, Pw[1], P["tg0_hair"], P["tg1_hair"], P["tgT_hair"]) + Pw[2] * tex_src(Ls, L, Pw[2], P["tg0_mask"], P["tg1_mask"], P["tgT_mask"])
                  + Pw[3] * (tex_src(Ls, L, Pw[3], P["tg0_shorts"], P["tg1_shorts"], P["tgT_shorts"]) + P["sh_folds"] * (Ls - nc(Ls, np.maximum(Pw[3], 1e-3), 6.0)) * (L + 16.0) / (nc(Ls, np.maximum(Pw[3], 1e-3), 3.0) + 16.0))
                  + Pw[4] * tex_src(Ls, L, Pw[4], P["tg0_fins"], P["tg1_fins"], P["tgT_fins"]))
    out = limit_lab(lab, lab + D); Lo = out[..., 0]
    Lo = np.where(Pw[3] > 0, Pw[3] * softfloor(Lo, P["sh_floor"]) + (1 - Pw[3]) * Lo, Lo)
    for k, (kn_, mx_) in ((2, (P["ceil_mask"] - 8, P["ceil_mask"])), (3, (P["ceil_shorts"] - 8, P["ceil_shorts"])), (4, (P["ceil_fins"] - 8, P["ceil_fins"])), (5, (P["ceil_watch"] - 10, P["ceil_watch"]))):
        Lo = Pw[k] * softceil(Lo, kn_, mx_) + (1 - Pw[k]) * Lo
    out[..., 0] = Lo; return out

CT_L = np.array([0, 5, 10, 17, 30, 50, 70, 100], np.float32); CT_A = np.array([-1.5, -1.0, 0.3, 1.4, 2.4, 3.5, 3.0, 2.0], np.float32); CT_B = np.array([-6.0, -1.0, 4.0, 8.5, 13.5, 17.0, 15.0, 10.0], np.float32)
def col_touch_win(lab, m, Ls):
    """column.  The source column has the SAME chromaticity as the water and is darker than it (veil), so its stone colour/brightness cannot come from the base
    transform: golden-beige luminance-keyed split tone (lit faces warm, shadows keep the blue ambient) + top-lit lift.  Texture is the SOURCE's own: high-pass (sigma 2) of the
    denoised source L re-applied at a controlled amount (no synthetic texture).  Documented exception to the 8 L / 12 deg / 50 % limits (those apply to the diver parts)."""
    L = lab[..., 0]; h = m.shape[0]; mm = np.maximum(m, 1e-3)
    ys = np.nonzero((m > 0.5).max(1))[0]; t = np.clip((np.arange(h)[:, None] - ys.min()) / max(ys.max() - ys.min(), 500), 0, 1) if len(ys) > 20 else np.ones((h, 1), np.float32)
    Llf = nc(L, mm, 4.0); hps = Ls - nc(Ls, mm, 4.0)          # low band (sigma>=4) mapped by the light model; everything finer comes from the source's own detail
    # cross-section light model: lit on the left/top (same sun as the diver), shadow side darker, slight edge roundness; widths from the mask's own row extents (no texture involved)
    w_ = m.shape[1]; mk = m > 0.5; anyr = mk.any(1); xmin = np.where(anyr, np.argmax(mk, 1), 0).astype(np.float32); xmax = np.where(anyr, w_ - 1 - np.argmax(mk[:, ::-1], 1), 0).astype(np.float32)
    vr = anyr.astype(np.float32); sm = lambda a_: gaussian_filter1d(a_ * vr, 6.0) / np.maximum(gaussian_filter1d(vr, 6.0), 1e-3)
    mid = sm((xmin + xmax) / 2); hw = np.maximum(sm((xmax - xmin) / 2), 10.0); cc = np.clip((np.arange(w_, dtype=np.float32)[None, :] - mid[:, None]) / hw[:, None], -1.2, 1.2)
    side = (-P["col_side"] * cc - P["col_round"] * np.abs(cc) ** 3) * ss(4, 16, Llf)
    Lc0 = P["col_Loff"] + P["col_Lgain"] * Llf + P["col_top"] * (1 - t) ** 1.5 * ss(4, 16, Llf) + side + P["clar_col"] * local_lc(Llf, m, 18.0) + P["col_mid"] * (Llf - nc(Llf, mm, 5.0))
    # controlled amount of the source's own high-pass: solve for the gain a so that the sigma-2 high-pass energy of the graded column = col_ratio x that of the source
    inner = cv2.erode((m > 0.98).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0; a = P["col_tex"]
    if inner.sum() > 2500:
        h0 = (Lc0 - nc(Lc0, mm, 2.0))[inner]; hs = (hps - nc(hps, mm, 2.0))[inner]; vs = float(hs.var()) + 1e-9
        qa_, qb_, qc_ = vs, 2 * float((h0 * hs).mean() - h0.mean() * hs.mean()), float(h0.var()) - (P["col_ratio"] ** 2) * float(((Ls - nc(Ls, mm, 2.0))[inner]).var())
        disc = qb_ * qb_ - 4 * qa_ * qc_; a = float(np.clip((-qb_ + np.sqrt(max(disc, 0.0))) / (2 * qa_), 0.15, 2.5))
    Lc = Lc0 + a * hps
    cand = np.stack([Lc, np.interp(Lc, CT_L, CT_A), np.interp(Lc, CT_L, CT_B)], -1)
    return limit_lab(lab, lab + (np.clip(m * P["col_op"], 0, 1))[..., None] * (cand - lab), Lcap=P["col_Lcap"], ccap=9.0, hcap=180.0, cabs=30.0)

# ------------------------------------------------------------------ render
def crop_of(m, pad=24):
    ys, xs = np.nonzero(m > 0.01)
    if len(ys) < 50: return None
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, OH), max(xs.min() - pad, 0), min(xs.max() + pad + 1, OW)
P_NEAR = int(os.environ.get("P_NEAR", "5"))
def render(j, ret_layers=False):
    im = G.frame_i(j); x = G.s2l(im) * GWB; Lsrc = G.rgb2lab(im)[..., 0]; ad, ac = masks3(j); PA = parts3(j); gv = gain_rows(j); allr = np.arange(OH); allc = np.arange(OW)
    aw = np.clip(1 - ad - ac, 0, 1)
    # water-side edge decontamination: the source is soft (2-3 px), so water within ~5 px of a subject carries its light/colour; there the water layer is re-built from clean water further out
    near = cv2.dilate((np.maximum(ad, ac) > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P_NEAR + 1, 2 * P_NEAR + 1))) > 0
    inner_w = ((aw > 0.98) & ~near).astype(np.float32)
    # layers: water (background) / diver / column, each decontaminated in the narrow edge band, all through the SAME base transform
    Bimg = np.stack([nconv(x[..., c], inner_w, 4.0) for c in range(3)], -1); Bimg = np.where((near | (aw < 0.98))[..., None], Bimg, x)
    # large-scale water fill (under the subjects) for the ray field and the light wrap
    Bfill = np.where(inner_w[..., None] > 0, x, np.stack([nconv(x[..., c], inner_w, 28.0) for c in range(3)], -1))
    # god-ray field from the (flat-fielded) water layer: luminance-keyed beams, same gain for every pixel
    Yw = (Bfill @ LUMW) * gv[:, None]; R = np.maximum(G.blur_big(Yw, 12.0) - G.blur_big(Yw, 70.0), 0) / W0
    GR = (1 + P["g_ray"] * R * (1 - ss(0.04, 0.8, VV))[:, None]).astype(np.float32)
    gfull = gv[:, None] * GR
    def T(xx, sl=None):
        if sl is None: return base(xx * GR[..., None], allr, allc, gv)
        y0, y1, x0, x1 = sl; return base(xx * GR[y0:y1, x0:x1, None], np.arange(y0, y1), np.arange(x0, x1), gv)
    Bg = T(Bimg); TBf = T(Bfill); Bgb = np.stack([G.blur_big(TBf[..., c], P["wrap_sig"]) for c in range(3)], -1)
    out = aw[..., None] * Bg
    for nm, a in (("d", ad), ("c", ac)):
        sl = crop_of(a)
        if sl is None: continue
        y0, y1, x0, x1 = sl; am = a[y0:y1, x0:x1]; inn = (am > 0.97).astype(np.float32)
        xs = x[y0:y1, x0:x1]; Fe = np.stack([nconv(xs[..., c], inn, 3.0) for c in range(3)], -1); Fimg = np.where((am < 0.97)[..., None], Fe, xs)
        Fg = T(Fimg, sl); lab = lab_of(Fg)
        lab = diver_touch_crop(lab, PA, ad, sl, Lsrc) if nm == "d" else col_touch_crop(lab, ac, sl, Lsrc)
        Fg = lin_of_lab(lab)
        # light wrap: blurred graded background screened onto a 3-6 px band just inside the edge (linear light)
        din = distance_transform_edt(am > 0.5); wb_ = P["wrap"] * am * (1 - ss(0.5, P["wrap_px"], din)); wb_ = wb_[..., None] * Bgb[y0:y1, x0:x1]
        Fg = 1 - (1 - Fg) * (1 - np.clip(wb_, 0, 0.9))
        out[y0:y1, x0:x1] += am[..., None] * Fg
    srgb = G.l2s(out)
    # ONE sharpening pass over the whole composited frame (thresholded, halo-limited) - same treatment for subject and background
    Y = srgb @ LUMW; hp = Y - gb(Y, P["sharp_sig"]); add = np.clip(P["sharp_amt"] * G.core(hp, P["sharp_thr"]), -0.03, 0.03)
    srgb = np.clip(srgb + add[..., None], 0, 1)
    return srgb
def diver_touch_crop(lab, PA, ad, sl, Lsrc):
    y0, y1, x0, x1 = sl; return diver_touch(lab, PA[:, y0:y1, x0:x1], ad[y0:y1, x0:x1], Lsrc[y0:y1, x0:x1])
def col_touch_crop(lab, ac, sl, Lsrc):
    y0, y1, x0, x1 = sl; return col_touch_win(lab, ac[y0:y1, x0:x1], Lsrc[y0:y1, x0:x1])

def to_u8(srgb, j): return G.finish(srgb, j)

def run(js=None, outdir="frames_G3"):
    n = len(list(MD3.glob("*_d.png"))); (W / outdir).mkdir(exist_ok=True); t0 = time.time()
    for j in (js if js is not None else range(n)):
        if (W / outdir / f"{j:04d}.png").exists() and not os.environ.get("FORCE"): continue
        u8 = to_u8(render(j), j); cv2.imwrite(str(W / outdir / f"{j:04d}.png"), u8[..., ::-1])
        if j % 25 == 0: print("[g3]", j, f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep": prep()
    elif c == "run": run([int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)

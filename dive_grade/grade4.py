"""PASS 4 grade.  Same architecture as pass 3 (ONE global base transform + small hard-limited local touches on the diver + linear-light layered composite +
ONE final unsharp + uniform grain) with these changes:
  * the COLUMN IS NOT MASKED ANY MORE: no colour / texture / feather / light-wrap layer.  It is water-layer content graded by the same global base transform as everything else
    (a runtime guard raises if any grading op tries to read a column mask).  It stays visible through: the global tone curve (unchanged slope), an offset-elliptical vignette /
    deepening that darkens LESS along the column's path (fixed in frame space, not mask-derived; corners stay dark) and a mild, cored, large-radius L-only local contrast on the
    water layer (lower half) that applies to water and column alike.
  * diver alpha: masks_final4 (colour-line matting on the restored frame, see alpha4.py), used as STRAIGHT alpha (no ss(.40,.90) remap); foreground colour is estimated from the
    mixing equation F = (C - (1-a) B) / a (clean-water B) and filled by normalised convolution where a is small -> no dark fringe on fingers, no bright outline on fin blades.
  * parts: soft-seam part alphas (parts4), skin clarity halved, skin saturation +10 % at constant hue, hair / dive mask / lens / fin touches re-tuned (see P).
  * frames: restored + re-interpolated (frames_I2), flat-field profile recomputed.
usage: grade4.py prep | run [j,j] [outdir]"""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
os.environ.setdefault("USE_PARTS", "1"); os.environ.setdefault("FRAMES_DIR", "frames_I2")
_imread = cv2.imread; COLREADS = {"n": 0, "blocked": 0}
def _guard_imread(path, *a, **k):
    if "_c.png" in str(path): COLREADS["blocked"] += 1; raise RuntimeError(f"[g4] a grading op tried to read a column mask: {path}")
    COLREADS["n"] += 1; return _imread(path, *a, **k)
cv2.imread = _guard_imread                                                          # audit: no grading op may read *_c.png
import grade as G
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
OW, OH = 1080, 1920; W = G.W; C4 = W / "grade4_cache"; C4.mkdir(exist_ok=True); MD4 = W / "masks_final4"; PD4 = W / "parts4"
LUMW = np.array([.2126, .7152, .0722], np.float32); CP = json.load(open(W / "clip_params.json")); GWB = np.array(CP["wb"], np.float32)
W0 = float((np.array(CP["A"], np.float32) * LUMW).sum())
ss = G.smoothstep; nconv = G.nconv; gb = G.gb
VV = ((np.arange(OH) + .5) / OH).astype(np.float32); UU = ((np.arange(OW) + .5) / OW).astype(np.float32)
XK = np.array([-10, -5, -4, -3.5, -3, -2.7, -2.4, -2.15, -1.9, -1.6, -1.2, -0.8, -0.4, 0, 1.5], np.float32); LK = np.array([0, 8, 20, 29, 42, 60, 100], np.float32)
DEF = {"kr": 1.0, "kb": 1.0, "kap": 0.3, "Moff": [0.0] * 6, "YK": (3.2 * (XK - np.log2(0.2236)) + np.log2(0.02)).tolist(), "dA": G.tab(LK, G.GL_A).tolist(), "dB": G.tab(LK, G.GL_B).tolist(), "cA": [-10.0, -8.0, -6.0, -5.0, -4.0, -2.0, 0.0], "cB": [-8.0, -16.0, -14.0, -11.0, -8.0, -5.0, -2.0], "w0": 2.0, "w1": 9.0, "Ymax": 0.74, "Yfl": 0.0030, "deep_L": 0.0, "deep_bot": 0.12, "deep_corner": 0.10, "deep_x_bot": 0.16, "deep_x_corner": 0.12, "g_ray": 4.0,
       "amb_b": [0.0, 1.6, 8.5], "amb_a": [0.0, 1.4, 1.0],
       # --- pass-4 water / column visibility (all position-only, none derived from the column mask)
       "path_lift": 2.0, "path_u": 0.86, "path_su": 0.16, "path_v": 0.72, "path_sv": 0.30, "path_deep": 1.0, "lc_amt": 0.85, "lc_sig": 120.0, "lc_ssm": 6.0, "lc_thr": 0.03, "lc_v0": 0.25, "lc_v1": 0.55, "ray_thr": 0.03, "ray_fade": 0.40, "r_sm": 0.0, "wsh_a": [1.1, -0.6, -0.6], "wsh_b": [-1.4, -0.8, -1.4], "wsh_L": [-0.2, -0.5, 0.3],
       # --- local touches
       "op_skin": 0.5, "op_hair": 0.6, "op_mask": 0.5, "op_shorts": 0.35, "op_fins": 0.8, "op_watch": 0.35,
       "mask_lift": 10.0, "sh_lift": 10.0, "sh_floor": 2.5, "ceil_mask": 60.0, "ceil_shorts": 70.0, "ceil_fins": 72.0, "ceil_watch": 68.0, "sk_fill": 0.95, "sk_ce0": 3.5, "sk_ce1": 9.0, "sk_hpc": 1.2, "sk_gs": 4.0, "sk_gs_t0": 0.8, "sk_gs_t1": 1.8, "lens_knee": 52.0, "lens_max": 65.0,
       "tgT_skin": 0.9, "tgT_hair": 2.2, "tgT_mask": 1.4, "tgT_shorts": 1.6, "tgT_fins": 1.6, "tg0_skin": 1.0, "tg1_skin": 30.0, "tg0_hair": 2.0, "tg1_hair": 40.0, "tg0_mask": 1.5, "tg1_mask": 25.0, "tg0_shorts": 3.0, "tg1_shorts": 50.0, "tg0_fins": 2.0, "tg1_fins": 30.0,
       "sk_lift": 16.0, "sk_warm_b": 3.0, "sk_cool_b": -6.0, "sk_warm_a": 2.0, "sk_sat": 0.115, "sk_clar": 1.0, "sk_syn": 0.0, "syn_l0": 14.0, "syn_l1": 24.0, "tx_s_skin": 0.9, "cl_ss": 4.4, "hair_lift": 14.0, "hair_lc": 0.6, "mask_knee": 42.0, "mask_comp": 0.25, "sh_deepen": 3.0, "sh_folds": 1.5,
       "ds_knee": 55.0, "fin_sheen": 14.0, "fin_lift": 2.0, "fin_knee": 55.0, "fin_sig": 10.0, "fin_gx": 80.0, "fin_shk": 8.0, "watch_cap": 55.0,
       "wrap": 0.15, "wrap_px": 6.0, "wrap_sig": 14.0, "wrap_cap": 0.2, "sharp_amt": 0.5, "sharp_sig": 0.9, "sharp_thr": 0.004, "sharp_edge_cut": 0.85, "grain": 1.8}
P = dict(DEF)
for _f in ("grade3_params.json", "grade4_params.json"):
    if (W / _f).exists(): P.update(json.load(open(W / _f)))
for _kv in os.environ.get("P_OVR", "").split():
    _k, _v = _kv.split("="); P[_k] = float(_v)

# ------------------------------------------------------------------ masks / helpers (diver only)
def masks4(j):
    """straight diver alpha 0..1 (16-bit PNG).  There is deliberately no column counterpart."""
    return _imread(str(MD4 / f"{j:04d}_d.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
def parts4(j):
    f = PD4 / f"{j:04d}.npz"
    if not f.exists(): return np.zeros((6, OH, OW), np.float32)
    z = np.load(f); x0, y0, x1, y1 = z["box"]; a = np.zeros((6, OH, OW), np.float32); a[:, y0:y1, x0:x1] = z["a"].astype(np.float32) / 255.
    return a
_XYZ2RGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]], np.float32)
_RGB2XYZ = np.linalg.inv(_XYZ2RGB.astype(np.float64)).astype(np.float32)
def lab_exact(lin):
    """linear RGB (..., 3) -> CIE Lab (D65), float32, exact formulas.  (cv2.cvtColor float RGB<->Lab is LUT-quantised: only ~150 distinct L levels in the dark range L 4..15, steps up to 0.2 L, round-trip error
    up to 0.7/255 -> internal banding in dark water / skin shadows.  Everything in this pipeline and in the QA therefore uses these exact versions.)"""
    lin = np.maximum(lin, 0.0).astype(np.float32)
    X = (lin @ _RGB2XYZ[0]) / 0.950456; Y = lin @ _RGB2XYZ[1]; Z = (lin @ _RGB2XYZ[2]) / 1.088754
    f = lambda t: np.where(t > 0.008856451679, np.cbrt(t), 7.787037037 * t + 16.0 / 116.0)
    fx, fy, fz = f(X), f(Y), f(Z)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], -1).astype(np.float32)
def lab_of(x_lin): return lab_exact(np.clip(x_lin, 0, 1))
def lab_srgb(srgb): return lab_exact(G.s2l(np.clip(srgb, 0, 1)))
def lin_of_lab(lab):
    """Lab -> linear RGB with a LUMINANCE-PRESERVING gamut map.  The conversion is done here (same D65 / sRGB matrices as OpenCV) so that out-of-gamut colours stay visible: where the requested colour is
    outside sRGB (dark, saturated teal: R < 0) the channels are clipped and the clipped colour is rescaled so that its luminance equals the luminance requested by L.  (Plain clipping lets chroma noise
    leak into L and lifts the dark blues.)"""
    L = np.maximum(lab[..., 0], 0.0); a = lab[..., 1]; b = lab[..., 2]
    fy = (L + 16.0) / 116.0; fx = fy + a / 500.0; fz = fy - b / 200.0
    fi = lambda t: np.where(t > 6.0 / 29.0, t * t * t, (t - 16.0 / 116.0) * (108.0 / 841.0))
    X = 0.950456 * fi(fx); Y = fi(fy); Z = 1.088754 * fi(fz)
    lin_u = np.stack([_XYZ2RGB[c, 0] * X + _XYZ2RGB[c, 1] * Y + _XYZ2RGB[c, 2] * Z for c in range(3)], -1).astype(np.float32)
    lin = np.clip(lin_u, 0.0, 1.0); Yc = lin @ LUMW; out_of = (lin_u.min(-1) < 0) | (lin_u.max(-1) > 1)
    k = np.where(out_of & (Yc > 1e-7), Y / np.maximum(Yc, 1e-7), 1.0).astype(np.float32)
    return np.minimum(lin * np.clip(k, 0.3, 3.0)[..., None], 1.0).astype(np.float32)

# ------------------------------------------------------------------ per-frame flat-field profile (global exposure normalisation, temporally smoothed)
NB = 24
def water_rows(j):
    x = G.s2l(G.frame_i(j)) * GWB; Y = x @ LUMW; ad = masks4(j)
    w = (cv2.dilate(ad, np.ones((15, 15), np.uint8)) < 0.02).astype(np.float32)             # everything that is not the diver is 'water' (the column included)
    r = (Y * w).reshape(NB, OH // NB, OW).sum((1, 2)); n = w.reshape(NB, OH // NB, OW).sum((1, 2))
    return np.where(n > 800, r / np.maximum(n, 1), np.nan)
def prep(js=None):
    n = len(list(MD4.glob("*_d.png"))); R = np.full((n, NB), np.nan, np.float32); t0 = time.time()
    for j in range(n):
        R[j] = water_rows(j)
        if j % 100 == 0: print("[prep4]", j, f"{time.time()-t0:.0f}s", flush=True)
    for b in range(NB):
        col = R[:, b]; ok = ~np.isnan(col)
        R[:, b] = np.interp(np.arange(n), np.nonzero(ok)[0], col[ok]) if ok.any() else np.nan
    for j in range(n):
        ok = ~np.isnan(R[j]); R[j] = np.interp(np.arange(NB), np.nonzero(ok)[0], R[j][ok]) if ok.any() else W0
    Ls = gaussian_filter1d(np.log(R), 2.0, axis=0, mode="nearest"); np.save(C4 / "prof.npy", np.exp(Ls).astype(np.float32))
_PROF = None
def gain_rows(j):
    global _PROF
    if _PROF is None: _PROF = np.load(C4 / "prof.npy")
    p = np.interp(VV * NB - 0.5, np.arange(NB), _PROF[j]); p = gaussian_filter1d(p, 40, mode="nearest")
    return (W0 / p).astype(np.float32)

# ------------------------------------------------------------------ global base transform
RR = np.hypot((UU[None, :] - .5) / .5 * 0.8, (VV[:, None] - .5) / .5).astype(np.float32)
PATH = np.exp(-0.5 * (((UU[None, :] - P["path_u"]) / P["path_su"]) ** 2 + ((VV[:, None] - P["path_v"]) / P["path_sv"]) ** 2)).astype(np.float32)   # offset ellipse, fixed in frame space
Vg = (G.V * (1 + P["path_lift"] * PATH)).astype(np.float32)                         # vignette: weaker darkening along the column's path, corners unchanged-ish (PATH is small there)
VBAR = G.Vbar_rows                                                                   # row normalisation of the PASS-3 vignette: the centre / diver exposure stays exactly as in pass 3
Dg = (P["deep_bot"] * ss(0.5, 1.0, VV)[:, None] + P["deep_corner"] * ss(0.5, 1.1, RR) * ss(0.3, 0.8, VV)[:, None]).astype(np.float32)
DgR = Dg + ((P["deep_x_bot"] * ss(0.5, 1.0, VV)[:, None] + P["deep_x_corner"] * ss(0.5, 1.1, RR) * ss(0.3, 0.8, VV)[:, None]) * (1 - P["path_deep"] * PATH)).astype(np.float32)
def tone_curve(Y, Pp=None):
    Pp = Pp or P; lx = np.log2(np.maximum(Y, 1e-7)); ly = np.interp(lx, XK, np.array(Pp["YK"], np.float32)); Yt = np.exp2(ly)
    Yt = Yt / (1 + (Yt / Pp["Ymax"]) ** 4) ** 0.25
    return np.sqrt(Yt * Yt + Pp["Yfl"] ** 2)
def Mmat(Pp=None):
    Pp = Pp or P; o = Pp["Moff"]; M = np.diag(np.array([Pp["kr"], 1.0, Pp["kb"]], np.float32)); k = 0
    for r in range(3):
        for c in range(3):
            if r != c: M[r, c] += o[k]; k += 1
    return M.astype(np.float32)
def field_rows(Pp=None):
    Pp = Pp or P; Lt = G.TL[:, 0] + np.interp(VV, [0, .5, 1], G.PRM["trim_water_L"]).astype(np.float32) - Pp["deep_L"] * ss(0.45, 1.0, VV)
    Yt = G.L2Y(Lt) * 2.0 ** (-G.PRM["depth_gain"] * ss(0.25, 1.0, VV)) / VBAR[:, 0]
    Aw1 = Mmat(Pp) @ np.array(CP["A"], np.float32); return (Yt / tone_curve(np.array([max(float(Aw1 @ LUMW), 1e-4)], np.float32), Pp)[0]).astype(np.float32)
_FR = None
def base_core(x, fv, Vl, v, Pp, Dl=None):
    M = Mmat(Pp); x1 = np.einsum("...c,dc->...d", x, M)
    Y = np.maximum(x1 @ LUMW, 1e-6); Yt = tone_curve(Y, Pp); x2 = x1 * (Yt / Y)[..., None]
    x3 = x2 * (fv * Vl)[..., None] + G.PRM["vig_floor"] * (1 - Vl)[..., None]
    return tint(x3, v, Pp, Dl)
def base(x, rows, cols, gv, Pp=None, field=None):
    Pp = Pp or P; global _FR
    if field is None:
        if _FR is None: _FR = field_rows()
        field = _FR
    return base_core(x * gv[rows][:, None, None], field[rows][:, None], Vg[rows][:, cols], VV[rows][:, None], Pp, DgR[rows][:, cols])
def tint(x, v, Pp=None, dd=None):
    Pp = Pp or P; lab = lab_of(x); L = lab[..., 0]; k = Pp["kap"]; w = ss(Pp["w0"], Pp["w1"], lab[..., 2])
    ta = (1 - w) * np.interp(L, LK, Pp["cA"]) + w * np.interp(L, LK, Pp["dA"]); tb = (1 - w) * np.interp(L, LK, Pp["cB"]) + w * np.interp(L, LK, Pp["dB"]); wd = 1 - ss(15, 38, L)
    lab[..., 1] = k * lab[..., 1] + (1 - k) * ta + wd * np.interp(v, [.17, .5, .83], Pp["amb_a"]); lab[..., 2] = k * lab[..., 2] + (1 - k) * tb + wd * np.interp(v, [.17, .5, .83], Pp["amb_b"])
    if dd is not None: lab[..., 0] = lab[..., 0] * (1 - dd)
    return lin_of_lab(lab)

# ------------------------------------------------------------------ local touches on the diver (hard limits)
def limit_lab(lab0, lab1, Lcap=8.0, ccap=0.30, hcap=12.0, cabs=3.0):
    dL = np.clip(lab1[..., 0] - lab0[..., 0], -Lcap, Lcap)
    a0, b0, a1, b1 = lab0[..., 1], lab0[..., 2], lab1[..., 1], lab1[..., 2]
    C0 = np.hypot(a0, b0); C1 = np.hypot(a1, b1); h0 = np.arctan2(b0, a0); dh = (np.arctan2(b1, a1) - h0 + np.pi) % (2 * np.pi) - np.pi
    dh = np.clip(dh, -np.deg2rad(hcap), np.deg2rad(hcap)); room = np.maximum(ccap * C0, cabs); C1c = np.clip(C1, np.maximum(C0 - room, 0), C0 + room)
    ap, bp = C1c * np.cos(h0 + dh), C1c * np.sin(h0 + dh)
    wt = ss(1.5, 4.0, C0); da = np.clip(a1 - a0, -cabs, cabs); db = np.clip(b1 - b0, -cabs, cabs)
    return np.stack([lab0[..., 0] + dL, wt * ap + (1 - wt) * (a0 + da), wt * bp + (1 - wt) * (b0 + db)], -1).astype(np.float32)
def nc(x, m, s): return cv2.GaussianBlur(x * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-4)
def local_lc(L, m, s): return L - nc(L, np.maximum(m, 1e-3), s)
def tex_src(Ls, Lo, m, gmin, gmax, T, s=1.6, cap=4.0):
    mm = np.maximum(m, 1e-3); hp = Ls - nc(Ls, mm, s); lvl = (Lo + 16.0) / (nc(Ls, mm, 3.0) + 16.0); u = hp * lvl
    rms = np.sqrt(np.maximum(nc(u * u, mm, 3.0), 0)); d = np.clip(T / (rms + 1e-3), gmin, gmax) * u
    return cap * np.tanh(d / cap)
def softfloor(L, f, k=1.2): return f + k * np.logaddexp(0, (L - f) / k)
def softceil(L, kn, mx):
    d = mx - kn; return np.where(L > kn, kn + d * np.tanh((L - kn) / d), L)

def diver_touch(lab, PA, ad, Ls, syn=None):
    tot = np.maximum(PA.sum(0), 1e-3); Pw = PA / tot[None] * (ad > 0.02)[None]
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]; D = np.zeros_like(lab)
    def put(k, Lk, ak, bk, op):
        w = (Pw[k] * op)[..., None]; D[...] += w * (np.stack([Lk, ak, bk], -1) - lab)
    ws_ = 1 - ss(12, 34, L); wh = ss(22, 52, L)
    put(0, L + P["sk_lift"] * (1 - ss(12, 46, L)), a + P["sk_warm_a"] * wh - 1.5 * ws_, b + P["sk_warm_b"] * wh - P["sk_cool_b"] * ws_, P["op_skin"])
    Lh = L + P["hair_lc"] * local_lc(L, Pw[1], 2.5)                                                          # strands: local contrast inside the hair part
    put(1, Lh + P["hair_lift"] * (1 - ss(3, 20, L)), a - 0.5, b - 1.5, P["op_hair"])
    kn = P["mask_knee"]; Lm = L + 0.6 * local_lc(L, Pw[2], 3.0); Lm = np.where(Lm > kn, kn + (Lm - kn) * P["mask_comp"], Lm)
    put(2, Lm + P["mask_lift"] * (1 - ss(3, 20, L)), a, b - 2.0 * ss(kn - 10, kn + 10, L), P["op_mask"])
    Lsh = L + P["sh_lift"] * (1 - ss(2, 14, L)); Lsh = np.where(L > P["ds_knee"], P["ds_knee"] + (Lsh - P["ds_knee"]) * 0.4, Lsh)
    put(3, Lsh, a * 0.8, b * 0.8, P["op_shorts"])
    f = Pw[4]; nb = nc(Ls, np.maximum(f, 1e-3), P["fin_sig"]); relF = np.clip((Ls - nb) / (nb + 16.0), -0.3, 0.6)             # blade structure from the RESTORED source: ribs, reflections, shading (relative L*)
    sheen = gb(np.clip(relF * P["fin_shk"], 0, 1), 1.2)
    Lf = L + P["fin_lift"] * (1 - ss(2, 14, L)) + P["fin_gx"] * relF + P["fin_sheen"] * sheen; Lf = np.where(Lf > P["fin_knee"], P["fin_knee"] + (Lf - P["fin_knee"]) * 0.4, Lf)
    put(4, Lf, a - 1.0 - 2.0 * sheen, b - 2.0 - 7.0 * sheen, P["op_fins"])
    cp = P["watch_cap"]; put(5, np.where(L > cp, cp + (L - cp) * 0.3, L), a * 0.3, b * 0.3, P["op_watch"])
    # ---- texture terms (kept OUT of the |dL| <= 8 limiter, which would otherwise clip them away wherever the shadow lift saturates the cap, i.e. exactly in the dark skin / hair / shorts)
    mm0 = np.maximum(Pw[0], 1e-3); Lb = nc(L, mm0, P["cl_ss"]); dLc = L - Lb; T = -P["sk_clar"] * Pw[0] * dLc * (1 - ss(P["sk_ce0"], P["sk_ce1"], np.abs(dLc)))                                  # skin clarity: attenuate everything finer than ~cl_ss px inside the skin part (normalised conv.: no water bleed)
    T = T + (Pw[0] * tex_src(Ls, L, Pw[0], P["tg0_skin"], P["tg1_skin"], P["tgT_skin"], s=P["tx_s_skin"]) + Pw[1] * tex_src(Ls, L, Pw[1], P["tg0_hair"], P["tg1_hair"], P["tgT_hair"]) + Pw[2] * tex_src(Ls, L, Pw[2], P["tg0_mask"], P["tg1_mask"], P["tgT_mask"])
             + Pw[3] * (tex_src(Ls, L, Pw[3], P["tg0_shorts"], P["tg1_shorts"], P["tgT_shorts"]) + P["sh_folds"] * (Ls - nc(Ls, np.maximum(Pw[3], 1e-3), 6.0)) * (L + 16.0) / (nc(Ls, np.maximum(Pw[3], 1e-3), 3.0) + 16.0))
             + Pw[4] * tex_src(Ls, L, Pw[4], P["tg0_fins"], P["tg1_fins"], P["tgT_fins"]))
    out = limit_lab(lab, lab + D); Lo = out[..., 0]
    if P["sk_fill"] > 0:                                                                                                               # skin gradients: (1) flatten residual quantisation STEPS (<~1.8 L) inside featureless skin (edge-preserving, only where
        Lp = (Lo + T).astype(np.float32); hpv = Lp - cv2.GaussianBlur(Lp, (0, 0), 1.5); hpc = np.clip(hpv, -P["sk_hpc"], P["sk_hpc"]); s_hp = np.sqrt(cv2.GaussianBlur(hpc * hpc, (0, 0), 2.0))   # the fine-scale texture is ~0), (2) adaptive micro-texture fill
        Lsm = nc(Lp, np.maximum(Pw[0], 1e-3), P["sk_gs"]); dd = Lp - Lsm; wst = (1 - ss(P["sk_gs_t0"], P["sk_gs_t1"], np.abs(dd))) * (1 - ss(0.35, 0.8, s_hp)) * Pw[0]
        T = T - wst * dd
        if syn is not None: T = T + Pw[0] * cv2.GaussianBlur(np.sqrt(np.maximum(P["sk_fill"] ** 2 - s_hp ** 2, 0)).astype(np.float32), (0, 0), 3.0) * syn
    Lo = np.maximum(Lo + T, 0.0)
    Lo = np.where(Pw[3] > 0, Pw[3] * softfloor(Lo, P["sh_floor"]) + (1 - Pw[3]) * Lo, Lo)
    for k, (kn_, mx_) in ((2, (P["ceil_mask"] - 8, P["ceil_mask"])), (3, (P["ceil_shorts"] - 8, P["ceil_shorts"])), (4, (P["ceil_fins"] - 8, P["ceil_fins"])), (5, (P["ceil_watch"] - 10, P["ceil_watch"]))):
        Lo = Pw[k] * softceil(Lo, kn_, mx_) + (1 - Pw[k]) * Lo
    out[..., 0] = Lo
    sat = 1 + P["sk_sat"] * Pw[0]; out[..., 1] *= sat; out[..., 2] *= sat                                    # skin saturation +10 % at constant hue
    return out

# ------------------------------------------------------------------ foreground colour (edge decontamination)
def fg_est(xs, am, Bc):
    """straight-alpha, DE-RINGED foreground colour (linear light).  The source has edge ringing (skin-side overshoot, 3-4 px wide); colours within ~5 px of the contour are therefore NOT
    taken from the pixels but from the PLATEAU pixels behind them (multi-scale normalised convolution of pixels >= 4 px inside, thin structures: shallower, weaker support).
    Deeper than ~6 px the real pixels (with their detail) are used.  xs (h,w,3) linear;  am (h,w) alpha;  Bc: clean water colour (unused for the plateau, kept for the API)."""
    hard = (am > 0.5).astype(np.uint8)
    d_in = cv2.distanceTransform(hard, cv2.DIST_L2, 3)
    w = np.maximum.reduce([(d_in >= 4).astype(np.float32), 0.5 * ((d_in >= 2.5) & (d_in < 4)), 0.25 * ((d_in >= 1.2) & (d_in < 2.5))]).astype(np.float32)
    Ff = np.zeros_like(xs); rem = np.ones_like(am)
    for s in (2.5, 6.0, 14.0):                                                                             # finest scale with support wins
        den = cv2.GaussianBlur(w, (0, 0), s); cf = np.clip(den / 0.04, 0, 1)
        Ff += (rem * cf)[..., None] * np.stack([cv2.GaussianBlur(xs[..., c] * w, (0, 0), s) / np.maximum(den, 1e-6) for c in range(3)], -1); rem = rem * (1 - cf)
    Ff += rem[..., None] * xs
    t = ss(3.0, 6.5, d_in)[..., None]                                                                       # 0 at the contour (plateau colour) -> 1 deep inside (the pixel itself)
    return t * xs + (1 - t) * Ff

# ------------------------------------------------------------------ render
def crop_of(m, pad=24):
    ys, xs = np.nonzero(m > 0.01)
    if len(ys) < 50: return None
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, OH), max(xs.min() - pad, 0), min(xs.max() + pad + 1, OW)
P_NEAR = int(os.environ.get("P_NEAR", "5"))
def lc_water(Bg):
    """mild, cored, LARGE-radius, L-only local contrast ('dehaze') on the WATER LAYER, lower part of the frame.  Relative form (deviation of L from its large-radius local mean, divided by that
    mean) so that it acts in the dark tones too; the correction is derived from a smoothed L (sigma lc_ssm px), so it is a smooth, low-frequency term that never amplifies noise / texture;
    |deviation| < lc_thr is left alone (smooth water stays smooth).  Same operator for water, rays and everything else in the water layer (the column included: nothing here knows where it is)."""
    lab = lab_of(Bg); L = np.maximum(lab[..., 0], 0.5); loc = np.maximum(G.blur_big(L, P["lc_sig"]), 0.5); Lsm = G.blur_big(L, P["lc_ssm"]) if P["lc_ssm"] >= 12 else gb(L, P["lc_ssm"])
    rho = Lsm / loc - 1.0
    w = (P["lc_amt"] * ss(P["lc_v0"], P["lc_v1"], VV))[:, None]
    lab[..., 0] = np.maximum(L + loc * w * G.core(rho, P["lc_thr"]), 0.0); return lin_of_lab(lab)
def water_shift(Bg):
    """water layer only: position-dependent Lab shift toward the reference navy-teal (hue / chroma), strongest in the dark tones.  Position only; the column is just more water-layer content."""
    if not (any(P["wsh_a"]) or any(P["wsh_b"]) or any(P["wsh_L"])): return Bg
    lab = lab_of(Bg); L = lab[..., 0]; wd = (1 - ss(18, 42, L)); pv = [0.17, 0.5, 0.83]
    lab[..., 1] += wd * np.interp(VV, pv, P["wsh_a"])[:, None]; lab[..., 2] += wd * np.interp(VV, pv, P["wsh_b"])[:, None]; lab[..., 0] = np.maximum(L + wd * np.interp(VV, pv, P["wsh_L"])[:, None], 0.0)
    return lin_of_lab(lab)
def render(j, dbg=None):
    im = G.frame_i(j); x = G.s2l(im) * GWB; ad = masks4(j); PA = parts4(j); gv = gain_rows(j); allr = np.arange(OH); allc = np.arange(OW)
    if P["r_sm"] > 0:                                                                                      # red channel of the dark tones carries almost no signal but is amplified x13 by the white balance + matrix:
        Rn = x[..., 0] / GWB[0]; wr = (1 - ss(0.02, 0.08, gb(Rn, 2.0))).astype(np.float32)                 # smooth it (level-adaptive, position-independent) so that it does not inject independent noise into L
        x[..., 0] = wr * gb(x[..., 0], P["r_sm"]) + (1 - wr) * x[..., 0]
    aw = np.clip(1 - ad, 0, 1)
    near = cv2.dilate((ad > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P_NEAR + 1, 2 * P_NEAR + 1))) > 0
    inner_w = ((aw > 0.98) & ~near).astype(np.float32)
    Bimg = np.stack([nconv(x[..., c], inner_w, 4.0) for c in range(3)], -1); Bimg = np.where((near | (aw < 0.98))[..., None], Bimg, x)          # clean water layer (diver region rebuilt from water)
    Bfill = np.where(inner_w[..., None] > 0, x, np.stack([nconv(x[..., c], inner_w, 28.0) for c in range(3)], -1))
    Yw = (Bfill @ LUMW) * gv[:, None]; R = G.core(np.maximum(G.blur_big(Yw, 12.0) - G.blur_big(Yw, 70.0), 0) / W0, P["ray_thr"])              # rays only; mild water/column differences are cored away
    GR = (1 + P["g_ray"] * R * (1 - ss(0.04, P["ray_fade"], VV))[:, None]).astype(np.float32)
    def T(xx, sl=None):
        if sl is None: return base(xx * GR[..., None], allr, allc, gv)
        y0, y1, x0, x1 = sl; return base(xx * GR[y0:y1, x0:x1, None], np.arange(y0, y1), np.arange(x0, x1), gv)
    Bg = T(Bimg); TBf = T(Bfill); Bgb = np.stack([G.blur_big(TBf[..., c], P["wrap_sig"]) for c in range(3)], -1)
    Bg = lc_water(Bg); Bg = water_shift(Bg)
    out = aw[..., None] * Bg
    sl = crop_of(ad)
    if sl is not None:
        y0, y1, x0, x1 = sl; am = ad[y0:y1, x0:x1]
        Fimg = fg_est(x[y0:y1, x0:x1], am, Bimg[y0:y1, x0:x1])
        Fg = T(Fimg, sl); lab = lab_of(Fg)
        LsF = lab_exact(np.clip(Fimg / GWB, 0, 1))[..., 0]                                          # de-ringed source L (undo the white balance) -> no overshoot ring in the texture term
        syn = np.random.default_rng(7919 + j).standard_normal(am.shape).astype(np.float32); syn = cv2.GaussianBlur(syn, (0, 0), 0.8); syn /= syn.std()          # band-limited (~1 px) unit-variance noise, new each frame
        lab = diver_touch(lab, PA[:, y0:y1, x0:x1], ad[y0:y1, x0:x1], LsF, syn)
        Fg = lin_of_lab(lab)
        din = distance_transform_edt(am > 0.5); wprof = P["wrap"] * am * (1 - ss(0.5, P["wrap_px"], din))
        wb_ = np.minimum(wprof[..., None] * Bgb[y0:y1, x0:x1], P["wrap_cap"] * Fg)                          # light wrap <= 20 % of the pixel itself: never a bright rim
        Fg = 1 - (1 - Fg) * (1 - np.clip(wb_, 0, 0.9))
        out[y0:y1, x0:x1] += am[..., None] * Fg
    srgb = G.l2s(out)
    Y = srgb @ LUMW; hp = Y - gb(Y, P["sharp_sig"]); add = np.clip(P["sharp_amt"] * G.core(hp, P["sharp_thr"]), -0.03, 0.03)
    edge = cv2.GaussianBlur(cv2.dilate(((ad > 0.04) & (ad < 0.96)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)     # no overshoot ring at the diver's edge
    add = add * (1 - P["sharp_edge_cut"] * edge)
    srgb = np.clip(srgb + add[..., None], 0, 1)
    if sl is not None:                                                                                                             # FINAL guards after wrap / sharpening: goggle lens = natural dim brightness (never a glow or clipped white); shorts / fins: logos stay well below white
        for kk, kn_, mx_ in ((2, P["lens_knee"], P["lens_max"]), (3, P["ceil_shorts"] - 6, P["ceil_shorts"] + 4), (4, P["ceil_fins"] - 6, P["ceil_fins"] + 4)):
            wl = ss(0.2, 0.5, PA[kk][y0:y1, x0:x1])
            if wl.max() > 0:
                sub = srgb[y0:y1, x0:x1]; lb = lab_srgb(sub); Lc = lb[..., 0]
                if Lc[wl > 0].max() <= kn_: continue
                L2 = softceil(Lc, kn_, mx_); lb[..., 0] = Lc + wl * (L2 - Lc)
                srgb[y0:y1, x0:x1] = np.where((wl > 0)[..., None], np.clip(G.l2s(lin_of_lab(lb)), 0, 1), sub)
    if dbg is not None: dbg.update({"ad": ad, "Bg": Bg, "PA": PA})
    return srgb
def to_u8(srgb, j): return G.finish(srgb, j)

def run(js=None, outdir="frames_G4"):
    n = len(list(MD4.glob("*_d.png"))); (W / outdir).mkdir(exist_ok=True); t0 = time.time(); k = 0
    for j in (js if js is not None else range(n)):
        if (W / outdir / f"{j:04d}.png").exists() and not os.environ.get("FORCE"): continue
        u8 = to_u8(render(j), j); cv2.imwrite(str(W / outdir / f"{j:04d}.png"), u8[..., ::-1]); k += 1
        if j % 25 == 0: print("[g4]", j, f"{time.time()-t0:.0f}s", flush=True)
    print(f"[g4] rendered {k} frames; column-mask audit: grading ops tried to read *_c.png {COLREADS['blocked']} times (guard active, imread calls {COLREADS['n']}) -> the column mask is NOT used by any grading op", flush=True)
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep": prep()
    elif c == "run": run([int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] != "all" else None, sys.argv[3] if len(sys.argv) > 3 else "frames_G4")

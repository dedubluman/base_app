"""Correction-pass grade (v2). Deterministic float32 per-pixel maths; SAM 3.1 masks drive selective, class-based adjustments.
ALL class colours live in CLASSES (CIELAB tables: source-luma -> L*, a*, b*) and PARAMS; edit them there only."""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
smooth = lambda t: t * t * (3 - 2 * t)
# ---------------------------------------------------------------- parameter table
PARAMS = dict(
    gain_top=(1.52, 1.14, 0.87), gain_bot=(1.0, 0.64, 0.55),           # water gains, top -> bottom (R,G,B)
    curve=[(0, 0), (0.10, 0.05), (0.22, 0.145), (0.36, 0.31), (0.48, 0.49), (0.62, 0.65), (0.80, 0.82), (1, 1)],
    chroma_sigma=3.0, deblock=0.7, deblock_r=5, deblock_eps=3e-4,
    clarity=0.30, clarity_sigma=18, mid_sigma=70, mid_amount=0.10,
    water_detail=0.90,                                                     # HF governor (sigma 1.2 px) on the water: keeps sand grain
    # broad water gradient: NOT tied to any object mask. lf = sigma-150 blur of the footage luma with objects inpainted
    lf_sigma=150, lf_pow=0.6, vert=0.10, diag=0.05, vig=0.38,
    ring_px=16,                                                            # bg luma/chroma ratio is inpainted this far from objects (fringe control)
    col_amount=0.93, col_local=0.25,
    detail=dict(capital=1.1, shaft=0.80, base=0.80),
    base_centre=0.55, base_k=2.2, foot_warm=(8.0, 7.0), foot_px=70,        # bronze ring (da*, db*) around the column foot
    matte_erode_px=2, matte_feather_px=1.1,
    far_haze=dict(far_frag=0.25, slab=0.25, bowl=0.15), far_lum=0.6,
)
# per-class object colour spec (CIELAB). L/a/b = class medians sampled from the reference photo; the object's own luminance relief and
# chroma variation come from the ORIGINAL pixels:  L = L0 + 108*(k_lo*dY- + k_hi*dY+) + relL*rel,  a = a0 + ga*(a_src - a_mean) (+ accents)
SPEC = dict(
    frag=dict(L=43, a=5.0, b=22.0, k_lo=5.0, k_hi=4.0, cap_lo=13.0, cap_hi=12.0, relL=6.0, ga_pos=2.5, ga_neg=0.8, gb=1.2, rel_a=2.5, rel_b=2.0, a_cap=10.0),
    amph=dict(L=15, a=-5.0, b=11.0, k_lo=3.0, k_hi=1.5, cap_lo=8.0, cap_hi=5.0, relL=3.5, ga_pos=2.0, ga_neg=1.3, gb=1.0, rel_a=2.0, rel_b=1.5, a_cap=4.0),
)
VAR = {"sculpt_r": (1.5, 1.0, 1.0), "sculpt_ul": (-2.0, -1.0, -1.5), "amph_l": (1.5, 0.5, 0.0), "pile": (0.0, 0.0, 0.0),
       "far_frag": (-2.5, -1.0, -1.5), "block": (1.0, -1.5, -2.0), "slab": (-1.0, 0.5, 0.5), "bowl": (0.5, 0.0, 0.0)}
# column class tables (src luma, L*, a*, b*)
CLASSES = dict(
    capital=[(0.30, 72, -3, 29), (0.45, 76, -3, 30), (0.56, 81, -3, 32), (0.64, 85, -3, 33), (0.71, 89, -3, 33), (0.80, 93, -3, 30), (0.92, 97, -2, 22)],
    shaft=[(0.30, 17, -17, 8), (0.40, 25, -21, 10), (0.47, 31, -24, 12), (0.52, 37, -23, 14), (0.57, 45, -19, 18), (0.64, 56, -12, 26)],
    base=[(0.38, 24, -26, 0), (0.48, 33, -29, 2), (0.54, 39, -30, 3), (0.60, 43, -29, 4), (0.68, 48, -27, 5)],
)
def _lab2rgb(L, a, b): return cv2.cvtColor(np.float32([[[L, a, b]]]), cv2.COLOR_LAB2RGB)[0, 0]
TABLES = {k: [(y, tuple(float(c) for c in _lab2rgb(L, a, b))) for y, L, a, b in v] for k, v in CLASSES.items()}
GROUPS = dict(frag=["sculpt_r", "sculpt_ul"], amph=["amph_l", "pile"])
FAR = dict(far_frag="frag", slab="frag", bowl="amph")
ALL_OBJ = GROUPS["frag"] + GROUPS["amph"] + list(FAR)
_X = np.linspace(0, 1, 4097); _CURVE = PchipInterpolator(*zip(*PARAMS["curve"]))(_X).astype(np.float32)
def apply_curve(y): return np.interp(y, _X, _CURVE).astype(np.float32)
def gmap(y, name):
    t = TABLES[name]; xs = [r[0] for r in t]; out = np.empty(y.shape + (3,), np.float32)
    for c in range(3): out[..., c] = np.interp(y, xs, [r[1][c] for r in t])
    return out
def rgb2lab(x): return cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_RGB2LAB)
def lab2rgb(x): return cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_LAB2RGB)
def gf(x, s): return cv2.GaussianBlur(x, (0, 0), s)
def _guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1); mI, mp = cv2.blur(I, k), cv2.blur(p, k); cov = cv2.blur(I * p, k) - mI * mp
    var = cv2.blur(I * I, k) - mI * mI; a = cov / (var + eps); b = mp - a * mI; return cv2.blur(a, k) * I + cv2.blur(b, k)
def norm_fill(x, m, s):
    """inpaint x where m>0 from its surroundings (normalised convolution)."""
    k = 1 - m; num = gf(x * (k if x.ndim == 2 else k[..., None]), s); den = np.maximum(gf(k, s), 1e-3)
    return num / (den if x.ndim == 2 else den[..., None])
def hf_gov(x, k, s):  # scale the high-frequency part (sigma s) of x by k
    lp = gf(x, s); return lp + k * (x - lp)
def column_weights(ys, ac):
    h = ys.shape[0]; yy, _ = np.nonzero(ac > .5)
    if len(yy) < 50: return None
    y0, y1 = yy.min(), yy.max(); yr = ((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0))[:, None]
    wr = smooth(np.clip((gf(ys, 3) - 0.58) / 0.07, 0, 1)) * (yr < 0.40); wc = np.maximum(wr, smooth(np.clip((gf(wr, 10) - 0.25) / 0.30, 0, 1)) * (yr < 0.40)) * (ac > .3); wb = smooth(np.clip((yr - 0.70) / 0.10, 0, 1)) * (1 - wc)
    return wc, np.clip(1 - wc - wb, 0, 1), wb
def compute_stats(rgb, al):
    """per-frame mean source luma of every object (+ column base); the caller smooths these over time."""
    ys = rgb @ LUMA; st = {"mo": {}, "mb": None}
    for n in ALL_OBJ:
        a = al.get(n); st["mo"][n] = float((ys * a).sum() / a.sum()) if a is not None and a.sum() >= 30 else None
    ac = al.get("column")
    if ac is not None:
        w3 = column_weights(ys, ac)
        if w3 is not None and (ac * w3[2]).sum() > 1: st["mb"] = float((ys * ac * w3[2]).sum() / (ac * w3[2]).sum())
    return st
def _bbox(a, pad=14, thr=0.01):
    ys, xs = np.nonzero(a > thr)
    if len(ys) == 0: return None
    return slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1)

def _ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def grade_obj(out, rgb_d, ys, a_full, name, cls, mo, p, s, haze=None, bgl=None):
    """Object grade: hue/chroma change only. Luminance relief and chroma variation come from the original pixels (never a flat fill).
    Edge band pixels are replaced by interior values before grading (no pale fringe); matte = eroded + feathered refined alpha."""
    bb = _bbox(a_full, pad=int(20 * s) + 8)
    if bb is None or mo is None: return
    sp = SPEC[cls]; vL, va, vb = VAR.get(name, (0, 0, 0)); a_t = a_full[bb]; src = rgb_d[bb]; y = ys[bb]
    m_in = cv2.erode(a_t, _ell(max(2, int(round(4 * s))))); wi = m_in > .5
    if wi.sum() < 20: return
    bad = np.clip(1 - gf(m_in, 1.0), 0, 1); bw = np.clip(a_t - gf(m_in, 1.0), 0, 1)[..., None]
    lab = rgb2lab(src); labf = norm_fill(lab, bad, 3 * s + 1); yf = norm_fill(y, bad, 3 * s + 1)
    lab = lab * (1 - bw) + labf * bw; y = np.minimum(y, y * (1 - bw[..., 0]) + yf * bw[..., 0]) if True else y
    am, bm = float(lab[..., 1][wi].mean()), float(lab[..., 2][wi].mean())
    dY = y - mo; rel = np.clip((gf(y, 14 * s + 1e-3) - mo) * 9.0, -1, 1)
    da = np.clip(lab[..., 1] - am, -10, 10); db = np.clip(lab[..., 2] - bm, -10, 10)
    a = sp["a"] + va + np.where(da > 0, sp["ga_pos"] * da, sp["ga_neg"] * da) + sp["rel_a"] * rel
    b = sp["b"] + vb + sp["gb"] * db + sp["rel_b"] * rel
    a = np.minimum(a, sp["a_cap"])
    cap = (sp["cap_lo"], sp["cap_hi"]) if haze is None else (6.0, 6.0)
    dLr = 108.0 * (sp["k_lo"] * np.minimum(dY, 0) + sp["k_hi"] * np.maximum(dY, 0))            # original relief, amplified, softly capped (tanh)
    dLr = np.where(dLr < 0, -cap[0] * np.tanh(-dLr / cap[0]), cap[1] * np.tanh(dLr / cap[1]))
    if haze is None:
        L = sp["L"] + vL + dLr + sp["relL"] * rel
    else:                                                                                   # far object: water luminance + mild class correction + the object's own relief
        lb = rgb2lab(out[bb]); wf = cv2.erode(a_t, _ell(max(3, int(round(8 * s))))) > .5; wf = wf if wf.sum() > 20 else wi     # deep interior only (the rim of `out` is inpainted water)
        Lm = float(lb[..., 0][wf].mean()); L = Lm + p["far_lum"] * (sp["L"] + vL - Lm) + dLr
        cm_a, cm_b = float(lb[..., 1][wf].mean()), float(lb[..., 2][wf].mean()); a = (1 - haze) * a + haze * cm_a; b = (1 - haze) * b + haze * cm_b
    new = lab2rgb(np.stack([np.clip(L, 2, 98), a, b], -1))
    a_c = gf(cv2.erode(a_t, _ell(int(p["matte_erode_px"]))), p["matte_feather_px"] * s + .3)
    out[bb] = out[bb] * (1 - a_c[..., None]) + new * a_c[..., None]

def grade(rgb, al, p=PARAMS, stats=None):
    h, w, _ = rgb.shape; s = h / 1920.0; st = stats or compute_stats(rgb, al)
    ys0 = rgb @ LUMA
    rgb = ys0[..., None] + gf(rgb - ys0[..., None], p["chroma_sigma"] * s + 1e-3)       # chroma-only smoothing (kills 8x8 colour blocks)
    allm = np.zeros((h, w), np.float32)
    for n in ["column"] + ALL_OBJ:
        if al.get(n) is not None: allm = np.maximum(allm, al[n])
    objm = cv2.dilate(allm, np.ones((9, 9), np.uint8))
    yf = _guided(ys0, ys0, max(2, int(round(p["deblock_r"] * s))), p["deblock_eps"])
    rgb_d = rgb + ((yf - ys0) * (1 - objm) * p["deblock"])[..., None]
    ys = rgb_d @ LUMA
    # ---------------- water / background
    t = smooth(np.linspace(0, 1, h, dtype=np.float32))[:, None, None]
    g = np.array(p["gain_top"], np.float32) * (1 - t) + np.array(p["gain_bot"], np.float32) * t
    bg = rgb_d * g; yb = bg @ LUMA; y2 = apply_curve(yb); bg = bg * (y2 / np.maximum(yb, 1e-4))[..., None]
    big = cv2.dilate(allm, np.ones((15, 15), np.uint8)); yfill = y2 * (1 - big) + norm_fill(y2, big, 12 * s + 1) * big
    yblur = gf(yfill, p["clarity_sigma"] * s + 1e-3); bg = bg * (1 + p["clarity"] * np.clip((yfill - yblur) / np.maximum(yblur, .05), -.6, .6))[..., None]
    ym = gf(yfill, p["mid_sigma"] * s + 1e-3); bg = bg * (1 + p["mid_amount"] * np.clip((yfill - ym) / np.maximum(ym, .05), -.5, .5))[..., None]
    yl = bg @ LUMA                                                                         # split-tone: deeper petrol teal in darks
    sh = (1 - smooth(np.clip(yl / .38, 0, 1)))[..., None]; hi = smooth(np.clip((yl - .25) / .35, 0, 1))[..., None]
    bg = bg * (1 + sh * (np.array([.97, .98, 1.03], np.float32) - 1)) * (1 + hi * (np.array([1.0, 1.02, .99], np.float32) - 1))
    # broad gradient from LARGE-SCALE footage luminance (objects inpainted, sigma>=150 px) + gentle diagonal/vertical falloff + corner vignette; no mask-derived term
    lf = gf(norm_fill(ys0, cv2.dilate(allm, np.ones((31, 31), np.uint8)), 20 * s + 1), p["lf_sigma"] * s + 1e-3); lf = np.clip(lf / max(float(np.median(lf)), 1e-3), .6, 1.5)
    Y, Xg = np.mgrid[0:h, 0:w].astype(np.float32); yy, xx = Y / h, Xg / w
    r = np.sqrt(((xx - .5) * .56) ** 2 + (yy - .5) ** 2)
    f = lf ** p["lf_pow"] * (1 + p["vert"] * (.5 - yy) + p["diag"] * (.5 - (xx * .5 + yy * .5))) * (1 - p["vig"] * smooth(np.clip((r - .22) / .45, 0, 1)))
    bg = bg * f[..., None]
    bg = hf_gov(bg, p["water_detail"], 1.2 * s + .3)
    # fringe control: within ring_px of any object the LOW-frequency part (luma + chroma) of the water is inpainted from the water further away
    # (the source has a bright haze/ringing rim next to objects); the high-frequency grain of the sand is kept.
    ringk = int(p["ring_px"] * 2 * s) | 1
    ring = np.clip(gf(cv2.dilate(allm, np.ones((ringk, ringk), np.uint8)), 1.5 * s + .5), 0, 1)
    lp = gf(bg, 4 * s + .5); bg = bg + ring[..., None] * (norm_fill(lp, np.clip(ring * 1.5, 0, 1), 6 * s + 1) - lp)
    k2 = int(12 * s) | 1; ring2 = np.clip(gf(cv2.dilate(allm, np.ones((k2, k2), np.uint8)), 1.2 * s + .4), 0, 1)       # 6 px band: no source rim / ringing at all
    bg = bg * (1 - ring2[..., None]) + norm_fill(bg, np.clip(ring2 * 1.5, 0, 1), 3 * s + 1) * ring2[..., None]
    out = bg
    # ---------------- column
    ac = al.get("column")
    if ac is not None:
        w3 = column_weights(ys, ac)
        if w3 is not None:
            wc, ws, wb = w3; sblur = gf(ys, 5 * s + 1e-3); mb = st["mb"] if st["mb"] is not None else .5
            ylc = np.clip(ys + p["col_local"] * (ys - sblur), 0, 1)
            ylb = np.clip(p["base_centre"] + p["base_k"] * (ys - mb) + p["col_local"] * (ys - sblur), .36, .68)
            cap = hf_gov(gmap(ylc, "capital"), p["detail"]["capital"], 1.2 * s + .3)
            sha = hf_gov(gmap(ylc, "shaft"), p["detail"]["shaft"], 1.2 * s + .3)
            bas = hf_gov(gmap(ylb, "base"), p["detail"]["base"], 1.2 * s + .3)
            d = cv2.distanceTransform((ws < .5).astype(np.uint8), cv2.DIST_L2, 3); wd = np.clip(1 - d / (p["foot_px"] * s), 0, 1) ** 2 * wb
            lab = rgb2lab(bas); lab[..., 1] += p["foot_warm"][0] * wd; lab[..., 2] += p["foot_warm"][1] * wd; bas = lab2rgb(lab)
            cm = cap * wc[..., None] + sha * ws[..., None] + bas * wb[..., None]
            out = out * (1 - ac[..., None] * p["col_amount"]) + cm * (ac[..., None] * p["col_amount"])
    # ---------------- fragments / amphorae: hue+chroma only, relief + chroma variation from the original
    for grp, names in GROUPS.items():
        for n in names:
            if al.get(n) is not None and al[n].sum() >= 50: grade_obj(out, rgb_d, ys, al[n], n, grp, st["mo"].get(n), p, s)
    for n, cls in FAR.items():                                                              # far / low-contrast objects: class chroma with depth haze
        if al.get(n) is not None and al[n].sum() >= 30: grade_obj(out, rgb_d, ys, al[n], n, cls, st["mo"].get(n), p, s, haze=p["far_haze"][n])
    return np.clip(out, 0, 1)

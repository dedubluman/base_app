"""Secondaries (soft qualifiers keyed from the ORIGINAL, coarse SAM windows only limit WHERE a qualifier may act; edges come from the image).
 cap   : bright (L) qualifier  -> warm antique gold offset in Lab (keeps texture)
 shaft : dark (L) qualifier in column window -> slight olive offset
 dark  : dark (L) qualifier in fragment/amphora windows -> hue rotation <= 25 deg, sat/luma change within +-10%
Qualifier source = original Lab L, pre-blurred sigma 2.5; softness = wide smoothstep ramps; no hard thresholds."""
import sys, json; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from p3.color import *; from p3.rd import *
SEC = dict(
    win_dilate=32, win_feather=11, key_sigma=2.5, matte_sigma=1.5,
    cap_lo=62.0, cap_hi=73.0, cap_h=0.30, cap_ramp=45, cap_close=9, cap_blur=3.0, cap_dL=-1.0, cap_da=15.0, cap_db=16.0, cap_L_soft=78.0,
    shaft_lo=50.0, shaft_hi=60.0, shaft_dL=-3.0, shaft_da=2.0, shaft_db=-1.0,
    dark_lo=52.0, dark_hi=63.0, dark_rot=-22.0, dark_sat=0.92, dark_lum=0.97,
)
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def ss(x, lo, hi): t = np.clip((x - lo) / (hi - lo), 0, 1); return t * t * (3 - 2 * t)
def window(m, p):
    d = cv2.dilate((m > .5).astype(np.uint8), ell(int(p["win_dilate"]))).astype(np.float32)
    return cv2.GaussianBlur(d, (0, 0), p["win_feather"])
def windows(ctx, p=SEC):
    """ctx: dict of full-res float masks {'column','sculpt_r','sculpt_ul','amph_l','pile'} (any may be None)."""
    out = {}
    out["col"] = window(ctx["column"], p) if ctx.get("column") is not None else None
    for g, ns in (("frag", ["sculpt_r", "sculpt_ul"]), ("amph", ["amph_l", "pile"])):
        ms = [ctx[n] for n in ns if ctx.get(n) is not None and ctx[n].sum() > 30]
        out[g] = window(np.maximum.reduce(ms), p) if ms else None
    return out
def mattes(x, ctx, p=SEC):
    """qualifier mattes (full frame, 0..1) from the ORIGINAL x float rgb"""
    L = rgb2lab_cv(cv2.GaussianBlur(x, (0, 0), p["key_sigma"]))[..., 0]; Wd = windows(ctx, p); m = {}
    zero = np.zeros(L.shape, np.float32)
    wc = Wd["col"] if Wd["col"] is not None else zero
    qc = ss(L, p["cap_lo"], p["cap_hi"])
    if p["cap_close"] > 0: qc = cv2.dilate(qc, ell(p["cap_close"] // 2)); qc = cv2.erode(qc, ell(p["cap_close"] // 2))      # gray closing: fills dark pits (matte clean-up)
    cm = ctx.get("column"); vcut = np.ones(L.shape[0], np.float32)
    if cm is not None and (cm > .5).any():                        # coarse vertical window: capital is the upper part of the column only (keeps sand near the base untouched)
        yy = np.nonzero((cm > .5).any(1))[0]; ycut = yy.min() + p["cap_h"] * (yy.max() - yy.min()); vcut = 1 - ss(np.arange(L.shape[0], dtype=np.float32), ycut - p["cap_ramp"] / 2, ycut + p["cap_ramp"] / 2)
    m["cap"] = cv2.GaussianBlur(qc, (0, 0), p["cap_blur"]) * wc * vcut[:, None]
    m["shaft"] = (1 - ss(L, p["shaft_lo"], p["shaft_hi"])) * wc
    wd = np.maximum(Wd["frag"] if Wd["frag"] is not None else zero, Wd["amph"] if Wd["amph"] is not None else zero)
    m["dark"] = (1 - ss(L, p["dark_lo"], p["dark_hi"])) * wd
    for k in m: m[k] = cv2.GaussianBlur(m[k], (0, 0), p["matte_sigma"]) if p["matte_sigma"] > 0 else m[k]
    return m
def rgb2lab_cv(x): return cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2LAB)
def lab_cv2rgb(l): return cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2RGB)
def apply(P, x, ctx, p=SEC, mt=None):
    """P: primary output float rgb (HxWx3); x: original float rgb; returns graded float rgb"""
    m = mt if mt is not None else mattes(x, ctx, p)
    act = np.maximum.reduce([m["cap"], m["shaft"], m["dark"]]) > 0.002
    ys, xs = np.nonzero(act)
    if len(ys) == 0: return P
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; sl = (slice(y0, y1), slice(x0, x1))
    lab = rgb2lab_cv(P[sl]); L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]; q = {k: v[sl] for k, v in m.items()}
    # shaft olive offset
    L = L + q["shaft"] * p["shaft_dL"]; a = a + q["shaft"] * p["shaft_da"]; b = b + q["shaft"] * p["shaft_db"]
    # dark structure (fragments / amphoras): rotate hue (towards olive/umber), mild sat + luma change
    th = np.deg2rad(p["dark_rot"]) * q["dark"]; c, s = np.cos(th), np.sin(th); sat = 1 + (p["dark_sat"] - 1) * q["dark"]
    a, b = (a * c - b * s) * sat, (a * s + b * c) * sat; L = L * (1 + (p["dark_lum"] - 1) * q["dark"])
    # capital gold
    L = L + q["cap"] * p["cap_dL"]; a = a + q["cap"] * p["cap_da"]; b = b + q["cap"] * p["cap_db"]
    k = p["cap_L_soft"]; L = np.where(L > k, k + 9 * np.tanh((L - k) / 9), L)
    rgb0 = lab_cv2rgb(np.stack([L, a, b], -1)); ov = np.maximum(rgb0.max(2) - 0.965, 0); sc = np.clip(1 - 9 * ov, 0.3, 1)      # gamut-aware: desaturate only near the clip point
    if (sc < 1).any(): rgb0 = lab_cv2rgb(np.stack([L, a * sc, b * sc], -1))
    out = P.copy(); out[sl] = np.clip(rgb0, 0, 1); return out
def context(i):
    return {n: mask(n, i) for n in ("column", "sculpt_r", "sculpt_ul", "amph_l", "pile")}

"""Masked skin pass (v2): luminance from the scene grade, chroma from a skin model.

Measured on the reference stills (see notes in README): the skin region is
bimodal. Sunlit skin (shoulders, arm tops) is restored to warm peach/tan by
the colourist (Lab a 8-14, b 15-21, hue 58-64 deg); skin in shade (face, chest
facing the camera) has essentially no red signal (R ~ 0.01-0.02 in the source)
and stays dark and cool.  The brief asks for skin that does not turn cyan or
green, so here:

  * LUMINANCE of every skin pixel = luminance of the water/scene grade at that
    pixel (already matched to the references, incl. exposure normalisation
    and the vignette), so skin sits in the scene's tonal range and keeps its
    source texture; nothing is smoothed or lifted separately.
  * CHROMA
      lit skin    : adaptive white balance (linear-light gains, Y preserving)
                    that moves the frame's lit-skin median chromaticity to the
                    target (a,b) = (11,17.5); per-pixel variation is kept.
      shaded skin : the source chroma is noise, so a muted neutral-warm
                    (a,b) = (7,11) is used instead.
      the two are blended by a smooth reliability weight r(Y/Y_lit); a little
      of the scene grade's own chroma is mixed back in (0% lit .. 20%
      shaded) so skin belongs to the water around it (no cut-out look).
  * lit pixels whose white-balanced chroma is far from the skin cluster (lens
    reflections, bubbles) are not skin and fall back to the water grade.
  * the red channel is noisy after the white-balance gain, so lit chroma is
    smoothed with an edge-preserving filter; lightness is never filtered.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

from uwskin.skin import LUMA, lin2srgb, srgb2lin

TARGET_AB = (9.0, 16.0)       # mean of the reference stills (7.0,14.9) and (10.7,17.3)
SHADE_AB = (7.0, 11.0)
R_LO, R_HI = 0.25, 0.70       # reliability ramp on Y / Y_lit
MIX_LIT, MIX_SHADE = 0.0, 0.2
GATE_LO, GATE_HI = 10.0, 24.0   # lit pixels whose white-balanced chroma is this far (Lab a,b) from the skin target
                                 # are not skin (lens reflections, bubbles): they fall back to the water grade
L_LIFT_TO, L_LIFT_K, L_LIFT_MAX = 52.0, 0.5, 10.0   # gentle lift of lit skin in dark shots
C_REF_L, C_EXP, C_MIN = 60.0, 0.9, 0.45           # chroma falls with lightness (natural skin gets less saturated as it darkens)
NEUTRAL_K = 0.25                                  # gated-out highlights (speculars, particles) keep this fraction of the skin chroma


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def lab_to_lin(L, a, b):
    rgb = lab2rgb(np.array([[[L, a, b]]], np.float64))[0, 0]
    return srgb2lin(rgb.astype(np.float32))


def frame_stats(rgb, skin, lit_pct=80, min_lit=250):
    """Robust per-frame statistics from SOURCE pixels (linear light).
    y_lit: luminance of lit skin. med_lin: mean linear RGB of the lit band
    (Y in [0.7,1.5] x y_lit ... trimmed). Returns None when there is no lit skin."""
    lin = srgb2lin(rgb)
    y = cv2.GaussianBlur(lin, (0, 0), 1.2) @ LUMA
    ys = y[skin]
    if ys.size < min_lit:
        return None
    y_lit = float(np.percentile(ys, lit_pct))
    band = skin & (y >= 0.7 * y_lit) & (y <= 1.6 * y_lit)
    if band.sum() < min_lit:
        return None
    med = lin[band].mean(0)
    L = float(rgb2lab(np.clip(lin2srgb(med), 0, 1).reshape(1, 1, 3).astype(np.float64))[0, 0, 0])
    return {"y_lit": y_lit, "med_lin": med, "L_src": L, "n_lit": int(band.sum())}


def wb_gains(med_lin, L_src):
    tgt = lab_to_lin(L_src, *TARGET_AB)
    gR = (tgt[0] / tgt[1]) * (med_lin[1] / max(med_lin[0], 1e-5))
    gB = (tgt[2] / tgt[1]) * (med_lin[1] / max(med_lin[2], 1e-5))
    g = np.array([np.clip(gR, 0.5, 7.0), 1.0, np.clip(gB, 0.4, 2.5)], np.float32)
    return g * float(med_lin @ LUMA) / float((med_lin * g) @ LUMA)


def apply(rgb, alpha, water, gains, y_lit):
    """Skin-graded RGB inside the bbox of alpha>0; the caller composites with
    alpha. `water` is the scene-graded frame (luminance donor)."""
    out = water.copy()
    ys, xs = np.nonzero(alpha > 1e-3)
    if len(ys) == 0:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    src = rgb[y0:y1, x0:x1]
    wat = water[y0:y1, x0:x1]
    lin = srgb2lin(src)
    ysm = cv2.GaussianBlur(lin, (0, 0), 1.2) @ LUMA
    r = smoothstep(ysm / y_lit, R_LO, R_HI)                          # 1 lit .. 0 shaded
    lab_wb = rgb2lab(np.clip(lin2srgb(lin * gains[None, None, :]), 0, 1).astype(np.float64)).astype(np.float32)
    lab_w = rgb2lab(np.clip(wat, 0, 1).astype(np.float64)).astype(np.float32)
    # lit chroma noise (R channel amplified by the WB gain): edge-preserving smoothing
    a_wb = cv2.bilateralFilter(lab_wb[..., 1], d=7, sigmaColor=6.0, sigmaSpace=3)
    b_wb = cv2.bilateralFilter(lab_wb[..., 2], d=7, sigmaColor=6.0, sigmaSpace=3)
    Lw = lab_w[..., 0]
    cs = np.clip((np.maximum(Lw, 1.0) / C_REF_L) ** C_EXP, C_MIN, 1.0)      # natural skin loses chroma as it darkens
    d_ab = np.hypot(lab_wb[..., 1] - TARGET_AB[0], lab_wb[..., 2] - TARGET_AB[1])
    d_ab = cv2.GaussianBlur(d_ab, (0, 0), 1.0)
    not_skin = r * smoothstep(d_ab, GATE_LO, GATE_HI)                  # lit AND colour-inconsistent
    a_s = r * a_wb * cs + (1 - r) * SHADE_AB[0] * cs
    b_s = r * b_wb * cs + (1 - r) * SHADE_AB[1] * cs
    mu = MIX_LIT + (MIX_SHADE - MIX_LIT) * (1 - r)
    a = (1 - mu) * a_s + mu * lab_w[..., 1]
    b = (1 - mu) * b_s + mu * lab_w[..., 2]
    Lo = Lw + r * np.clip(L_LIFT_K * (L_LIFT_TO - Lw), 0.0, L_LIFT_MAX)
    res = lab2rgb(np.stack([Lo, a, b], -1).astype(np.float64)).astype(np.float32)
    # gated-out lit pixels (specular glints, particles): they carry the LIGHT's colour, so after the skin white
    # balance they should be near-white, not cyan -> neutral with a touch of warmth instead of the water chroma
    a_n = NEUTRAL_K * TARGET_AB[0]
    b_n = NEUTRAL_K * TARGET_AB[1]
    a = a * (1 - not_skin) + a_n * not_skin
    b = b * (1 - not_skin) + b_n * not_skin
    res = lab2rgb(np.stack([Lo, a, b], -1).astype(np.float64)).astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(res, 0, 1)
    return out

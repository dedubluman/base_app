"""The cinematic underwater look.

``adapt`` is a per-frame normalisation (veiling-light / cast removal and a
partial exposure normalisation driven by temporally smoothed statistics);
``grade_rgb`` is the shared, reference-fitted look as a pure per-pixel colour
function. The latter is baked into 3D LUTs (a base look plus a rock and a water
variant) so the render applies it with one trilinear lookup per region.

Colour work happens in OKLab so that tinting and chroma limiting behave
perceptually: navy/petrol-teal shadows, warm amber highlights, and a smooth
chroma ceiling in the cyan-teal hues so water never turns neon.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# OKLab
# ---------------------------------------------------------------------------

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
_M2I = np.linalg.inv(_M2).astype(np.float32)
_M1I = np.linalg.inv(_M1).astype(np.float32)


def srgb_to_lin(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def rgb_to_oklab(rgb):
    lms = srgb_to_lin(rgb) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_rgb(lab):
    lms = (lab @ _M2I.T) ** 3
    return lin_to_srgb(lms @ _M1I.T)


LUMA3 = np.array([0.2126, 0.7152, 0.0722], np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------

# name -> (default, lo, hi). The defaults are a sane starting point for the fit
# (and what the render uses if no fitted file exists).
PARAMS: dict[str, tuple[float, float, float]] = {
    # stage 0 (per-frame adaptation, used by `adapt`)
    "pedestal": (0.85, 0.0, 0.95),        # share of the veiling light removed
    "exp_norm": (0.65, 0.0, 1.0),        # 0 = keep exposure, 1 = full normalise
    "target_med": (0.30, 0.12, 0.5),     # luma the frames are pulled toward
    # exposure multiplier on the adapted RGB (region offsets lift water / rock)
    "exposure": (1.0, 0.6, 1.8),
    # per-channel curves on the adapted RGB
    "gamma_r": (2.0, 0.9, 4.5),
    "gamma_g": (1.3, 0.8, 2.5),
    "gamma_b": (1.2, 0.8, 2.5),
    "black_g": (0.02, 0.0, 0.08),
    "black_b": (0.035, 0.0, 0.10),
    "white_g": (1.0, 0.85, 1.1),
    "white_b": (0.97, 0.80, 1.1),
    # luma S-curve (OKLab L)
    "contrast": (1.12, 0.95, 1.6),
    "pivot": (0.38, 0.2, 0.6),
    # tints
    "shadow_amt": (0.30, 0.0, 0.9),
    "shadow_hue": (225.0, 180.0, 275.0),   # deg, OKLab hue (teal 195 .. navy 265)
    "shadow_chroma": (0.07, 0.0, 0.16),
    "hl_amt": (0.35, 0.0, 0.50),           # large bright areas: gentle
    "hl_start": (0.62, 0.52, 0.9),
    "hl_end": (0.92, 0.6, 1.1),
    "hl_hue": (62.0, 45.0, 76.0),          # amber / copper (never olive)
    "hl_chroma": (0.10, 0.0, 0.20),
    # warm tint only reaches *low-chroma* highlights (bubbles, foam, haze);
    # saturated cyan water stays cyan however bright it is. OKLab chroma
    # above ~`hl_gate` is protected (prior, not fitted).
    "hl_gate": (0.07, 0.03, 0.12),
    # small specular blobs (bubbles, particles, glints on ripples) get a
    # stronger, wider-gated warm tint through the local-contrast key below
    "spec_amt": (0.80, 0.3, 0.95),
    "spec_start": (0.50, 0.35, 0.80),
    # hue management (OKLab hue, degrees): greens are rotated toward teal and
    # calmed; olive/mustard (algae-covered rock) toward neutral brown
    "green_shift": (10.0, 0.0, 30.0),
    "green_desat": (0.25, 0.0, 0.6),
    "olive_shift": (-10.0, -45.0, 0.0),
    "olive_desat": (0.35, 0.0, 0.7),
    # chroma
    "sat": (1.15, 0.8, 1.4),
    "chroma_limit": (0.115, 0.09, 0.125),  # soft ceiling in the cyan-teal band (sRGB cyan peaks at 0.155)
    "knee": (0.88, 0.80, 0.93),            # highlight roll-off knee (sRGB)
}

# Regional variants are *offsets* from the base look, fitted against the SAM
# masks of the reference frames (``fit.fit_regions``) and kept small by a
# regulariser, so that a mask edge never shows as a colour jump. Only these
# parameters may differ per region:
DELTA_PARAMS = ("exposure", "gamma_r", "contrast", "hl_amt", "hl_start", "sat", "shadow_amt",
                "green_shift", "olive_desat")
# Which of them each region may move. Water may only change how bright, how
# contrasty and how saturated it is: the red gating and the shadow tint define
# the abyssal navy-teal and must stay shared, or a fit that wants copper in the
# top of one frame would tint the whole underwater shot brown.
REGION_FREE: dict[str, tuple[str, ...]] = {
    "rock": ("exposure", "gamma_r", "contrast", "hl_amt", "hl_start", "sat", "shadow_amt",
             "green_shift", "olive_desat"),
    "reef": ("exposure", "gamma_r", "contrast", "sat", "shadow_amt", "green_shift",
             "olive_desat"),
    "water": ("exposure", "contrast", "sat"),
}
REGIONS = ("base", "rock", "reef", "water", "spec")
# starting point of the offsets before fitting
REGION_DELTAS: dict[str, dict[str, float]] = {
    "base": {},
    "rock": {"contrast": +0.07, "hl_amt": +0.10, "sat": -0.10},
    "reef": {"exposure": -0.15, "olive_desat": +0.10},
    "water": {"shadow_amt": +0.08, "sat": -0.03},
}


def default_params() -> dict[str, float]:
    return {k: v[0] for k, v in PARAMS.items()}


def load_params(path: str | Path | None) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """-> (base params, {region: delta dict}). File format:
    {"base": {...}, "rock": {...}, "water": {...}} (deltas are offsets)."""
    p = default_params()
    deltas = {r: dict(d) for r, d in REGION_DELTAS.items()}
    if path and Path(path).exists():
        raw = json.loads(Path(path).read_text())
        p.update({k: float(v) for k, v in raw.get("base", {}).items() if k in PARAMS})
        for r in ("rock", "reef", "water"):
            if r in raw:
                deltas[r] = {k: float(v) for k, v in raw[r].items() if k in DELTA_PARAMS}
    return p, deltas


def save_params(p: dict[str, float], path: str | Path,
                deltas: dict[str, dict[str, float]] | None = None) -> None:
    out = {"base": {k: round(float(p[k]), 5) for k in PARAMS}}
    for r, d in (deltas or {}).items():
        if r != "base":
            out[r] = {k: round(float(v), 5) for k, v in d.items()}
    Path(path).write_text(json.dumps(out, indent=1))


def spec_params(p: dict[str, float]) -> dict[str, float]:
    """Look variant used where the specular key is on: warm highlights that
    also reach cyan glints (wide chroma gate) and start lower in lightness."""
    q = dict(p)
    q.update(hl_amt=p["spec_amt"], hl_start=p["spec_start"], hl_gate=0.15,
             hl_chroma=max(p["hl_chroma"], 0.11))
    return q


def specular_key(x0: np.ndarray, sigma_px: float, lo: float = 0.02,
                 hi: float = 0.12) -> np.ndarray:
    """(H,W) 0..1: small bright blobs / glints / particles. Luma minus its
    local mean, so large smooth bright areas (foam sheet, sunlit water) score 0."""
    import cv2

    y = (x0 @ LUMA3).astype(np.float32)
    d = y - cv2.GaussianBlur(y, (0, 0), max(sigma_px, 0.6))
    return smoothstep(lo, hi, d).astype(np.float32)


def with_delta(p: dict[str, float], deltas: dict[str, dict[str, float]],
               region: str) -> dict[str, float]:
    if region == "spec":
        return spec_params(p)
    q = dict(p)
    for k, d in deltas.get(region, {}).items():
        lo, hi = PARAMS[k][1], PARAMS[k][2]
        q[k] = float(np.clip(q[k] + d, lo, hi))
    return q


# ---------------------------------------------------------------------------
# stage 0: per-frame adaptation
# ---------------------------------------------------------------------------

def adapt(x: np.ndarray, ped: np.ndarray, med: float, p: dict[str, float],
          gain_limits: tuple[float, float], med_raw: float | None = None) -> np.ndarray:
    """x: (...,3) sRGB 0..1. ``ped``: smoothed per-channel low percentile of the
    frame (veiling light + colour cast); ``med``: smoothed median luma;
    ``med_raw``: this frame's own median luma.

    * Removes ``pedestal`` of the veil per channel (dehaze + cast removal), but
      only where a veil can exist: the subtraction fades out above mid-grey, so
      bluish haze in bright rays keeps its hue instead of turning mauve.
    * Pulls the exposure partly toward ``target_med`` (lifts fade out toward
      highlights, so they cannot push bright areas into clipping). The gain is limited by
      the frame's *own* brightness (``med_raw``), so a flash or foam frame can
      never be amplified into clipping by statistics smoothed across it.
    Values above 1 are kept (headroom for the highlight roll-off)."""
    veil = (p["pedestal"] * ped).astype(np.float32)
    y = x @ LUMA3
    wp = (1.0 - smoothstep(0.30, 0.85, y))[..., None].astype(np.float32)
    off = veil * wp
    z = np.clip((x - off) / np.maximum(1.0 - off, 0.2), 0.0, None)
    m_eff = med if med_raw is None else max(med, 0.85 * med_raw)
    w_m = 1.0 - float(smoothstep(0.30, 0.85, m_eff))
    o_m = float(np.mean(veil)) * w_m
    med_after = max((m_eff - o_m) / max(1.0 - o_m, 0.2), 1e-3)
    g = float(np.clip((p["target_med"] / med_after) ** p["exp_norm"], *gain_limits))
    if g > 1.0:
        # A lift (dark frames) raises shadows and mids but fades out toward
        # highlights, so a sunlit surface patch in a dark frame is not blown out.
        yz = z @ LUMA3
        g_px = 1.0 + (g - 1.0) * (1.0 - smoothstep(0.30, 0.85, yz))[..., None]
        return z * g_px.astype(np.float32)
    return z * g


# ---------------------------------------------------------------------------
# the look
# ---------------------------------------------------------------------------

def grade_rgb(x0: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Shared look. x0: (...,3) adapted sRGB (0..~1.3). Returns sRGB 0..1."""
    x = np.clip(x0 * p["exposure"], 0, 1.3).astype(np.float32)
    # 1) per-channel curves: red is gated hard (navy shadows, warm highlights)
    gam = np.array([p["gamma_r"], p["gamma_g"], p["gamma_b"]], np.float32)
    blk = np.array([0.0, p["black_g"], p["black_b"]], np.float32)
    wht = np.array([1.0, p["white_g"], p["white_b"]], np.float32)
    c = blk + (wht - blk) * np.power(np.clip(x, 0, None), gam)

    lab = rgb_to_oklab(np.clip(c, 0, None))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    # 2) S-curve on lightness around the pivot
    pv, k = p["pivot"], p["contrast"]
    Lc = np.clip(L, 0, 1.0)
    lo = pv * (np.clip(Lc, 0, pv) / pv) ** k
    hi = 1 - (1 - pv) * ((1 - np.clip(Lc, pv, 1)) / (1 - pv)) ** k
    L2 = np.where(Lc < pv, lo, hi) + np.maximum(L - 1.0, 0.0)
    # keep lightness inside gamut: smooth knee at 0.86, white stays white
    kL = 0.86
    L2 = np.where(L2 > kL, kL + (1 - kL) * np.tanh((L2 - kL) / (1 - kL)), L2)

    # 3) split toning toward navy-teal shadows / amber highlights
    def tint(a, b, hue, chroma, w):
        ta, tb = chroma * np.cos(np.radians(hue)), chroma * np.sin(np.radians(hue))
        return a + (ta - a) * w, b + (tb - b) * w

    w_s = (1.0 - smoothstep(0.10, 0.50, L2)) * p["shadow_amt"]
    a, b = tint(a, b, p["shadow_hue"], p["shadow_chroma"], w_s)
    w_h = smoothstep(p["hl_start"], p["hl_end"], L2) * p["hl_amt"]
    w_h = w_h * (1.0 - smoothstep(0.5 * p["hl_gate"], 1.5 * p["hl_gate"], np.hypot(a, b)))
    a, b = tint(a, b, p["hl_hue"], p["hl_chroma"], w_h)

    # 4) chroma: gain, then a smooth ceiling in the cyan-teal-blue hues. The
    #    compression has a linear part (ordinary teal passes untouched) and
    #    saturates at `chroma_limit`, below the sRGB gamut peak of cyan (0.155);
    #    its *effect* is cross-faded by a flat-topped hue weight (~150..280 deg).
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    d_h = (h - 215.0 + 180.0) % 360.0 - 180.0
    cyan_w = np.exp(-(np.abs(d_h) / 70.0) ** 4)
    C2 = C * p["sat"] * (1.0 - 0.85 * smoothstep(0.90, 0.995, L2))
    lim = p["chroma_limit"]
    kC = 0.7 * lim
    C_lim = np.where(C2 <= kC, C2, kC + (lim - kC) * np.tanh((C2 - kC) / (lim - kC)))
    C2 = C2 + cyan_w * (C_lim - C2)
    scale = np.where(C > 1e-6, C2 / np.maximum(C, 1e-6), 0.0)
    a, b = a * scale, b * scale

    # 4b) hue management: green -> teal, olive/mustard -> neutral brown
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    wg = np.exp(-((h - 140.0) / 26.0) ** 2)
    wo = np.exp(-((h - 105.0) / 20.0) ** 2)
    h = h + p["green_shift"] * wg + p["olive_shift"] * wo
    C = C * (1 - p["green_desat"] * wg) * (1 - p["olive_desat"] * wo)
    a, b = C * np.cos(np.radians(h)), C * np.sin(np.radians(h))

    y = oklab_to_rgb(np.stack([L2, a, b], -1))
    y = np.clip(y, 0, None)
    # 5) soft highlight roll-off so nothing clips hard
    kn = p["knee"]
    over = np.maximum(y - kn, 0.0)
    y = np.where(y > kn, kn + (1 - kn) * np.tanh(over / max(1 - kn, 1e-3)), y)
    return np.clip(y, 0, 1).astype(np.float32)


def bake_lut(p: dict[str, float], n: int = 65, hdr: float = 1.3) -> np.ndarray:
    """LUT over the adapted-RGB cube [0, hdr]^3, index order [r, g, b]."""
    ax = np.linspace(0, hdr, n, dtype=np.float32)
    grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    out = np.empty_like(grid)
    for s in range(0, len(grid), 65536):
        out[s:s + 65536] = grade_rgb(grid[s:s + 65536], p)
    return out.reshape(n, n, n, 3)


class LutSet:
    """base / rock / water LUTs as torch tensors + a trilinear applier."""

    def __init__(self, p: dict[str, float], deltas: dict[str, dict[str, float]],
                 n: int = 65, hdr: float = 1.3):
        import torch

        self.torch, self.hdr = torch, hdr
        self.luts = {}
        for name in REGIONS:
            lut = bake_lut(with_delta(p, deltas, name), n, hdr)  # [r,g,b,3]
            # grid_sample wants (N, C, D, H, W) with D=b, H=g, W=r
            self.luts[name] = torch.from_numpy(
                np.ascontiguousarray(lut.transpose(3, 2, 1, 0)))[None]

    def apply(self, x0: np.ndarray, name: str = "base") -> np.ndarray:
        torch = self.torch
        t = torch.from_numpy(np.ascontiguousarray(x0, dtype=np.float32))   # (H,W,3)
        h, w, _ = t.shape
        g = (t.clamp(0, self.hdr) / self.hdr) * 2.0 - 1.0                 # -> [-1,1]
        g = g.reshape(1, 1, h, w, 3)                                      # (x=r,y=g,z=b)
        out = torch.nn.functional.grid_sample(
            self.luts[name], g, mode="bilinear", padding_mode="border",
            align_corners=True)                                           # (1,3,1,H,W)
        return out[0, :, 0].permute(1, 2, 0).numpy()

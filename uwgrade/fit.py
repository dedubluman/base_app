"""Fit the look to the reference pairs.

Each pair is an ungraded frame of the clip and its graded reference still.
The source still goes through the *production path* (per-frame adaptation from
the clip's smoothed statistics at that frame, then the shared look) and the
result is compared with the reference through residuals that do not need pixel
alignment (the references are re-renders, not pixel-exact grades):

* per-channel quantiles (tone curve + colour balance)
* mean RGB and saturation inside luma bands (shadow / mid / upper / highlight)
* a heavily blurred RGB layout (where the warm and cool regions sit)

Stage 1 fits ONE shared parameter set to both scenes (what makes the grade
cohesive). Stage 2 fits small per-region offsets (rock / water) using the SAM
masks of the two reference frames: the same statistics, but only inside the
region, so rock can be teal-grey with warm highlights while water stays deep
teal, without touching the shared base.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize

from .look import (DELTA_PARAMS, PARAMS, REGION_FREE, adapt, default_params, grade_rgb,
                   save_params, spec_params, specular_key, with_delta)

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
QS = (1, 5, 10, 25, 50, 75, 90, 95, 99)
FIT_W, FIT_H = 144, 256

# How strongly the per-frame exposure is pulled toward a common level is a
# temporal design choice that two stills cannot pin down, so it is a prior. The
# references suggest a strong pull: very different inputs (median luma 0.34 and
# 0.58) end at nearly the same graded median (0.23 and 0.25).
FIXED_PRIORS = {"exp_norm": 0.75, "hl_gate": 0.07, "exposure": 1.0}


def _load(path: Path) -> np.ndarray:
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (FIT_W, FIT_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def load_pairs(ref_dir: Path, smooth: dict[str, np.ndarray],
               gain_limits: tuple[float, float],
               raw_stats: dict[str, np.ndarray] | None = None) -> list[dict]:
    spec = json.loads((ref_dir / "refs.json").read_text())
    pairs = []
    for s in spec:
        f = int(s["frame"])
        pairs.append({
            "name": s["name"], "frame": f,
            "src": _load(ref_dir / s["src"]), "ref": _load(ref_dir / s["graded"]),
            "ped": smooth["chan_lo"][f], "med": float(smooth["luma_q"][f][4]),
            "med_raw": float(raw_stats["luma_q"][f][4]) if raw_stats is not None else None,
            "gain_limits": gain_limits, "masks": {},
        })
    return pairs


def set_region_masks(pairs: list[dict], masks: dict[str, dict[str, np.ndarray]],
                     erode_px: int = 2) -> None:
    """masks[pair name][region] = float/bool mask at any resolution."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1,) * 2)
    for pr in pairs:
        pr["masks"] = {}
        for region, m in masks.get(pr["name"], {}).items():
            m = cv2.resize(m.astype(np.float32), (FIT_W, FIT_H), interpolation=cv2.INTER_AREA)
            pr["masks"][region] = cv2.erode((m > 0.5).astype(np.uint8), k).astype(bool)


def stats_vector(px: np.ndarray) -> np.ndarray:
    """Alignment-free description of a set of pixels (N,3) or an image."""
    flat = px.reshape(-1, 3)
    y = flat @ LUMA
    mx, mn = flat.max(1), flat.min(1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
    out = [np.percentile(flat[:, c], QS) for c in range(3)]
    pc = np.percentile(y, [0, 25, 75, 95, 100])
    for lo, hi in zip(pc[:-1], pc[1:]):
        m = (y >= lo) & (y <= hi)
        out.append(flat[m].mean(0))
        out.append([sat[m].mean()])
    return np.concatenate([np.ravel(o) for o in out]).astype(np.float64)


def layout_vector(img: np.ndarray) -> np.ndarray:
    small = cv2.resize(img, (9, 16), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), 0.8).ravel().astype(np.float64)


SPEC_SIGMA_FRAC = 0.012      # key blur radius as a fraction of the image width


def run_look(src: np.ndarray, pair: dict, p: dict[str, float],
             p_main: dict[str, float] | None = None) -> np.ndarray:
    """Production path on a still: adapt, grade (``p_main`` = region variant,
    default base), then blend in the specular variant by the local-contrast
    key (suppressed on rock / reef, as in the render)."""
    x0 = adapt(src, pair["ped"], pair["med"], p, pair["gain_limits"], pair.get("med_raw"))
    g = grade_rgb(x0, p_main or p)
    key = specular_key(x0, SPEC_SIGMA_FRAC * src.shape[1])
    for r in ("rock", "reef"):
        if r in pair.get("masks", {}):
            key = key * (1 - pair["masks"][r].astype(np.float32))
    return g + (grade_rgb(x0, spec_params(p)) - g) * key[..., None]



def _soft_l1(r: np.ndarray, f: float = 0.05) -> float:
    return float(np.sum(np.sqrt(1 + (r / f) ** 2) - 1) * f * f * 2)


def _powell(resid, x0: np.ndarray, lo: np.ndarray, hi: np.ndarray,
            maxfev: int = 900) -> np.ndarray:
    """Derivative-free polish on the soft-L1 cost, in normalised variables.
    The statistics (percentiles, gated tints) are piecewise smooth, which
    defeats finite-difference Jacobians but not Powell."""
    span = np.maximum(hi - lo, 1e-9)
    f = lambda v: _soft_l1(resid(lo + v * span))
    sol = minimize(f, (x0 - lo) / span, method="Powell", bounds=[(0, 1)] * len(x0),
                   options={"xtol": 1e-2, "ftol": 1e-5, "maxfev": maxfev})
    return lo + np.clip(sol.x, 0, 1) * span


# --------------------------------------------------------------------------
# stage 1: shared base look
# --------------------------------------------------------------------------

def _residuals(vec, names, pairs, p0, reg):
    p = dict(p0)
    p.update(dict(zip(names, vec)))
    res = []
    for pr in pairs:
        g = run_look(pr["src"], pr, p)
        res.append((stats_vector(g) - pr["ref_stats"]) * 2.0)
        res.append((layout_vector(g) - pr["ref_layout"]) * 0.6)
    spans = np.array([PARAMS[n][2] - PARAMS[n][1] for n in names])
    d0 = np.array([PARAMS[n][0] for n in names])
    res.append(reg * (vec - d0) / spans)
    return np.concatenate(res)


def fit_base(pairs: list[dict], log=print, reg: float = 0.05,
             fixed: dict[str, float] | None = None) -> dict[str, float]:
    fixed = FIXED_PRIORS if fixed is None else fixed
    for pr in pairs:
        pr["ref_stats"] = stats_vector(pr["ref"])
        pr["ref_layout"] = layout_vector(pr["ref"])
    names = [n for n in PARAMS if n not in fixed]
    p0 = default_params()
    p0.update(fixed)
    x0 = np.array([p0[n] for n in names])
    lo = np.array([PARAMS[n][1] for n in names])
    hi = np.array([PARAMS[n][2] for n in names])
    r0 = _residuals(x0, names, pairs, p0, reg)
    log(f"[fit] base: start rms {np.sqrt(np.mean(r0 ** 2)):.4f} "
        f"({len(names)} free params, fixed {fixed})")
    best, rng = None, np.random.default_rng(7)
    for k in range(4):   # the look is non-convex (tints, gates): a few restarts
        start = x0 if k == 0 else np.clip(x0 + rng.normal(0, 0.12, x0.shape) * (hi - lo), lo, hi)
        sol = least_squares(_residuals, start, bounds=(lo, hi), args=(names, pairs, p0, reg),
                            x_scale=(hi - lo), loss="soft_l1", f_scale=0.05,
                            diff_step=1e-3, max_nfev=100)
        log(f"[fit] base restart {k}: rms {np.sqrt(np.mean(sol.fun ** 2)):.4f}")
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    for k in range(2):           # alternate: derivative-free polish of all params
        x = _powell(lambda v: _residuals(v, names, pairs, p0, reg), x, lo, hi)
        r = _residuals(x, names, pairs, p0, reg)
        log(f"[fit] base polish {k}: rms {np.sqrt(np.mean(r ** 2)):.4f}")
    p = dict(p0)
    p.update(dict(zip(names, x)))
    return p


# --------------------------------------------------------------------------
# stage 2: per-region offsets
# --------------------------------------------------------------------------

def _region_residuals(vec, region, pairs, p_base, reg):
    names = REGION_FREE[region]
    delta = dict(zip(names, vec))
    p = with_delta(p_base, {region: delta}, region)
    res = []
    for pr in pairs:
        m = pr["masks"].get(region)
        if m is None or m.mean() < 0.01:
            continue
        g = run_look(pr["src"], pr, p_base, p)[m]
        res.append((stats_vector(g) - pr["region_ref"][region]) * 2.0)
    span = np.array([(PARAMS[n][2] - PARAMS[n][1]) for n in names])
    res.append(reg * vec / (0.25 * span))
    return np.concatenate(res)


def fit_regions(pairs: list[dict], p_base: dict[str, float], log=print,
                reg: float = 0.25) -> dict[str, dict[str, float]]:
    deltas: dict[str, dict[str, float]] = {"base": {}}
    for pr in pairs:
        pr["region_ref"] = {r: stats_vector(pr["ref"][m]) for r, m in pr["masks"].items()
                            if m.mean() >= 0.01}
    for region in ("rock", "reef", "water"):
        names = REGION_FREE[region]
        bound = 0.25 * np.array([(PARAMS[n][2] - PARAMS[n][1]) for n in names])
        used = [pr["name"] for pr in pairs if region in pr["region_ref"]]
        if not used:
            log(f"[fit] region {region}: no mask area in the reference frames, zero offsets")
            deltas[region] = {n: 0.0 for n in names}
            continue
        x0 = np.zeros(len(names))
        r0 = _region_residuals(x0, region, pairs, p_base, reg)
        x = _powell(lambda v: _region_residuals(v, region, pairs, p_base, reg),
                    x0, -bound, bound, maxfev=700)
        r1 = _region_residuals(x, region, pairs, p_base, reg)
        log(f"[fit] region {region} (pairs {used}): rms {np.sqrt(np.mean(r0 ** 2)):.4f} -> "
            f"{np.sqrt(np.mean(r1 ** 2)):.4f}; offsets "
            + ", ".join(f"{n} {v:+.3f}" for n, v in zip(names, x)))
        deltas[region] = dict(zip(names, (float(v) for v in x)))
    return deltas


def score(pairs: list[dict], p: dict[str, float],
          deltas: dict[str, dict[str, float]] | None = None) -> dict:
    """Per-scene error summary of the production path against the reference
    (global look; with ``deltas`` also per region)."""
    out = {}
    for pr in pairs:
        g = run_look(pr["src"], pr, p)
        a, b = stats_vector(g), stats_vector(pr["ref"])
        q = len(QS)
        out[pr["name"]] = {
            "quantile_mae_rgb": [round(float(np.abs(a[c * q:(c + 1) * q] - b[c * q:(c + 1) * q]).mean()), 4)
                                 for c in range(3)],
            "mean_rgb_graded": [round(float(v), 3) for v in g.reshape(-1, 3).mean(0)],
            "mean_rgb_ref": [round(float(v), 3) for v in pr["ref"].reshape(-1, 3).mean(0)],
            "layout_mae": round(float(np.abs(layout_vector(g) - layout_vector(pr["ref"])).mean()), 4),
        }
        if deltas:
            for region, m in pr["masks"].items():
                if m.mean() < 0.01 or region not in deltas:
                    continue
                gr = run_look(pr["src"], pr, p, with_delta(p, deltas, region))
                ref_stats = stats_vector(pr["ref"][m])
                base_stats = stats_vector(g[m])
                reg_stats = stats_vector(gr[m])
                out[pr["name"]][f"region_{region}_mae_base"] = round(float(np.abs(base_stats - ref_stats).mean()), 4)
                out[pr["name"]][f"region_{region}_mae_fitted"] = round(float(np.abs(reg_stats - ref_stats).mean()), 4)
    return out

"""Temporal stabilisation of SAM 3.1 masks.

SAM gives binary masks on a (strided) subset of frames. Everything below turns
those into one soft mask per frame that cannot pop, drift or strobe:

1. per-frame clean-up (specks, holes, closing)
2. every neighbouring sample is warped onto the target frame with dense
   optical flow, weighted by a temporal Gaussian and by forward/backward flow
   consistency (occlusions and flow failures get no vote)
3. "pop" check: a sample that disagrees with the flow-aligned consensus of its
   neighbours (IoU below ``pop_iou``) is dropped and replaced by that consensus
4. at render time the soft mask is refined edge-aware (guided filter against
   the frame) and feathered, so no hard edge ever shows on water or rock

Smoothing never crosses a segment boundary (cut / splash transition).
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import Stabilise
from .shots import Segment


# --------------------------------------------------------------------------
# clean-up of one binary mask
# --------------------------------------------------------------------------

def clean_binary(m: np.ndarray, cfg: Stabilise) -> np.ndarray:
    """m: bool/uint8 (H,W). Remove specks, fill holes, close small gaps."""
    h, w = m.shape
    area = float(h * w)
    m8 = (m > 0).astype(np.uint8)
    k = max(1, int(round(cfg.close_frac * w)))
    if k > 1:
        m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
    for flip, frac in ((0, cfg.speck_area_frac), (1, cfg.hole_area_frac)):
        x = m8 if flip == 0 else 1 - m8            # specks: fg islands; holes: bg islands
        n, lab, st, _ = cv2.connectedComponentsWithStats(x, connectivity=8)
        small = np.flatnonzero(st[1:, cv2.CC_STAT_AREA] < frac * area) + 1
        if len(small):
            kill = np.isin(lab, small)
            if flip == 1:                          # a bg island touching the border is not a hole
                touch = np.unique(np.concatenate(
                    [lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                kill &= ~np.isin(lab, touch)
            m8 = np.where(kill, flip, m8).astype(np.uint8)   # specks -> 0, holes -> 1
    return m8


# --------------------------------------------------------------------------
# optical flow helpers
# --------------------------------------------------------------------------

class Flow:
    """Dense flow between small gray frames, cached per (t, u) pair."""

    def __init__(self, small_rgb: np.ndarray, mask_hw: tuple[int, int]):
        self.gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in small_rgb]
        self.fh, self.fw = self.gray[0].shape
        self.mh, self.mw = mask_hw
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._c: dict[tuple[int, int], np.ndarray] = {}
        gx, gy = np.meshgrid(np.arange(self.mw, dtype=np.float32),
                             np.arange(self.mh, dtype=np.float32))
        self._gx, self._gy = gx, gy

    def flow(self, t: int, u: int) -> np.ndarray:
        """Flow at flow-res: pixel x in frame t sits at x+flow in frame u."""
        key = (t, u)
        if key not in self._c:
            self._c[key] = self.dis.calc(self.gray[t], self.gray[u], None)
        return self._c[key]

    def warp(self, mask_u: np.ndarray, t: int, u: int) -> tuple[np.ndarray, np.ndarray]:
        """Bring ``mask_u`` (mask-res, frame u) onto frame t.

        Returns (warped mask, validity in 0..1). Validity is a forward-backward
        flow consistency measure, so occlusions get weight ~0."""
        f_tu, f_ut = self.flow(t, u), self.flow(u, t)
        sx, sy = self.mw / self.fw, self.mh / self.fh
        up = lambda f: np.dstack([cv2.resize(f[..., 0], (self.mw, self.mh)) * sx,
                                  cv2.resize(f[..., 1], (self.mw, self.mh)) * sy])
        a = up(f_tu)
        mx, my = self._gx + a[..., 0], self._gy + a[..., 1]
        warped = cv2.remap(mask_u.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        b = up(f_ut)
        back = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = np.hypot(a[..., 0] + back[..., 0], a[..., 1] + back[..., 1])
        tol = 0.012 * self.mw                       # ~1.2 % of the width in px
        valid = np.exp(-(err / tol) ** 2)
        inside = ((mx >= 0) & (mx <= self.mw - 1) & (my >= 0) & (my <= self.mh - 1))
        return warped, valid * inside


VERSION = 3        # bump when the algorithm changes (part of the mask-cache key)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


# --------------------------------------------------------------------------
# per-segment stabilisation
# --------------------------------------------------------------------------

def stabilise_segment(samples: dict[int, np.ndarray], seg: Segment, flow: Flow,
                      cfg: Stabilise, stride: int) -> tuple[np.ndarray, dict]:
    """samples: {frame index -> binary mask (mask-res)} for frames of ``seg``.
    Returns (soft masks (n,H,W) float32 for every frame of the segment, report)."""
    idx = sorted(samples)
    clean = {i: clean_binary(samples[i], cfg).astype(np.float32) for i in idx}
    h, w = next(iter(clean.values())).shape
    reach = max(1, cfg.window) * stride            # frames a sample may still vote
    sig = max(cfg.sigma, 1e-3) * stride
    report = {"samples": len(idx), "pops": [], "pop_iou": {}}

    def fuse(t: int, skip: set[int], exclude: int | None = None, side: int = 0):
        """Flow-aligned weighted vote at frame t. side: -1 = only earlier
        samples, +1 = only later ones, 0 = all."""
        num = np.zeros((h, w), np.float32)
        den = np.zeros((h, w), np.float32)
        for u in idx:
            if u == exclude or u in skip or abs(u - t) > reach:
                continue
            if (side < 0 and u >= t) or (side > 0 and u <= t):
                continue
            if u == t:
                wm, val = clean[u], np.ones((h, w), np.float32)
            else:
                wm, val = flow.warp(clean[u], t, u)
            wt = np.exp(-0.5 * ((u - t) / sig) ** 2) * val
            num += wt * wm
            den += wt
        return num, den

    # --- pop detection on the sampled frames -------------------------------
    # Greedy elimination: judge every sample against the flow-aligned consensus
    # of its neighbours, drop the single worst outlier, re-judge only the
    # samples it influenced, repeat. (A one-shot test lets a garbage sample
    # drag its good neighbours' consensus down with it.)
    drop: set[int] = set()

    def judge(t: int):
        """IoU of sample t against the consensus of its neighbours, or None
        when it cannot be judged. A sample is only an outlier if neighbours on
        BOTH sides exist and agree with each other about what belongs here;
        otherwise a disagreement may be a real change (an object entering or
        leaving the frame, the first/last sample of a shot)."""
        nb, db = fuse(t, drop, exclude=t, side=-1)
        na, da = fuse(t, drop, exclude=t, side=+1)
        if db.max() <= 0.05 or da.max() <= 0.05:
            return None
        before = ((nb / np.maximum(db, 1e-3)) > 0.5) & (db > 0.05)
        after = ((na / np.maximum(da, 1e-3)) > 0.5) & (da > 0.05)
        both = (db > 0.05) & (da > 0.05)
        if both.mean() < 0.3 or _iou(before & both, after & both) < cfg.neighbour_iou:
            return None                              # neighbours disagree: a real change
        num, den = fuse(t, drop, exclude=t)
        cons = ((num / np.maximum(den, 1e-3)) > 0.5) & (den > 0.05)
        own = clean[t] > 0.5
        if own.mean() < 0.004 and cons.mean() < 0.004:
            return 1.0                               # nothing there in either: agree
        return _iou(own, cons)

    score = {t: judge(t) for t in idx}
    report["pop_iou"] = {int(t): round(v, 3) for t, v in score.items() if v is not None}
    max_drop = max(2, len(idx) // 3)
    while len(drop) < min(max_drop, len(idx) - 1):
        bad = {t: v for t, v in score.items()
               if v is not None and v < cfg.pop_iou and t not in drop}
        if not bad:
            break
        d = min(bad, key=bad.get)
        drop.add(d)
        report["pops"].append(int(d))
        for t in idx:
            if t not in drop and abs(t - d) <= reach:
                score[t] = judge(t)

    # --- fuse for every frame of the segment --------------------------------
    out = np.zeros((seg.n, h, w), np.float32)
    for k, t in enumerate(range(seg.start, seg.end + 1)):
        num, den = fuse(t, drop)
        if den.max() <= 1e-3:                      # no valid neighbour: nearest sample
            u = min((i for i in idx if i not in drop) or idx, key=lambda i: abs(i - t))
            out[k] = clean[u]
        else:
            # where no neighbour could vote, fall back to the nearest sample
            u = min((i for i in idx if i not in drop) or idx, key=lambda i: abs(i - t))
            out[k] = np.where(den > 1e-3, num / np.maximum(den, 1e-3), clean[u])
    return np.clip(out, 0, 1), report


# --------------------------------------------------------------------------
# render-time refinement
# --------------------------------------------------------------------------

def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(p: np.ndarray, guide: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al. guided filter, gray guide. p, guide float32 (H,W)."""
    mi, mp = _box(guide, r), _box(p, r)
    cov = _box(guide * p, r) - mi * mp
    var = _box(guide * guide, r) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return _box(a, r) * guide + _box(b, r)


def refine_mask(soft_lowres: np.ndarray, frame_rgb: np.ndarray, cfg: Stabilise,
                out_hw: tuple[int, int]) -> np.ndarray:
    """soft mask at mask-res -> full-res feathered mask hugging real edges.

    The guided filter runs at mask resolution against the frame's luma (where
    the mask is constant, as inside water or rock, it changes nothing, so
    bubbles cannot leak into it); the result is upsampled and feathered."""
    mh, mw = soft_lowres.shape
    g = cv2.resize(frame_rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32),
                   (mw, mh), interpolation=cv2.INTER_AREA)
    r = max(1, int(round(cfg.guide_radius_frac * mw)))
    m = np.clip(guided_filter(soft_lowres.astype(np.float32), g.astype(np.float32),
                              r, cfg.guide_eps), 0, 1)
    oh, ow = out_hw
    m = cv2.resize(m, (ow, oh), interpolation=cv2.INTER_CUBIC)
    sig = max(0.5, cfg.feather_frac * ow)
    return np.clip(cv2.GaussianBlur(m, (0, 0), sig), 0, 1)


# --------------------------------------------------------------------------
# QC metrics
# --------------------------------------------------------------------------

def flicker_metrics(masks: np.ndarray, flow: Flow, segs: list[Segment],
                    t0: int = 0) -> dict:
    """Temporal stability of a (T,h,w) soft-mask stack.

    * warp_err: mean |M_t - warp(M_{t+1} -> t)| over consecutive frames inside
      a segment (the motion-compensated frame-to-frame change; a drift-free,
      pop-free mask keeps this small and smooth)
    * area_jitter: RMS of the 2nd difference of the mask's area fraction
    * max_area_step: largest single-frame change of the area fraction
    """
    errs, per_frame = [], np.full(len(masks), np.nan, np.float32)
    for s in segs:
        if s.kind != "shot":
            continue
        for t in range(s.start, s.end):
            wm, val = flow.warp(masks[t + 1 - t0], t, t + 1)
            e = float((np.abs(masks[t - t0] - wm) * val).sum() / max(val.sum(), 1.0))
            per_frame[t - t0] = e
            errs.append(e)
    area = masks.reshape(len(masks), -1).mean(1)
    d2 = []
    for s in segs:
        if s.kind == "shot" and s.n >= 3:
            a = area[s.start - t0:s.end - t0 + 1]
            d2.extend(np.diff(a, 2).tolist())
    steps = []
    for s in segs:
        if s.kind == "shot" and s.n >= 2:
            steps.extend(np.abs(np.diff(area[s.start - t0:s.end - t0 + 1])).tolist())
    return {"warp_err_mean": float(np.mean(errs)) if errs else 0.0,
            "warp_err_p95": float(np.percentile(errs, 95)) if errs else 0.0,
            "area_jitter_rms": float(np.sqrt(np.mean(np.square(d2)))) if d2 else 0.0,
            "max_area_step": float(max(steps)) if steps else 0.0,
            "warp_err_per_frame": per_frame}

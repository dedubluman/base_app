#!/usr/bin/env python3
"""Step 6: smooth 9:16 crop path in source pixels, stored as floats (work/crop_path.npz).

Per frame: fish bbox from the soft alpha -> window width that holds the WHOLE fish (tail tips included)
with ~17 % margin per side, at least 1080 source px wide (never upscaled). Zoom and centre are smoothed
(Savitzky-Golay) so the camera moves calmly; the fish is placed slightly behind the window centre with
look-room in the swimming direction (heading from the body axis). The window is clamped inside the
stabilized frame's valid area and must always contain the fish with a minimum margin.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

from fishgrade import s3b_process as P
from fishgrade.common import *  # noqa

MARGIN = 0.175         # per side, fraction of the fish bbox
MIN_W = 1080.0
ASPECT = 16.0 / 9.0
LOOK = 0.07            # fish centre sits this fraction of the window width behind the window centre
FISH_V = 0.48          # fish centre height as a fraction of the window height
MIN_MARGIN = 0.06      # hard minimum clearance (fraction of window width) between fish bbox and window edge
SG_WIN = 15
SG_ORDER = 2


def fish_boxes(state):
    out = []
    for i in range(N):
        a, (x0, y0) = P.load_alpha_roi(i, state)
        m = a > 0.1
        ys, xs = np.nonzero(m)
        bx0, bx1, by0, by1 = xs.min() + x0, xs.max() + 1 + x0, ys.min() + y0, ys.max() + 1 + y0
        mm = (a > 0.5)
        yy, xx = np.nonzero(mm)
        pts = np.stack([xx, yy], 1).astype(np.float32)
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts[::max(1, len(pts) // 20000)] - c, full_matrices=False)
        ax = vt[0]
        t = (pts - c) @ ax
        mid = 0.5 * (t.max() + t.min())
        # head = heavy end: the mass centroid sits on the head side of the bbox mid-point along the axis
        head_sign = 1.0 if (0.0 - mid) > 0 else -1.0
        hx = float(ax[0] * head_sign)           # +: head points right, -: head points left
        out.append((bx0, by0, bx1, by1, hx))
    return np.array(out, float)


def smooth(x, win=SG_WIN, order=SG_ORDER):
    win = min(win, len(x) - (1 - len(x) % 2))
    return savgol_filter(x, win, order, mode="interp")


def main():
    state = json.loads(P.STATE.read_text())
    bb = fish_boxes(state)
    vr = load_valid_rects().astype(float)
    bw, bh = bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1]
    fcx, fcy = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2
    heading = smooth(np.clip(bb[:, 4] * 1.6, -1, 1), 15, 2)              # smoothed, -1 = swims left
    # required window width: whole fish + margin both ways (portrait window => height rarely binds)
    w_req = np.maximum(bw * (1 + 2 * MARGIN), bh * (1 + 2 * MARGIN) / ASPECT)
    w_target = np.maximum(MIN_W, w_req)
    w_min_ok = np.maximum(MIN_W, np.maximum(bw * (1 + 2 * MIN_MARGIN), bh * (1 + 2 * MIN_MARGIN) / ASPECT))
    # smooth UPPER envelope: running max (+-15 frames) then Gaussian (sigma 5) -> never tighter than the target margin
    # where the 1080 px minimum allows it, and the zoom changes slowly
    w = gaussian_filter1d(maximum_filter1d(w_target, 31, mode="nearest"), 5, mode="nearest")
    w = np.maximum(w, w_min_ok)
    h = w * ASPECT
    # centre: fish composition target, smoothed
    look = np.clip((1 - bw / w) / 2 - 0.12, 0.0, LOOK)                   # keep >= 12 % clearance on the leading side
    off = -heading * look                                                # heading -1 (left) -> fish right of centre
    cx_t = fcx - off * w
    cy_t = fcy + (0.5 - FISH_V) * h
    cx, cy = smooth(cx_t), smooth(cy_t)
    for it in range(8):
        # (1) containment: fish bbox + min margin inside the window
        lo_x = bb[:, 2] + MIN_MARGIN * w - w / 2           # cx must be >= this
        hi_x = bb[:, 0] - MIN_MARGIN * w + w / 2           # cx must be <= this
        lo_y = bb[:, 3] + MIN_MARGIN * w - h / 2
        hi_y = bb[:, 1] - MIN_MARGIN * w + h / 2
        # (2) valid area
        vlo_x, vhi_x = vr[:, 0] + w / 2, vr[:, 2] - w / 2
        vlo_y, vhi_y = vr[:, 1] + h / 2, vr[:, 3] - h / 2
        cx = np.clip(cx, np.maximum(lo_x, vlo_x), np.minimum(hi_x, vhi_x))
        cy = np.clip(cy, np.maximum(lo_y, vlo_y), np.minimum(hi_y, vhi_y))
        if it < 7:
            cx, cy = smooth(cx), smooth(cy)
    # final hard checks
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    assert (x0 >= vr[:, 0] - 1e-6).all() and (x1 <= vr[:, 2] + 1e-6).all() and (y0 >= vr[:, 1] - 1e-6).all() and (y1 <= vr[:, 3] + 1e-6).all(), "window leaves valid area"
    cont = np.minimum.reduce([bb[:, 0] - x0, x1 - bb[:, 2], bb[:, 1] - y0, y1 - bb[:, 3]]) / w
    assert (w >= MIN_W - 1e-6).all()
    np.savez(WORK / "crop_path.npz", cx=cx.astype(np.float64), cy=cy.astype(np.float64), w=w.astype(np.float64),
             h=h.astype(np.float64), bbox=bb[:, :4], heading=heading)
    v = lambda a: np.diff(a)
    print(f"[crop] window width {w.min():.0f}-{w.max():.0f} px (never < {MIN_W:.0f}); min fish clearance {cont.min() * 100:.1f}% of width "
          f"(target margin {MARGIN * 100:.1f}%, hard min {MIN_MARGIN * 100:.0f}%)")
    print(f"[crop] fish width in window: {(bw / w).min() * 100:.0f}-{(bw / w).max() * 100:.0f}%; max |pan| {np.abs(v(cx)).max():.1f} px/frame, "
          f"max |tilt| {np.abs(v(cy)).max():.1f} px/frame, max zoom rate {np.abs(np.diff(np.log(w))).max() * 100:.2f} %/frame, "
          f"max |accel| x {np.abs(np.diff(cx, 2)).max():.1f} px/frame^2")
    print(f"[crop] heading mean {heading.mean():+.2f} (negative = swims left); window inside valid area for all {N} frames")


if __name__ == "__main__":
    main()

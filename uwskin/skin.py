"""Skin / body mask construction from SAM 3.1 masks + dark-gear fallback.

skin = person  -  (hair U snorkel U flipper U watch U shorts)  -  dark gear

SAM 3.1 finds no text prompt for the dive mask lens / carbon stick / watch
band, so dark gear is recovered inside the person mask with a luminance rule
(very dark relative to the frame's own skin level, closed + hole-filled so the
mask's glassy lens, whose reflections are lighter than its rim, is removed as
one object).
"""
from __future__ import annotations

import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def srgb2lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin2srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def ell(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def skin_from_parts(rgb, parts, tau=0.38, min_area=150):
    """rgb: float HxWx3 sRGB 0..1; parts: dict name -> float soft mask 0..1
    (person, hair, snorkel, flipper, watch, shorts). Returns (skin bool,
    debug dict). Everything is relative to the person's own size so the rule
    works from a close-up selfie to a distant swimmer."""
    H, W = rgb.shape[:2]
    person = parts.get("person", np.zeros((H, W), np.float32)) >= 0.5
    # tracker speckle: fill small enclosed holes of the person mask (< 1 % of its area)
    _a = int(person.sum())
    if _a >= min_area:
        nl0, lb0, st0, _ = cv2.connectedComponentsWithStats((~person).astype(np.uint8), connectivity=8)
        for i in range(1, nl0):
            x0, y0, w0, h0, a0 = st0[i]
            if not (x0 == 0 or y0 == 0 or x0 + w0 >= W or y0 + h0 >= H) and a0 <= 0.01 * _a:
                person[lb0 == i] = True
    area = int(person.sum())
    if area < min_area:
        return np.zeros((H, W), bool), {"area": area, "dark_frac": 0.0}
    s = np.sqrt(area)                                   # person scale in px
    ex = np.zeros((H, W), bool)
    for n in ("hair", "snorkel", "flipper", "watch", "shorts", "lens"):
        m = parts.get(n)
        if m is not None:
            ex |= m >= 0.5
    ex = cv2.dilate(ex.astype(np.uint8), ell(max(1, 0.006 * s))) > 0
    skin = person & ~ex
    # dark gear: luminance far below this frame's skin level
    y = cv2.GaussianBlur(srgb2lin(rgb), (0, 0), max(0.8, 0.004 * s)) @ LUMA
    n_skin = int(skin.sum())
    if n_skin < min_area:
        return skin, {"area": area, "dark_frac": 0.0}
    ref = np.percentile(y[skin], 65)                    # lit-skin level
    # hysteresis: only regions that contain truly black pixels (seeds, < 0.22 x skin level) are gear; they are
    # grown into their moderately dark surroundings (< 0.45 x). Shaded skin has no black core, so it stays skin,
    # and the edges are smooth instead of speckled at a single threshold.
    seed = (y < 0.22 * ref) & person
    region = ((y < 0.45 * ref) & person).astype(np.uint8)
    nlr, lbr = cv2.connectedComponents(region, connectivity=8)
    has_seed = np.zeros(nlr, bool)
    has_seed[np.unique(lbr[seed])] = True
    has_seed[0] = False
    dark = has_seed[lbr]
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, ell(max(1, 0.012 * s)))
    # fill holes (lens reflections)
    inv = (1 - dark).astype(np.uint8)
    ff = inv.copy()
    cv2.floodFill(ff, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 0)
    dark = (dark > 0) | (ff > 0)
    # drop specks; keep blobs that are a real piece of gear
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(dark)
    for i in range(1, nlab):
        if stats[i, cv2.CC_STAT_AREA] >= max(30, 0.006 * area):   # mouth / nostril shadows stay skin
            keep |= lab == i
    keep = cv2.dilate(keep.astype(np.uint8), ell(max(1, 0.005 * s))) > 0
    # the mask lens is lit by reflections, so it is not "dark", but it is ENCLOSED by gear (dark skirt, hair,
    # snorkel): close small gaps in the blocked set and fill enclosed pockets (capped, so skin is never swallowed)
    blocked = (ex | keep).astype(np.uint8)
    closed = cv2.morphologyEx(blocked, cv2.MORPH_CLOSE, ell(max(2, 0.035 * s)))
    nl, lb, st, _ = cv2.connectedComponentsWithStats((1 - closed).astype(np.uint8), connectivity=4)
    pockets = np.zeros_like(person)
    for i in range(1, nl):
        x0, y0, w0, h0, a0 = st[i]
        if x0 == 0 or y0 == 0 or x0 + w0 >= W or y0 + h0 >= H:
            continue                                         # connected to the outside: not enclosed
        if a0 <= 0.08 * area:
            pockets |= lb == i
    pockets &= person
    keep |= pockets
    # geometric prior: the dive mask sits directly under the hairline. Its lens is lit by reflected water, so the
    # luminance rule cannot see it on many frames; exclude a band from the lowest hair pixel of each column down to
    # 0.4 x hair width (measured lens height on the close-ups: 0.5-0.7 x), wherever SAM found hair.
    hm = parts.get("hair")
    if hm is not None and (hm >= 0.5).sum() >= 60:
        hb = hm >= 0.5
        xs_h = np.flatnonzero(hb.any(0))
        wd = int(xs_h.max() - xs_h.min() + 1)
        if wd >= 12:
            lo_x, hi_x = int(xs_h.min() + 0.05 * wd), int(xs_h.max() - 0.05 * wd)
            low = np.full(W, -1, np.int32)
            for x in range(lo_x, hi_x + 1):
                col = np.flatnonzero(hb[:, x])
                if col.size:
                    low[x] = col.max()
            valid = low >= 0
            if valid.sum() > 4:
                vx = np.flatnonzero(valid)
                ext = int(0.2 * wd)                      # tilted head: the mask runs past the hair's width -> extend with the nearest hairline height
                for x in range(max(0, vx.min() - ext), min(W, vx.max() + ext + 1)):
                    if not valid[x]:
                        low[x] = low[vx[np.argmin(np.abs(vx - x))]]
                valid = low >= 0
                low_s = low.astype(np.float32)
                depth = max(3, int(0.45 * wd))
                band = np.zeros((H, W), bool)
                for x in np.flatnonzero(valid):
                    y0 = int(low_s[x]) + 1
                    band[y0:y0 + depth, x] = True
                band &= person
                keep |= band
    skin &= ~keep
    # open to remove 1-2 px slivers between excluded regions
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, ell(max(1, 0.004 * s))) > 0
    # particles / bubbles punch tiny holes in the skin: fill enclosed holes that are specks, not gear
    nl, lb, st, _ = cv2.connectedComponentsWithStats((~skin).astype(np.uint8), connectivity=8)
    max_hole = max(12, 0.0015 * area)
    for i in range(1, nl):
        x0, y0, w0, h0, a0 = st[i]
        touches = x0 == 0 or y0 == 0 or x0 + w0 >= W or y0 + h0 >= H
        if not touches and a0 <= max_hole:
            m = lb == i
            if (cv2.dilate(m.astype(np.uint8), ell(2)) > 0)[~person].sum() == 0:     # fully inside the person
                skin[m] = True
    return skin, {"area": area, "dark_frac": float(keep.sum()) / area, "ref_y": float(ref), "gear": keep, "excluded": ex}

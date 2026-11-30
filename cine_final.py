#!/usr/bin/env python3
"""From fused SAM 3.1 keyframe masks to final per-frame class alphas.

 1. Odd frames: optical-flow (DIS) warp of both neighbouring SAM keyframes,
    averaged (frames with their own detector anchor use it directly).
 2. Edge snap: guided filter on the real frame, choked into a narrow band
    around the SAM boundary, so alphas follow the physical silhouette without
    halos (matte.snap_diver_alpha).
 3. Partition: body_total = body + shorts; classes are made mutually
    exclusive with a fixed priority (stick > shorts > fins > body).
 4. Motion-compensated temporal smoothing of the alphas.

Output: masks/dive_cine/final/<cls>/<frame>.png  (uint8 alpha), cls in
        {body, shorts, stick, fins}; "body" here is the whole diver silhouette
        (shorts included, stick and fins excluded).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from cine_util import MROOT, frame, read_mask  # noqa: E402
from matte import snap_diver_alpha  # noqa: E402

CLS = ["body", "shorts", "stick", "fins"]
_dis = None


def _gray_half(i: int) -> np.ndarray:
    g = cv2.cvtColor(frame(i), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def flow_to(src: int, dst: int) -> np.ndarray:
    """Dense flow, full-res, such that dst(x) ~ src(x + flow(x)) is NOT what we want:
    we want to sample frame `src` masks into frame `dst`, so compute the flow FROM dst
    TO src (where in src does each dst pixel come from)."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = _dis.calc(_gray_half(dst), _gray_half(src), None)
    H, W = frame(dst).shape[:2]
    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) * 2.0
    return f.astype(np.float32)


def warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    H, W = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def read_soft(root: str, cls: str, f: int):
    m = cv2.imread(str(MROOT / root / cls / f"{f:05d}.png"), 0)
    return None if m is None else m.astype(np.float32) / 255.0


def raw_soft(cls: str, t: int, n: int = 433):
    """Soft SAM mask of class cls on frame t (keyframe copy, or flow interpolation)."""
    m = read_soft("fused", cls, t)
    if m is not None:
        return m
    parts = []
    for nb in (t - 1, t + 1):
        if 0 <= nb < n:
            s = read_soft("fused", cls, nb)
            if s is not None:
                parts.append(warp(s, flow_to(nb, t)))
    return np.mean(parts, 0) if parts else None


def finalize_frame(t: int, n: int = 433):
    x = frame(t).astype(np.float32) / 255.0
    raw = {c: raw_soft(c, t, n) for c in CLS}
    H, W = x.shape[:2]
    z = np.zeros((H, W), np.float32)
    body_x, shorts, stick, fins = (raw[c] if raw[c] is not None else z for c in CLS)
    body_total = np.maximum(body_x, shorts)
    snapped = {}
    for name, m in (("body", body_total), ("shorts", shorts), ("stick", stick), ("fins", fins)):
        b = m > 0.5
        snapped[name] = snap_diver_alpha(b, x) if b.any() else z
    # exclusive partition, priority stick > shorts > fins; body keeps the rest
    stick_a = snapped["stick"]
    shorts_a = np.minimum(snapped["shorts"], 1 - stick_a)
    fins_a = np.minimum(snapped["fins"], 1 - np.maximum(stick_a, shorts_a))
    body_a = np.minimum(snapped["body"], 1 - np.maximum.reduce([stick_a, fins_a]))
    return {"body": body_a, "shorts": np.minimum(shorts_a, body_a + 1e-3), "stick": stick_a, "fins": fins_a}


def run(frames=None, n: int = 433, log=print):
    frames = range(n) if frames is None else frames
    for t in frames:
        a = finalize_frame(t, n)
        for c, m in a.items():
            p = MROOT / "final_raw" / c / f"{t:05d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8))
        if t % 50 == 0:
            log("finalised", t)


def smooth(frames=None, n: int = 433, wt=(0.25, 0.5, 0.25), log=print):
    """Motion-compensated 3-tap temporal smoothing of final_raw -> final."""
    frames = range(n) if frames is None else frames
    for t in frames:
        for c in CLS:
            cur = read_soft("final_raw", c, t)
            acc, wsum = wt[1] * cur, wt[1]
            for nb, w in ((t - 1, wt[0]), (t + 1, wt[2])):
                if 0 <= nb < n:
                    s = read_soft("final_raw", c, nb)
                    if s is not None:
                        acc += w * warp(s, flow_to(nb, t)); wsum += w
            out = acc / wsum
            p = MROOT / "final" / c / f"{t:05d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
        if t % 50 == 0:
            log("smoothed", t)


if __name__ == "__main__":
    run()
    smooth()

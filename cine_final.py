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

import functools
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


@functools.lru_cache(maxsize=32)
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


_KEYS: dict = {}
MAX_DIST = {"body": 6, "shorts": 14, "stick": 6, "fins": 10}   # max frames to a usable SAM keyframe
DISAGREE: dict = {}


def keys_of(cls: str) -> list[int]:
    if cls not in _KEYS:
        _KEYS[cls] = sorted(int(p.stem) for p in (MROOT / "fused" / cls).glob("*.png"))
    return _KEYS[cls]


def raw_soft(cls: str, t: int, n: int = 433):
    """Soft SAM mask of class cls on frame t: the keyframe itself, or the distance-weighted
    blend of the flow-warped left and right SAM keyframes (each used only if within
    MAX_DIST frames). Their IoU is recorded in DISAGREE[(cls, t)]."""
    ks = keys_of(cls)
    if t in ks:
        return read_soft("fused", cls, t)
    left = max((k for k in ks if k < t), default=None)
    right = min((k for k in ks if k > t), default=None)
    if left is not None and t - left > MAX_DIST[cls]:
        left = None
    if right is not None and right - t > MAX_DIST[cls]:
        right = None
    wl = wr = None
    if left is not None:
        wl = warp(read_soft("fused", cls, left), flow_to(left, t))
    if right is not None:
        wr = warp(read_soft("fused", cls, right), flow_to(right, t))
    if wl is not None and wr is not None:
        w = (t - left) / (right - left)
        a, b = wl > 0.5, wr > 0.5
        u = (a | b).sum()
        DISAGREE[(cls, t)] = float((a & b).sum() / u) if u else 1.0
        return (1 - w) * wl + w * wr
    return wl if wl is not None else wr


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
        if name == "stick" and b.any():
            # the interactive decode can leak onto the dark snorkel tube: keep the piece
            # that reaches the bottom of the frame (the stick), drop the rest
            n_, lbl, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
            if n_ > 2:
                bottom = [i for i in range(1, n_) if st[i, 1] + st[i, 3] >= H - 3]
                keep = max(bottom or range(1, n_), key=lambda i: st[i, 4])
                b = lbl == keep
        snapped[name] = snap_diver_alpha(b, x) if b.any() else z
    # exclusive partition, priority stick > shorts > fins; body keeps the rest
    stick_a = snapped["stick"]
    shorts_a = np.minimum(snapped["shorts"], 1 - stick_a)
    fins_a = np.minimum(snapped["fins"], 1 - np.maximum(stick_a, shorts_a))
    body_a = np.minimum(snapped["body"], 1 - np.maximum.reduce([stick_a, fins_a]))
    return {"body": body_a, "shorts": np.minimum(shorts_a, body_a + 1e-3), "stick": stick_a, "fins": fins_a}


def run(frames=None, n: int = 433, log=print):
    frames = range(n) if frames is None else frames
    import json
    for t in frames:
        a = finalize_frame(t, n)
        for c, m in a.items():
            p = MROOT / "final_raw" / c / f"{t:05d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8))
        if t % 50 == 0:
            log("finalised", t)
    (MROOT / "interp_disagree.json").write_text(json.dumps(
        {f"{c}:{t}": v for (c, t), v in DISAGREE.items()}))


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

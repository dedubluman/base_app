#!/usr/bin/env python3
"""Fill raw/<part>/<frame>.png for the swim-away phase (frames >= START) by
interpolating SAM 3.1 detector masks (keyframes every 12 frames for all parts,
every 4 frames for person + shorts) with chained DIS optical flow.

For a frame t between detections a < t < b of a part: the left mask is warped
forward frame-by-frame, the right mask backward; they are blended linearly in
time (exact on detection frames).  If only one side has a detection within
MAXD frames, that side is used up to half the gap and faded out beyond.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from uwskin.build_masks import Flow, FLOW_SCALE

PARTS = ["person", "hair", "snorkel", "flipper", "watch", "shorts"]
RAW = WORK / "raw"
KF = WORK / "kf"
H, W = 1078, 1232
START = int(sys.argv[1]) if len(sys.argv) > 1 else 196
LAST = 293
MAXD = 14


def detections():
    det = {p: {} for p in PARTS}
    for root, metaf in ((KF, KF / "kf_meta.json"), (KF / "dense", KF / "dense_meta.json")):
        if not metaf.exists():
            continue
        meta = json.loads(metaf.read_text())
        for f, parts in meta.items():
            f = int(f)
            if f < START - 12:
                continue
            for p, ents in parts.items():
                if not ents:
                    continue
                acc = np.zeros((H, W), np.float32)
                for e in ents:
                    m = cv2.imread(str(root / f"{f:05d}" / e["file"]), 0)
                    if m is not None:
                        acc = np.maximum(acc, (m > 127).astype(np.float32))
                det[p][f] = acc
    return det


def step(F, M, src, dst):
    """Move mask M of frame src onto frame dst (adjacent frames)."""
    f = F.f(dst, src)                                   # dst -> src
    h, w = f.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = cv2.resize((xx + f[..., 0]) / FLOW_SCALE, (W, H), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize((yy + f[..., 1]) / FLOW_SCALE, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(M, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def chain(F, M, a, b):
    """masks for frames a..b (inclusive, direction by sign) starting from M at a."""
    out = {a: M}
    s = 1 if b >= a else -1
    cur = M
    for t in range(a + s, b + s, s):
        cur = step(F, cur, t - s, t)
        out[t] = cur
    return out


def main():
    det = detections()
    F = Flow()
    for p in PARTS:
        (RAW / p).mkdir(parents=True, exist_ok=True)
    for p in PARTS:
        fr = sorted(det[p])
        out = {}
        for t in range(START, LAST + 1):
            left = max((f for f in fr if f <= t), default=None)
            right = min((f for f in fr if f >= t), default=None)
            if left == t or right == t:
                out[t] = det[p][t]; continue
            if left is not None and right is not None and right - left <= 2 * MAXD:
                if t == left + 1 or t not in out:
                    pass
            out[t] = None
        # segments between consecutive detections
        for a, b in zip(fr[:-1], fr[1:]):
            if b < START or a > LAST:
                continue
            gap = b - a
            if gap <= 2 * MAXD:
                fa = chain(F, det[p][a], a, b - 1) if gap > 1 else {a: det[p][a]}
                fb = chain(F, det[p][b], b, a + 1) if gap > 1 else {b: det[p][b]}
                for t in range(a + 1, b):
                    w = (t - a) / gap
                    out[t] = (1 - w) * fa[t] + w * fb[t]
            else:                                           # lone detection: one side, half gap, fade
                fa = chain(F, det[p][a], a, a + MAXD)
                for t in range(a + 1, min(b, a + MAXD + 1)):
                    out[t] = fa[t] * max(0.0, 1 - (t - a) / MAXD)
                fb = chain(F, det[p][b], b, b - MAXD)
                for t in range(max(a + 1, b - MAXD), b):
                    out[t] = fb[t] * max(0.0, 1 - (b - t) / MAXD)
        # frames before the first / after the last detection of this part
        if fr:
            if fr[0] > START:
                ch = chain(F, det[p][fr[0]], fr[0], max(START, fr[0] - MAXD))
                for t in range(max(START, fr[0] - MAXD), fr[0]):
                    out[t] = ch[t] * max(0.0, 1 - (fr[0] - t) / MAXD)
            if fr[-1] < LAST:
                ch = chain(F, det[p][fr[-1]], fr[-1], min(LAST, fr[-1] + MAXD))
                for t in range(fr[-1] + 1, min(LAST, fr[-1] + MAXD) + 1):
                    out[t] = ch[t] * max(0.0, 1 - (t - fr[-1]) / MAXD)
        n = 0
        for t in range(START, LAST + 1):
            m = out.get(t)
            if m is None:
                m = np.zeros((H, W), np.float32)
            cv2.imwrite(str(RAW / p / f"{t:05d}.png"), np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8)); n += 1
        print(f"[interp] {p}: detections at {len(fr)} frames, wrote {n} frames", flush=True)
        F.cache.clear()


if __name__ == "__main__":
    main()

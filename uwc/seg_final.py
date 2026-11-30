#!/usr/bin/env python3
"""Final per-frame class masks from the fused SAM 3.1 tracks and the per-frame SAM 3.1 detections.

body_t   weighted vote of: tracker union (person+parts), the SAM detection of the diver on this frame, and the
         detections of the neighbouring frames warped onto this one with optical flow. Independent errors do
         not survive the vote (e.g. an arm the tracker lost, a frame the detector missed).
parts    hair / shorts / watch / dive mask are clipped to the diver; snorkel and stick are not.
classes  exclusive label priority  stick > watch > mask > snorkel > hair > shorts > skin.
conf     0 where the diver is not visible (splash frames: no detection on neighbouring frames), with a ramp.

Outputs  work/masks_final/{skin,hair,mask,snorkel,shorts,watch,stick}/{t:05d}.png and work/conf.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *
from uwc.seg_detect import load_det
from uwc.flow import flow, warp_back, iou

RAW = WORK / "masks_raw"
FIN = WORK / "masks_final"
PRIO = ["stick", "watch", "mask", "snorkel", "hair", "shorts"]          # skin is the remainder
PARTS_CLIPPED = {"hair", "shorts", "watch", "mask"}


def raw(obj, t):
    p = RAW / obj / f"{t:05d}.png"
    return (cv2.imread(str(p), 0) > 127) if p.exists() else None


def det(t, thr=0.5):
    ms, pr = load_det("person", t)
    if not ms:
        return None
    k = int(np.argmax(pr))
    return ms[k] if pr[k] >= thr and ms[k].sum() > 1500 else None


def clean(m, min_area=40):
    """Drop speckle and fill pin-holes."""
    m8 = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= min_area
    m8 = keep[lab].astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return m8 > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=304)
    a = ap.parse_args()
    for c in ["skin"] + PRIO:
        (FIN / c).mkdir(parents=True, exist_ok=True)
    dets = {t: det(t) for t in range(a.n)}
    imgs = {}
    def img(t):
        if t not in imgs:
            if len(imgs) > 6: imgs.pop(next(iter(imgs)))
            imgs[t] = cv2.imread(str(FRAMES / f"{t:05d}.png"))
        return imgs[t]
    stats = {}
    vis = np.zeros(a.n, bool)
    for t in range(a.n):
        h, w = img(t).shape[:2]
        z = np.zeros((h, w), bool)
        parts = {n: (raw(n, t) if raw(n, t) is not None else z) for n in PRIO + ["person"]}
        U = parts["person"] | parts["hair"] | parts["mask"] | parts["shorts"] | parts["watch"]
        votes, wts = [U.astype(np.float32)], [1.0]
        if dets.get(t) is not None:
            votes.append(dets[t].astype(np.float32)); wts.append(1.5)
        for tt in (t - 1, t + 1):
            if 0 <= tt < a.n and dets.get(tt) is not None:
                fl = flow(img(t), img(tt))
                votes.append(warp_back(dets[tt].astype(np.float32), fl)); wts.append(0.7)
        body = (sum(v * wt for v, wt in zip(votes, wts)) / sum(wts)) > 0.5
        body = clean(body | (U & (len(votes) == 1)), 120)
        near = cv2.dilate(body.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        taken = z.copy()
        out = {}
        for n in PRIO:
            m = parts[n]
            if n in PARTS_CLIPPED:
                m = m & near
            m = clean(m, 25) & ~taken if n != "stick" else m
            out[n] = m
            taken |= m
        # the body mask covers hair/mask/shorts etc. (they lie on the diver); skin is what no part claims.
        # Thin slivers between parts and the body edge are absorbed into the parts (dilate by 2 px) so
        # no skin-graded halo is left around gear.
        gear_grow = cv2.dilate((taken & ~out["stick"]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        skin = body & ~taken & ~(gear_grow & ~body)
        skin = clean(skin, 60)
        out["skin"] = skin
        for n, m in out.items():
            cv2.imwrite(str(FIN / n / f"{t:05d}.png"), m.astype(np.uint8) * 255)
        stats[t] = {n: int(m.sum()) for n, m in out.items()}
        stats[t]["body"] = int(body.sum()); stats[t]["votes"] = len(votes)
        vis[t] = dets.get(t) is not None
    # visibility: the diver is visible on frame t if any detection exists within +-2 frames
    conf = np.zeros(a.n, np.float32)
    for t in range(a.n):
        conf[t] = 1.0 if any(vis[max(0, t - 2):t + 3]) else 0.0
    # 4-frame ramps both ways so the diver grade fades instead of popping
    k = np.ones(5) / 5
    conf = np.convolve(np.pad(conf, 2, mode="edge"), k, mode="valid")
    (WORK / "conf.json").write_text(json.dumps({str(t): round(float(c), 3) for t, c in enumerate(conf)}))
    (WORK / "final_stats.json").write_text(json.dumps(stats))
    low = [t for t in range(a.n) if conf[t] < 0.99]
    print("frames with reduced diver confidence:", low)
    sk = np.array([stats[t]["skin"] for t in range(a.n)])
    print("skin area min/median/max:", sk.min(), int(np.median(sk)), sk.max())


if __name__ == "__main__":
    main()

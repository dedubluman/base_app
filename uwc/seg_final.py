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

RAW = WORK / ("masks_filled" if (WORK / "masks_filled").exists() else "masks_raw")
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
    rep = json.loads((WORK / "seg_report.json").read_text())
    def hair_unreliable(t):
        """SAM's hair track is trusted only where forward and backward passes agree."""
        d = rep.get("hair", {}).get(str(t))
        return d is None or d["area"] < 3000 or d["iou_fb"] < 0.85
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
            if n == "snorkel" and m.any():
                # the tube is ~14 px wide: anything thicker is the tracker bleeding onto the face/neck
                dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
                core = (dt > 15).astype(np.uint8)
                m = m & ~(cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0)
            if n in PARTS_CLIPPED:
                m = m & near
            m = clean(m, 25) & ~taken if n != "stick" else m
            out[n] = m
            taken |= m
        # dark-head recovery: where SAM missed hair / the black dive mask, very dark pixels around the head are
        # not skin (skin is never that dark once the water cast is removed). Only when skin is clearly brighter
        # than gear (not in the backlit silhouette frames, where SAM's own part masks are used).
        L = cv2.GaussianBlur(cv2.cvtColor(img(t), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, (0, 0), 1.0)
        skin0 = body & ~taken
        rec = z
        if skin0.sum() > 4000 and float(np.median(L[skin0])) >= 0.28 and hair_unreliable(t):
            head = cv2.dilate((out["snorkel"] | out["hair"] | out["mask"]).astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (181, 181))) > 0
            region = head & body & ~(taken & ~out["hair"])            # undecided pixels + current hair
            vals = L[region]
            if vals.size > 3000:
                from skimage.filters import threshold_otsu
                th = float(threshold_otsu(vals))
                lo_, hi_ = float(vals[vals < th].mean()), float(vals[vals >= th].mean())
                # hair/skin must be clearly separable: otherwise (flat-lit head) keep SAM's own mask only
                if hi_ - lo_ > 0.12 and hi_ >= 0.26:
                    cand = clean((L < min(th, 0.40)) & region & ~out["hair"], 150)
                    # keep only dark regions connected to what SAM already identified as head gear
                    seed_ = cv2.dilate((out["hair"] | out["mask"] | out["snorkel"]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                    n2, lab2, _, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
                    keep2 = np.zeros(n2, bool)
                    keep2[np.unique(lab2[cand & seed_])] = True; keep2[0] = False
                    rec = keep2[lab2] | out["hair"]
                    rec = cv2.morphologyEx(rec.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
                    inv = (~rec).astype(np.uint8)
                    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(inv)
                    for k_ in range(1, n_):          # fill enclosed holes (sun glint on the crown)
                        if st_[k_, 4] < 900 and st_[k_, 0] > 0 and st_[k_, 1] > 0:
                            rec[lab_ == k_] = True
                    rec = rec & (body | rec) & ~(taken & ~out["hair"])
                    taken |= rec & ~taken
                    out["hair"] = out["hair"] | rec
                    rec = rec & ~parts["hair"]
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
        stats[t]["body"] = int(body.sum()); stats[t]["votes"] = len(votes); stats[t]["recovered_dark"] = int(rec.sum())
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

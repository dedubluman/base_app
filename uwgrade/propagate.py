#!/usr/bin/env python3
"""Anti-drift mask propagation between SAM 3.1 keyframes.

Every in-between frame's alpha = bidirectional optical-flow warp of the two
bracketing SAM keyframes (forward chain from the previous keyframe, backward
chain from the next), cross-faded by temporal distance, so the error is zero
at each keyframe and never accumulates beyond half a stride. The result is
snapped to image edges with a guided filter (frame luminance as guide), then
lightly smoothed over time. Includes a leave-one-keyframe-out IoU validation.

    python -m uwgrade.propagate --name rock [--validate]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2, numpy as np

REPO = Path(__file__).resolve().parents[1]
FS = 0.5  # flow scale


def load_gray(frames_dir: Path, n: int):
    g = []
    for i in range(n):
        im = cv2.imread(str(frames_dir / f"{i:05d}.jpg"), 0)
        g.append(cv2.resize(im, None, fx=FS, fy=FS, interpolation=cv2.INTER_AREA))
    return g


def pullback_flows(g):
    """flow[t]: maps a pixel of frame t+1 to its position in frame t (backward flow t+1 -> t)."""
    out = []
    for t in range(len(g) - 1):
        out.append(cv2.calcOpticalFlowFarneback(g[t + 1], g[t], None, 0.5, 4, 21, 3, 7, 1.5, 0).astype(np.float16))
    return out


def pullforward_flows(g):
    """flowF[t]: maps a pixel of frame t to its position in frame t+1 (used for backward chain)."""
    out = []
    for t in range(len(g) - 1):
        out.append(cv2.calcOpticalFlowFarneback(g[t], g[t + 1], None, 0.5, 4, 21, 3, 7, 1.5, 0).astype(np.float16))
    return out


def warp(m, flow):
    h, w = m.shape; flow = flow.astype(np.float32)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(m, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def chain(m0, a, b, FB, FF):
    """warp mask m0 (frame a) to every frame in [a..b] (a<b forward, a>b backward). Returns dict."""
    res = {a: m0}; m = m0
    if b > a:
        for t in range(a, b):   # frame t -> t+1 : pull back with flow(t+1 -> t)
            m = warp(m, FB[t]); res[t + 1] = m
    else:
        for t in range(a, b, -1):  # frame t -> t-1 : pull back with flow(t-1 -> t)
            m = warp(m, FF[t - 1]); res[t - 1] = m
    return res


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)


def guided(I, p, r, eps):
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp; var = box(I * I, r) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return box(a, r) * I + box(b, r)


def refine(alpha, guide_full, r=6, eps=2e-3, soft=0.12):
    """alpha float [0,1] full-res; guide gray float [0,1]. Edge-snap + soft threshold."""
    a = guided(guide_full, alpha.astype(np.float32), r, eps)
    a = np.clip((a - 0.5) / soft + 0.5, 0, 1)
    return a * a * (3 - 2 * a)


def interpolate(kfm: dict, FB, FF, n: int, half_shape):
    """kfm: {frame: float mask at half-res}. returns [n] list of half-res float alphas."""
    ks = sorted(kfm); out = [None] * n
    for i in range(n):
        if i in kfm: out[i] = kfm[i]; continue
        prev = [k for k in ks if k < i]; nxt = [k for k in ks if k > i]
        if prev and nxt:
            a, b = prev[-1], nxt[0]
            f = chain(kfm[a], a, b, FB, FF)[i]; g = chain(kfm[b], b, a, FB, FF)[i]
            w = (i - a) / (b - a)
            out[i] = (1 - w) * f + w * g
        else:
            k = prev[-1] if prev else nxt[0]
            out[i] = chain(kfm[k], k, i, FB, FF)[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stem", default="dive")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--temporal", type=int, default=1, help="temporal smoothing radius (frames)")
    a = ap.parse_args()
    mdir = REPO / "masks" / f"{a.stem}__{a.name}"
    meta = json.loads((mdir / "meta.json").read_text())
    n, W, H = meta["n_frames"], meta["w"], meta["h"]
    fr = REPO / ".cache" / f"sam_frames_{a.stem}"
    g = load_gray(fr, n)
    FB, FF = pullback_flows(g), pullforward_flows(g)
    hs = g[0].shape
    kfm = {k: cv2.resize((cv2.imread(str(mdir / f"kf_{k:05d}.png"), 0) > 127).astype(np.float32), (hs[1], hs[0]),
                         interpolation=cv2.INTER_AREA) for k in meta["keyframes"]}
    report = {}
    if a.validate:
        ks = sorted(kfm); ious = []
        for j in range(1, len(ks) - 1):
            sub = {k: kfm[k] for k in ks if k != ks[j]}
            a0, b0, i = ks[j - 1], ks[j + 1], ks[j]
            f = chain(sub[a0], a0, b0, FB, FF)[i]; gg = chain(sub[b0], b0, a0, FB, FF)[i]
            w = (i - a0) / (b0 - a0); p = ((1 - w) * f + w * gg) > 0.5; t = kfm[i] > 0.5
            u = (p | t).sum(); ious.append(float((p & t).sum() / u) if u else 1.0)
        report = {"loo_iou_mean": float(np.mean(ious)), "loo_iou_min": float(np.min(ious)), "n": len(ious)}
        print(f"[prop:{a.name}] leave-one-keyframe-out (span {2*meta['stride']}f) IoU mean {report['loo_iou_mean']:.3f} "
              f"min {report['loo_iou_min']:.3f}", flush=True)
    al = interpolate(kfm, FB, FF, n, hs)
    # temporal smoothing (centered, weights 1-2-1 style) before edge refinement
    r = a.temporal
    sm = [sum(al[min(max(i + d, 0), n - 1)] * (r + 1 - abs(d)) for d in range(-r, r + 1)) /
          sum(r + 1 - abs(d) for d in range(-r, r + 1)) for i in range(n)] if r else al
    out = REPO / ".cache" / f"alpha_{a.stem}_{a.name}"; out.mkdir(exist_ok=True, parents=True)
    for i in range(n):
        gi = cv2.imread(str(fr / f"{i:05d}.jpg"), 0).astype(np.float32) / 255
        up = cv2.resize(sm[i], (W, H), interpolation=cv2.INTER_LINEAR)
        ref = refine(up, gi)
        cv2.imwrite(str(out / f"{i:05d}.png"), (ref * 255 + 0.5).astype(np.uint8))
    (out / "report.json").write_text(json.dumps(report))
    print(f"[prop:{a.name}] wrote {n} alpha frames -> {out}", flush=True)

if __name__ == "__main__":
    main()

"""Seed mask for MatAnyone: SAM 3.1 (CPU, fp32) on a diver-centred crop (bbox + 12 % margin, squashed to the native
1008x1008 input), mask resampled to the crop's full resolution, snapped to the real edge with a guided filter,
holes filled, small components dropped.   python -m pipeline.mat_seed --frame 93
Writes work/mat/seed_{frame}.png (full-frame 8-bit, 0/255) and work/mat/seed_{frame}_crop.jpg for inspection."""
import argparse, json, sys
import numpy as np, cv2
from scipy import ndimage as ndi
from .common import *

MAT = WORK / "mat"


def seed_crop(f, pad=0.12, src="masks_final"):
    m = cv2.imread(str(WORK / src / f"{f:05d}.png"), cv2.IMREAD_GRAYSCALE) > 127
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = x1 - x0, y1 - y0
    cx0, cy0 = int(max(x0 - pad * w, 0)), int(max(y0 - pad * h, 0))
    cx1, cy1 = int(min(x1 + pad * w, FULL_W)), int(min(y1 + pad * h, FULL_H))
    return (cx0, cy0, cx1 - cx0, cy1 - cy0), (x0, y0, x1, y1), m


def clean(binary, luma_crop, rgb_crop):
    """guided-filter edge snap + hole fill + component clean (seed only; MatAnyone refines the matte)"""
    soft = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), 1.0)
    r = max(3, int(round(min(binary.shape) / 400)))
    al = guided_filter(luma_crop.astype(np.float32), soft, r, 1e-3)
    b = al > 0.5
    lab, n = ndi.label(~b)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
    sizes = ndi.sum(~b, lab, np.arange(1, n + 1)) if n else []
    for k, s in enumerate(sizes, 1):
        if k not in border and s < 0.01 * b.sum():
            b[lab == k] = True
    lab, n = ndi.label(b)
    if n > 1:
        sizes = ndi.sum(b, lab, np.arange(1, n + 1))
        keep = np.isin(lab, [k + 1 for k, s in enumerate(sizes) if s >= 0.004 * sizes.max()])
        b = keep
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=93)
    ap.add_argument("--text", default="person")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bbox-src", default="masks_final", help="mask dir whose bbox places the crop")
    ap.add_argument("--pad", type=float, default=0.12)
    ap.add_argument("--point", action="append", default=[], help="positive click x,y in full-frame px (repeatable): refines the instance on this frame")
    ap.add_argument("--out", default=None, help="output name (default seed_<frame>)")
    ap.add_argument("--extra", default=None, help="optional second text prompt whose mask is unioned (e.g. snorkel)")
    a = ap.parse_args()
    import torch, shutil
    torch.set_num_threads(a.threads)
    sys.path.insert(0, str(REPO))
    from pipeline.sam_cpu_fp32 import load_predictor
    f = a.frame
    (cx, cy, cw, ch), (bx0, by0, bx1, by1), old = seed_crop(f, a.pad, a.bbox_src)
    rgb = load16(DEN16 / f"{f:04d}.png")[cy:cy + ch, cx:cx + cw]
    d = WORK / "cache" / f"seed_{f}"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    im = cv2.resize(rgb, (1008, 1008), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(d / "00000.jpg"), np.clip(im[:, :, ::-1] * 255 + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 97])
    pad = 0.02
    box = [max((bx0 - cx) / cw - pad, 0), max((by0 - cy) / ch - pad, 0), 0, 0]
    box[2] = min((bx1 - cx) / cw + pad, 1) - box[0]; box[3] = min((by1 - cy) / ch + pad, 1) - box[1]
    pred = load_predictor(REPO)
    sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
    o = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": a.text,
                             "bounding_boxes": [box], "bounding_box_labels": [1]})["outputs"]
    ids = list(np.asarray(o["out_obj_ids"]).tolist()); ms = np.asarray(o["out_binary_masks"]) > 0
    oldc = cv2.resize(old[cy:cy + ch, cx:cx + cw].astype(np.uint8), (1008, 1008), interpolation=cv2.INTER_NEAREST) > 0
    iou = lambda p, q: (p & q).sum() / max((p | q).sum(), 1)
    sc = [iou(ms[j], oldc) for j in range(len(ids))]
    j = int(np.argmax(sc)); print("SAM instances", ids, "iou vs previous SAM mask", np.round(sc, 3), "->", ids[j], flush=True)
    m = ms[j]
    if a.extra:
        o2 = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": a.extra})["outputs"]
        if len(o2["out_obj_ids"]):
            m2 = np.asarray(o2["out_binary_masks"]) > 0
            pr = np.asarray(o2.get("out_probs", np.zeros(len(m2))))
            print("extra prompt:", a.extra, "instances", len(m2), "probs", np.round(pr, 2).tolist(), flush=True)
            for k in range(len(m2)):
                if pr[k] > 0.4:
                    m = m | m2[k]
    if a.point:
        pts = [[(float(q.split(",")[0]) - cx) / cw, (float(q.split(",")[1]) - cy) / ch] for q in a.point]
        o3 = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "obj_id": int(ids[j]),
                                  "points": pts, "point_labels": [1] * len(pts), "clear_old_points": False})["outputs"]
        ids3 = list(np.asarray(o3["out_obj_ids"]).tolist()); ms3 = np.asarray(o3["out_binary_masks"]) > 0
        if ids[j] in ids3:
            m = m | ms3[ids3.index(ids[j])]
        print("point refine: instances", ids3, "area before/after", int(ms[j].sum()), int(m.sum()), flush=True)
    pred.handle_request({"type": "close_session", "session_id": sid})
    # --- to crop resolution: smooth upsample of the 1008x1008 soft mask, then edge snap
    soft = cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5), (cw, ch), interpolation=cv2.INTER_CUBIC)
    b = clean(soft > 0.5, luma(rgb), rgb)
    full = np.zeros((FULL_H, FULL_W), np.uint8); full[cy:cy + ch, cx:cx + cw] = b.astype(np.uint8) * 255
    MAT.mkdir(exist_ok=True)
    cv2.imwrite(str(MAT / f"{a.out or 'seed_' + str(f)}.png"), full)
    print(f"seed f{f}: area {int(b.sum())} px ({b.mean()*100:.1f}% of crop), previous-SAM iou {iou(b, old[cy:cy+ch, cx:cx+cw]):.3f}", flush=True)


if __name__ == "__main__":
    main()

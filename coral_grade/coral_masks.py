#!/usr/bin/env python3
"""SAM 3.1 (CPU) subject masks, one independent SAM run per frame.

    python coral_grade/coral_masks.py --start 1 --end 90       # frame range (1-based, inclusive)
    python coral_grade/coral_masks.py                          # all frames
    python coral_grade/coral_masks.py --image ref.jpg --out ref_mask.png

Every frame gets its own SAM 3.1 session + text prompt (no propagation, no skipping).
The previous frame's mask is only used to choose WHICH detected instance is the colony.
Resumable: masks/frame_NNNNNN.png that already exist are skipped.
"""
import argparse, os, shutil, sys, time
from pathlib import Path
import cv2, numpy as np, torch, yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from shades.config import Masking          # noqa: E402
from shades.masking import _build_predictor  # noqa: E402


def load_cfg():
    return yaml.safe_load((Path(__file__).with_name("config.yaml")).read_text())


def detect(pred, sess_dir, bgr, prompt, thr, jpeg_q, box=None):
    """One SAM 3.1 run on a single image. Returns (masks[N,H,W] bool, probs[N])."""
    shutil.rmtree(sess_dir, ignore_errors=True); sess_dir.mkdir(parents=True)
    cv2.imwrite(str(sess_dir / "00000.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    sid = pred.handle_request({"type": "start_session", "resource_path": str(sess_dir)})["session_id"]
    req = {"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": prompt,
           "output_prob_thresh": thr}
    if box is not None:                      # optional refinement box, xywh normalised
        req["bounding_boxes"] = [box]; req["bounding_box_labels"] = [1]
    out = pred.handle_request(req)["outputs"]
    pred.handle_request({"type": "close_session", "session_id": sid})
    ms = [np.asarray(m) > 0 for m in out["out_binary_masks"]]
    pr = list(out.get("out_probs", [])) or [1.0] * len(ms)
    h, w = bgr.shape[:2]
    ms = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR) > 0 if m.shape != (h, w) else m for m in ms]
    return ms, [float(p) for p in pr]


def choose(ms, pr, prev, overlap_min):
    """Pick the colony among detections; prev mask (if any) disambiguates."""
    cand = [(m, p) for m, p in zip(ms, pr) if m.any()]
    if not cand:
        return None
    if prev is not None:
        pd = cv2.dilate(prev.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        keep = [m for m, p in cand if (m & pd).sum() / m.sum() >= overlap_min]
        if keep:
            return np.logical_or.reduce(keep)
        return None
    best = max(cand, key=lambda c: c[1])[0]
    bd = cv2.dilate(best.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    return np.logical_or.reduce([best] + [m for m, p in cand if m is not best and (m & bd).sum() / m.sum() >= 0.5])


def bbox_of(m, pad):
    """Normalised xywh box around a mask, padded by `pad` of its size (hint for the next frame)."""
    h, w = m.shape
    ys, xs = np.where(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    x0, y0 = max(x0 - pad * bw, 0), max(y0 - pad * bh, 0)
    x1, y1 = min(x1 + pad * bw, w), min(y1 + pad * bh, h)
    return [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]


def clean(m):
    m8 = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, 8)
    if n > 2:                                    # drop specks, keep substantial components
        big = st[1:, cv2.CC_STAT_AREA].max()
        m8 = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.05 * big]).astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnt, _ = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)   # fill small holes
    out = m8.copy()
    for c in cnt:
        if cv2.contourArea(c) < 400:
            cv2.drawContours(out, [c], -1, 1, -1)
    return out > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1); ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--image"); ap.add_argument("--out")
    ap.add_argument("--box", type=float, nargs=4, help="first-frame refinement box x y w h (normalised)")
    a = ap.parse_args()
    cfg = load_cfg(); mc = cfg["masking"]
    work = REPO / cfg["paths"]["work_dir"]
    torch.set_num_threads(os.cpu_count())
    pred, on_gpu = _build_predictor(Masking(max_num_objects=8, detector_batch=1), REPO, REPO / ".cache")
    assert not on_gpu
    sess = work / "sam_one"
    if a.image:
        bgr = cv2.imread(a.image)
        ms, pr = detect(pred, sess, bgr, mc["prompt"], mc["threshold"], mc["jpeg_quality"], a.box)
        m = choose(ms, pr, None, 0.5)
        assert m is not None, "no detection on reference"
        cv2.imwrite(a.out, clean(m).astype(np.uint8) * 255)
        print(f"[sam] image mask area {clean(m).sum()} ({len(ms)} dets, probs {np.round(pr, 2).tolist()})")
        return
    import json
    import coral_locate as loc
    fr_dir, md = work / "frames", work / "masks"; md.mkdir(exist_ok=True)
    n = len(list(fr_dir.glob("f_*.png"))); end = a.end or n
    # colour locator (box hint for SAM), trained once on a SAM mask of frame 1 (manual first_box)
    lf = work / "locator.json"
    if not lf.exists():
        b1 = cv2.imread(str(fr_dir / "f_000001.png"))
        ms, pr = detect(pred, sess, b1, mc["prompt"], 0.1, mc["jpeg_quality"], mc["first_box"])
        boot = clean(max(zip(ms, pr), key=lambda c: c[1])[0])
        lf.write_text(json.dumps(loc.train(b1, boot)))
        print(f"[sam] locator trained on frame-1 SAM mask (area {boot.sum()})", flush=True)
    T = json.loads(lf.read_text())
    prev = None; fb = 0; retry = 0; ious = []; t0 = time.time(); done = 0
    qc = open(md / "qc.csv", "a")
    if a.start > 1 and (md / f"frame_{a.start - 1:06d}.png").exists():
        prev = cv2.imread(str(md / f"frame_{a.start - 1:06d}.png"), 0) > 127
    for i in range(a.start, end + 1):
        mp = md / f"frame_{i:06d}.png"
        if mp.exists():
            prev = cv2.imread(str(mp), 0) > 127; continue
        bgr = cv2.imread(str(fr_dir / f"f_{i:06d}.png"))
        h, w = bgr.shape[:2]
        best = None                                   # (iou, mask, prob, pad)
        for k, pad in enumerate(mc["box_pads"]):
            box, rough = loc.locate(bgr, T, pad)
            if box is None:
                continue
            ms, pr = detect(pred, sess, bgr, mc["prompt"], mc["threshold"], mc["jpeg_quality"], box)
            cands = [(m, p) for m, p in zip(ms, pr) if m.any()]
            for m, p in cands:                         # keep the detection that agrees with the locator
                m = clean(m)
                ms_ = cv2.resize(m.astype(np.uint8), (rough.shape[1], rough.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                iou = (ms_ & rough).sum() / max((ms_ | rough).sum(), 1)
                if prev is not None:                   # continuity with the previous frame as a tie-break hint
                    pi = (m & prev).sum() / max((m | prev).sum(), 1)
                    iou = 0.8 * iou + 0.2 * pi
                if best is None or iou > best[0]:
                    best = (iou, m, p, pad)
            if best is not None and best[0] >= mc["min_agree"]:
                break
            retry += 1
        ok = best is not None and best[0] >= mc["min_agree"] * 0.6
        if ok and prev is not None:
            r = best[1].sum() / max(prev.sum(), 1)
            ok = mc["area_jump"][0] <= r <= mc["area_jump"][1]
        if not ok:
            if prev is None:
                print(f"[sam] frame {i}: no usable detection and no previous mask", flush=True); sys.exit(2)
            m = prev; fb += 1                          # fallback: previous mask for this frame only
            qc.write(f"{i},fallback,0,0\n")
        else:
            m = best[1]; ious.append(best[0]); qc.write(f"{i},{best[0]:.3f},{best[2]:.2f},{best[3]}\n")
        qc.flush()
        cv2.imwrite(str(mp), m.astype(np.uint8) * 255)
        prev = m; done += 1
        if i % 100 == 0 or i == end:
            print(f"[sam] {i}/{end} done, {time.time() - t0:.0f}s elapsed, {(time.time() - t0) / done:.1f}s/frame, "
                  f"agree {np.mean(ious):.2f}, retries {retry}, fallbacks {fb}", flush=True)


if __name__ == "__main__":
    main()

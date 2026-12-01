#!/usr/bin/env python3
"""SAM 3.1 semantic-layer keyframe masks (union of all instances of a text prompt).

Frames are sub-sampled by --stride (CPU SAM costs ~15 s/frame). Chunks overlap;
seam frames keep the mask of the chunk where the frame is farther from its edge.
Output: masks/<stem>__<name>/kf_<frame:05d>.png (0/255 union mask, source res)
        masks/<stem>__<name>/meta.json
Reuses the repo's CPU port (shades.sam31_cpu) and predictor builder.
"""
from __future__ import annotations
import argparse, gc, json, shutil, time
from pathlib import Path
import cv2, numpy as np
from shades.config import Masking
from shades.masking import _build_predictor, _chunks, extract_jpeg_frames

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=30)
    ap.add_argument("--overlap", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--min-prob", type=float, default=0.0)
    ap.add_argument("--max-objects", type=int, default=24)
    ap.add_argument("--det-thresh", type=float, default=None, help="override detector score / new-object thresholds")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()

    cache = REPO / ".cache"; cache.mkdir(exist_ok=True)
    out = REPO / "masks" / f"{a.input.stem}__{a.name}"
    full = cache / f"sam_frames_{a.input.stem}"
    cfg = Masking(max_num_objects=a.max_objects, detector_batch=2)
    if not full.exists() or not any(full.glob("*.jpg")):
        extract_jpeg_frames(a.input, full, cfg.jpeg_quality)
    n_all = len(list(full.glob("*.jpg")))
    h, w = cv2.imread(str(full / "00000.jpg")).shape[:2]
    end = a.end or n_all
    kfs = list(range(a.start, end, a.stride))
    if kfs[-1] != end - 1 and a.end is None:
        kfs.append(end - 1)
    out.mkdir(parents=True, exist_ok=True)
    done = {int(p.stem[3:]) for p in out.glob("kf_*.png")} if not a.redo else set()
    chunks = _chunks(len(kfs), a.chunk, a.overlap)
    print(f"[sam:{a.name}] {n_all} frames {w}x{h}; {len(kfs)} keyframes, {len(chunks)} chunks, "
          f"prompt={a.prompt!r}", flush=True)
    t0 = time.time()
    pred, on_gpu = _build_predictor(cfg, REPO, cache)
    print(f"[sam:{a.name}] loaded ({'CUDA' if on_gpu else 'CPU'}) {time.time()-t0:.0f}s", flush=True)
    if a.det_thresh is not None:
        for k in ("score_threshold_detection", "new_det_thresh"):
            if hasattr(pred.model, k):
                setattr(pred.model, k, a.det_thresh)
        print(f"[sam:{a.name}] detection thresholds -> {a.det_thresh}", flush=True)
    import psutil
    for ci, (cs, ce) in enumerate(chunks):
        ids = kfs[cs:ce]
        if all(i in done for i in ids):
            print(f"[sam:{a.name}] chunk {ci+1}/{len(chunks)} cached", flush=True); continue
        t1 = time.time()
        cdir = cache / f"sam_chunk_{a.input.stem}_{a.name}"
        shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
        for j, i in enumerate(ids):
            (cdir / f"{j:05d}.jpg").symlink_to(full / f"{i:05d}.jpg")
        sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": a.prompt})
        res: dict[int, np.ndarray] = {}; nobj: dict[int, int] = {}
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid}):
            j = int(resp["frame_index"]); o = resp["outputs"]
            pr = list(o.get("out_probs", [])) or [1.0] * len(o["out_obj_ids"])
            u = np.zeros((h, w), bool); k = 0
            for m, p in zip(o["out_binary_masks"], pr):
                if p is not None and p < a.min_prob: continue
                m = np.asarray(m) > 0
                if m.shape != (h, w): m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                u |= m; k += m.any()
            res[j] = u; nobj[j] = k
        pred.handle_request({"type": "close_session", "session_id": sid})
        for j, i in enumerate(ids):
            # seam: keep the earlier chunk's mask for the first half of the overlap
            if i in done and j < a.overlap // 2 + (a.overlap % 2) and ci > 0: continue
            cv2.imwrite(str(out / f"kf_{i:05d}.png"), res.get(j, np.zeros((h, w), bool)).astype(np.uint8) * 255)
            done.add(i)
        cov = np.mean([res[j].mean() for j in res]) if res else 0
        print(f"[sam:{a.name}] chunk {ci+1}/{len(chunks)} kf {ids[0]}-{ids[-1]} objs/frame "
              f"{np.mean(list(nobj.values())):.1f} cover {cov:.2f} {time.time()-t1:.0f}s "
              f"RSS {psutil.Process().memory_info().rss/2**30:.1f}GB", flush=True)
        gc.collect()
    (out / "meta.json").write_text(json.dumps({"prompt": a.prompt, "stride": a.stride, "keyframes": sorted(int(q.stem[3:]) for q in out.glob("kf_*.png")),
                                               "w": w, "h": h, "n_frames": n_all, "device": "cpu"}))
    print(f"[sam:{a.name}] done {time.time()-t0:.0f}s", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

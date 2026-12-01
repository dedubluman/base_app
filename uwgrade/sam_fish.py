#!/usr/bin/env python3
"""SAM 3.1 video segmentation of the fish for one frame segment.

Builds a chunk of frames (every --stride-th source frame in [--start, --end)),
prompts SAM 3.1 on one frame (--prompt-frame, source index) with text and/or
positive/negative points, and propagates in both directions from that frame
(temporal propagation, not per-frame prediction).

Writes masks/<stem>__fish/<tag>/obj_<id>/<frame:05d>.png (0/255 at source
resolution) and <tag>/log.json with per-frame mask area + detector prob.

  python uwgrade/sam_fish.py --tag s0 --start 0 --end 60 --stride 2 \
      --prompt-frame 0 --text fish [--pos x,y ...] [--neg x,y ...]
Points are in source pixel coordinates (1080x1920).
"""
import argparse, gc, json, shutil, sys, time
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor

def pts_given(a): return bool(a.pos or a.box)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frames-dir", type=Path, default=REPO / "work/frames")
    ap.add_argument("--stem", default="clip")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--prompt-frame", type=int, required=True)
    ap.add_argument("--text", default=None)
    ap.add_argument("--pos", nargs="*", default=[], help="x,y positive points (source px)")
    ap.add_argument("--neg", nargs="*", default=[], help="x,y negative points (source px)")
    ap.add_argument("--box", default=None, help="x0,y0,x1,y1 full-body box (source px); combined with points "
                    "via SAM's native box-corner point labels (2=top-left, 3=bottom-right)")
    ap.add_argument("--obj-id", type=int, default=1)
    ap.add_argument("--max-objects", type=int, default=4)
    a = ap.parse_args(); a.frames_dir = a.frames_dir.resolve()
    import torch
    idx = list(range(a.start, a.end, a.stride))
    if a.prompt_frame not in idx:
        idx = sorted(set(idx) | {a.prompt_frame})
    out = REPO / "masks" / f"{a.stem}__fish" / a.tag
    if (out / "DONE").exists():
        print("[sam] already done, skipping"); return
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    cache = REPO / ".cache"; cache.mkdir(exist_ok=True)
    cdir = cache / f"sam_chunk_{a.stem}_{a.tag}"
    shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
    for k, i in enumerate(idx):
        (cdir / f"{k:05d}.jpg").symlink_to(a.frames_dir / f"{i:05d}.jpg")
    h, w = cv2.imread(str(a.frames_dir / f"{idx[0]:05d}.jpg")).shape[:2]
    cfg = Masking(max_num_objects=a.max_objects, detector_batch=2)
    t0 = time.time()
    pred, on_gpu = _build_predictor(cfg, REPO, cache)
    print(f"[sam] loaded ({'CUDA' if on_gpu else 'CPU'}) {time.time()-t0:.0f}s; "
          f"{len(idx)} frames {idx[0]}..{idx[-1]} stride {a.stride}", flush=True)
    # Camouflaged fish: the text detector cannot confirm it, so disable the
    # detector-driven hotstart removal / keep-alive expiry and let the tracker
    # (point-prompted memory propagation) carry the object.
    m = pred.model
    for k, v in dict(hotstart_delay=0, hotstart_unmatch_thresh=0, hotstart_dup_thresh=0,
                     max_trk_keep_alive=10**6, init_trk_keep_alive=10**6).items():
        if hasattr(m, k): setattr(m, k, v)
    print("[sam] tracker cfg", {k: getattr(m, k, None) for k in ("hotstart_delay", "max_trk_keep_alive", "init_trk_keep_alive", "min_trk_keep_alive", "suppress_unmatched_only_within_hotstart")}, flush=True)
    sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
    lp = idx.index(a.prompt_frame)
    # SAM 3.1 point/box prompts are "partial propagation": they are merged with an existing full (VG)
    # propagation. So run the full text-prompted pass first (it may find nothing - fine), then refine.
    if pts_given(a):
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": lp, "text": a.text or "fish"})
        n = sum(1 for _ in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                       "propagation_direction": "both", "start_frame_index": lp}))
        print(f"[sam] VG pre-pass over {n} frames {time.time()-t0:.0f}s", flush=True)
    req = {"type": "add_prompt", "session_id": sid, "frame_index": lp}
    pts, lab = [], []
    if a.box:  # box corners first (SAM prompt-encoder convention), then clicks
        x0, y0, x1, y1 = map(float, a.box.split(","))
        pts += [[x0 / w, y0 / h], [x1 / w, y1 / h]]; lab += [2, 3]
    for s, l in [(p, 1) for p in a.pos] + [(p, 0) for p in a.neg]:
        x, y = map(float, s.split(",")); pts.append([x / w, y / h]); lab.append(l)
    if a.text and not pts:
        req["text"] = a.text
        r = pred.handle_request(req)
    elif pts:
        if a.text: req["text"] = a.text
        req.update(points=torch.tensor(pts, dtype=torch.float32),
                   point_labels=torch.tensor(lab, dtype=torch.int32), obj_id=a.obj_id)
        r = pred.handle_request(req)
    else:
        raise SystemExit("need --text or --pos")
    print(f"[sam] prompt on frame {a.prompt_frame} done {time.time()-t0:.0f}s", flush=True)
    log = {}
    for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                            "propagation_direction": "both",
                                            "start_frame_index": lp}):
        fi = idx[int(resp["frame_index"])]
        o = resp["outputs"]
        pr = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
        for oid, m, p in zip(o["out_obj_ids"], o["out_binary_masks"], pr):
            m = np.asarray(m) > 0
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            d = out / f"obj_{int(oid)}"; d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"{fi:05d}.png"), m.astype(np.uint8) * 255)
            ys, xs = np.nonzero(m)
            log.setdefault(str(int(oid)), {})[str(fi)] = {
                "area": int(m.sum()), "prob": None if p is None else float(p),
                "cx": float(xs.mean()) if len(xs) else None, "cy": float(ys.mean()) if len(ys) else None}
        print(f"[sam] frame {fi} objs={list(map(int,o['out_obj_ids']))} {time.time()-t0:.0f}s", flush=True)
        (out / "log.json").write_text(json.dumps(log))
    pred.handle_request({"type": "close_session", "session_id": sid})
    (out / "DONE").write_text("ok")
    print("[sam] done", time.time() - t0, flush=True)

if __name__ == "__main__":
    main()

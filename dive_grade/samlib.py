"""Thin SAM 3.1 (CPU port) helpers shared by the dive pipeline."""
import os, sys, time, gc, shutil
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import numpy as np, cv2, torch
torch.set_num_threads(os.cpu_count())
CACHE = REPO / "work" / "sam_cache"

def load_predictor(detector_batch=2):
    from shades.config import Masking
    from shades.masking import _build_predictor
    cfg = Masking(detector_batch=detector_batch, max_num_objects=8, cpu_threads=os.cpu_count())
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.time()
    pred, on_gpu = _build_predictor(cfg, REPO, CACHE)
    assert not on_gpu
    print(f"[sam] predictor loaded in {time.time()-t:.0f}s (CPU, bf16 autocast)", flush=True)
    return pred

def write_jpegs(frames, d, quality=95):
    """frames: iterable of uint8 BGR images -> d/00000.jpg ..."""
    d = Path(d)
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(d / f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return len(list(d.glob("*.jpg")))

def run_session(pred, frames_dir, prompts, direction="both", start_frame=None):
    """prompts: list of dicts passed to add_prompt (frame_index, text|points|boxes, obj_id...).
    Returns {frame_idx: {obj_id: (mask_bool HxW, prob)}}"""
    sid = pred.handle_request({"type": "start_session", "resource_path": str(frames_dir)})["session_id"]
    for p in prompts:
        pred.handle_request({"type": "add_prompt", "session_id": sid, **p})
    out = {}
    req = {"type": "propagate_in_video", "session_id": sid, "propagation_direction": direction}
    if start_frame is not None: req["start_frame_index"] = start_frame
    for resp in pred.handle_stream_request(req):
        fi = int(resp["frame_index"]); o = resp["outputs"]
        probs = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
        out[fi] = {int(i): (np.asarray(m) > 0, None if p is None else float(p))
                   for i, m, p in zip(o["out_obj_ids"], o["out_binary_masks"], probs)}
    pred.handle_request({"type": "close_session", "session_id": sid})
    gc.collect()
    return out

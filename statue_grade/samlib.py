"""Thin wrapper: SAM 3.1 multiplex video predictor on CPU, via the repo's own CPU port
(shades/sam31_cpu.py builds a patched COPY of the sam3 package; the upstream clone is untouched)."""
import sys, time, inspect, json
from pathlib import Path
REPO = Path("/home/user/base_app")
sys.path.insert(0, str(REPO))
W = Path("/tmp/claude-0/s/596377166730/scratchpad/work")

def build_predictor(max_objects=16, detector_batch=1, threads=4):
    import torch
    torch.set_num_threads(threads)
    from shades.sam31_cpu import import_sam3
    mb = import_sam3(REPO / "sam3", W / ".cache")
    import sam3
    pred = mb.build_sam3_multiplex_video_predictor(
        checkpoint_path=str(REPO / "checkpoints/sam3.1/sam3.1_multiplex.pt"),
        bpe_path=str(Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz"),
        use_fa3=False, use_rope_real=False, async_loading_frames=False,
        max_num_objects=max_objects)
    pred.model.batched_grounding_batch_size = detector_batch
    orig = pred.model.init_state
    acc = set(inspect.signature(orig).parameters)
    pred.model.init_state = lambda **kw: orig(**{k: v for k, v in kw.items() if k in acc})
    return pred

def start(pred, folder):
    return pred.handle_request({"type": "start_session", "resource_path": str(folder)})["session_id"]

def propagate(pred, sid, **kw):
    out = {}
    for r in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, **kw}):
        out[int(r["frame_index"])] = r["outputs"]
    return out

# ---------------------------------------------------------------- shared helpers (tracking)
import numpy as np, cv2, torch
def relax_gates(pred):
    """Tracker-only use (user-prompted objects): the detector-confirmation gates are meant for
    text-detected objects and hide user-prompted ones on this out-of-distribution scene."""
    m = pred.model
    m.score_threshold_detection = 0.05; m.new_det_thresh = 0.05
    m.masklet_confirmation_enable = False; m.hotstart_delay = 0

def clean_mask(m, min_area=150):
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area: keep[lab == i] = 1
    # fill holes
    ff = keep.copy(); h, w = ff.shape; fm = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, fm, (0, 0), 1) if ff[0, 0] == 0 else None
    holes = (ff == 0)
    return (keep.astype(bool) | holes) if ff[0, 0] == 1 else keep.astype(bool)

def seed_frame(pred, sid, fidx, prompts, w, h, mask_seeds=None, only=None):
    """Add every statue as its own object (point prompts, positives + negatives; rel. coords).
    mask_seeds: {obj_id: bool mask at (h,w)} seeded through the API's add_mask request."""
    out = None
    for o, p in prompts.items():
        o = int(o)
        if only is not None and o not in only: continue
        if mask_seeds and o in mask_seeds:
            out = pred.handle_request({"type": "add_mask", "session_id": sid, "frame_index": fidx,
                                       "obj_id": o, "mask": torch.from_numpy(mask_seeds[o].astype(np.bool_))})
            continue
        pts = torch.tensor([[x / 1232.0, y / 1078.0] for x, y in p["pos"] + p["neg"]], dtype=torch.float32)
        lab = torch.tensor([1] * len(p["pos"]) + [0] * len(p["neg"]), dtype=torch.int32)
        out = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": fidx,
                                   "points": pts, "point_labels": lab, "obj_id": o})
    return out

def enable_tracker_only(pred):
    """Point-prompted objects have no cached detector (VG) output, so the upstream partial-propagation path drops the
    tracker's own masks (_build_sam2_output returns {} for uncached frames). Accept the tracker masks directly.
    Monkeypatch in our own process only; the sam3 package files are not modified."""
    cls = type(pred.model); orig = cls._build_sam2_output
    def patched(self, inference_state, frame_idx, refined_obj_id_to_mask=None):
        if frame_idx not in inference_state["cached_frame_outputs"]:
            return dict(refined_obj_id_to_mask) if refined_obj_id_to_mask else {}
        return orig(self, inference_state, frame_idx, refined_obj_id_to_mask)
    cls._build_sam2_output = patched

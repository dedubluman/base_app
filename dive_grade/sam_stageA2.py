"""Stage A (retry): text-only 'person' over every 3rd source frame; + low-threshold column experiments."""
import sys, json, shutil; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"; O = W / "maskA"; O.mkdir(exist_ok=True)
idx = list(range(0, 115, 3)); d = W / "sam_tmp_A"
pred = load_predictor()
t = time.time()
out = run_session(pred, d, [{"frame_index": 0, "text": "person"}], direction="forward")
rows = []
for k, i in enumerate(idx):
    dd = out.get(k, {})
    for f in O.glob(f"diver_*_{i:04d}.npy"): f.unlink()
    for oid, (m, p) in dd.items(): np.save(O / f"diver_{oid}_{i:04d}.npy", np.packbits(m))
    rows.append({"src_idx": i, "objs": {int(o): (int(m.sum()), None if p is None else round(p, 2)) for o, (m, p) in dd.items()}})
json.dump(rows, open(O / "stageA_meta.json", "w"))
print(f"[A2] person: {len(out)} frames in {time.time()-t:.0f}s; frames with diver: {sum(1 for r in rows if r['objs'])}/{len(rows)}", flush=True)
print("[A2] areas:", [list(r['objs'].values())[0][0] if r['objs'] else 0 for r in rows], flush=True)
# ---- column experiments with lowered detection thresholds
for a in ("score_threshold_detection", "new_det_thresh"):
    print("[A2] model.", a, "=", getattr(pred.model, a, None), flush=True); setattr(pred.model, a, 0.15)
m0 = np.unpackbits(np.load(W / "maskA/col_7_0000.npy"))[:882*1008].reshape(882, 1008).astype(bool)
ys, xs = np.nonzero(m0); box = [[xs.min()/1008, ys.min()/882, (xs.max()+1-xs.min())/1008, (ys.max()+1-ys.min())/882]]
def enhance(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB); l = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(l, [2, 70]); l = np.clip((l - lo) / (hi - lo + 1e-6), 0, 1) * 255
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6)).apply(l.astype(np.uint8))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
raw = [cv2.imread(str(d / f"{k:05d}.jpg")) for k in range(12)]
write_jpegs([enhance(f) for f in raw], W / "sam_tmp_E")
tests = [("raw text+box thr.15", W / "sam_tmp_B", [{"frame_index": 0, "text": "stone column", "bounding_boxes": torch.tensor(box), "bounding_box_labels": torch.tensor([1])}]),
         ("enh text 'stone column' thr.15", W / "sam_tmp_E", [{"frame_index": 0, "text": "stone column"}]),
         ("enh text+box thr.15", W / "sam_tmp_E", [{"frame_index": 0, "text": "stone column", "bounding_boxes": torch.tensor(box), "bounding_box_labels": torch.tensor([1])}])]
for name, dd_, pr in tests:
    t = time.time()
    try:
        o = run_session(pred, dd_, pr, direction="forward")
        print(f"[A2] {name}:", {k: [(oo, int(mm.sum())) for oo, (mm, p) in v.items()] for k, v in o.items()}, f"{time.time()-t:.0f}s", flush=True)
    except Exception as e: print(f"[A2] {name}: FAILED {type(e).__name__} {str(e)[:150]}", flush=True)
print("[A2] done", flush=True)

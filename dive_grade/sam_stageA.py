"""Stage A: coarse SAM 3.1 pass on every 3rd SOURCE frame (diver path / flex detection / column position)."""
import sys; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"; O = W / "maskA"; O.mkdir(exist_ok=True)
STEP = 3; idx = list(range(0, 115, STEP))
fr = []
for i in idx:
    im = cv2.imread(str(W / f"frames_src/{i+1:04d}.png"), cv2.IMREAD_UNCHANGED)
    im = cv2.resize((im / 257.).astype(np.float32), (1008, 882), interpolation=cv2.INTER_AREA)
    fr.append(np.clip(im, 0, 255).astype(np.uint8))
write_jpegs(fr, W / "sam_tmp_A"); del fr
pred = load_predictor()
pos = [(0.647, 0.579), (0.625, 0.660), (0.594, 0.743)]; neg = [(0.19, 0.21), (0.84, 0.25), (0.34, 0.54)]
prompts = [{"frame_index": 0, "text": "person"},
           {"frame_index": 0, "points": torch.tensor([list(p) for p in pos + neg], dtype=torch.float32),
            "point_labels": torch.tensor([1] * len(pos) + [0] * len(neg), dtype=torch.int32), "obj_id": 7}]
t = time.time()
out = run_session(pred, W / "sam_tmp_A", prompts, direction="forward")
print(f"[A] {len(out)} frames in {time.time()-t:.0f}s", flush=True)
rows = []
for k, i in enumerate(idx):
    d = out.get(k, {})
    for oid, (m, p) in d.items():
        np.save(O / f"{'col' if oid == 7 else 'diver'}_{oid}_{i:04d}.npy", np.packbits(m))
    rows.append({"src_idx": i, "objs": {int(o): (int(m.sum()), None if p is None else round(p, 2)) for o, (m, p) in d.items()}})
json.dump(rows, open(O / "stageA_meta.json", "w")) if (json := __import__("json")) else None
for r in rows[::4]: print(r, flush=True)
print("[A] done", flush=True)

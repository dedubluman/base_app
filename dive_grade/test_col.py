import sys; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"
m = np.unpackbits(np.load(W / "maskA/col_7_0000.npy"))[:882*1008].reshape(882, 1008).astype(bool)
ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min()/1008, (xs.max()+1)/1008, ys.min()/882, (ys.max()+1)/882
box = [[x0, y0, x1 - x0, y1 - y0]]; print("column box xywh", [round(v, 3) for v in box[0]], flush=True)
d = W / "sam_tmp_A"; n = len(list(d.glob("*.jpg"))); sub = W / "sam_tmp_B"
import shutil
if sub.exists(): shutil.rmtree(sub)
sub.mkdir()
for i in range(10): (sub / f"{i:05d}.jpg").symlink_to(d / f"{i:05d}.jpg")      # first 10 sampled frames
pred = load_predictor()
tests = {"text+box": [{"frame_index": 0, "text": "stone column", "bounding_boxes": torch.tensor(box), "bounding_box_labels": torch.tensor([1])}],
         "box only": [{"frame_index": 0, "bounding_boxes": torch.tensor(box), "bounding_box_labels": torch.tensor([1])}],
         "text 'pillar'": [{"frame_index": 0, "text": "pillar"}]}
for name, pr in tests.items():
    t = time.time()
    try:
        out = run_session(pred, sub, pr, direction="forward")
        print(f"[tc] {name}: ", {k: {o: (int(mm.sum()), None if p is None else round(p, 2)) for o, (mm, p) in v.items()} for k, v in out.items()}, f"{time.time()-t:.0f}s", flush=True)
    except Exception as e:
        print(f"[tc] {name}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)

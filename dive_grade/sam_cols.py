"""Point-prompted SAM 3.1 masks for the standing column (+ any ruins) on the 4 stills."""
import sys; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"; O = W / "ref_masks"
# positive clicks (px in the 1060x928 frame) on the standing column; negative clicks on open water
P = {"1": {"pos": [(768, 728), (745, 790), (715, 850)], "neg": [(500, 250), (300, 500), (900, 300), (650, 600)]},
     "2": {"pos": [(672, 618), (652, 680), (622, 750)], "neg": [(300, 300), (850, 300), (400, 650), (800, 550)]}}
pred = load_predictor()
for name in ["ref1", "src1", "ref2", "src2"]:
    im = cv2.imread(str(O / f"{name}__img.png")); h, w = im.shape[:2]
    p = P[name[-1]]
    pts = [(x / 1060 * w, y / 928 * h) for x, y in p["pos"] + p["neg"]]
    lab = [1] * len(p["pos"]) + [0] * len(p["neg"])
    d = W / "sam_tmp_ref"; write_jpegs([im, im], d)
    prompts = [{"frame_index": 0, "text": "person"}, {"frame_index": 0, "points": torch.tensor([[x / w, y / h] for x, y in pts], dtype=torch.float32),
                "point_labels": torch.tensor(lab, dtype=torch.int32), "obj_id": 7}]
    t = time.time()
    out = run_session(pred, d, prompts, direction="forward")
    res = out.get(0, {})
    for oid, (m, pr) in res.items():
        cv2.imwrite(str(O / f"{name}__colpt__{oid}.png"), m.astype(np.uint8) * 255)
    print(f"[cols] {name}: {[(k, int(m.sum())) for k,(m,q) in res.items()]} {time.time()-t:.0f}s", flush=True)
print("[cols] done", flush=True)

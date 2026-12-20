"""SAM 3.1 masks for the 2 reference stills + their paired ungraded source stills (single-frame sessions)."""
import sys; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
U = "/root/.claude/uploads/bfd5076b-58b5-5313-a89b-701c9d80ff25/"
W = REPO / "work"; O = W / "ref_masks"; O.mkdir(exist_ok=True)
imgs = {"ref1": U + "e123fbb0-image.jpg", "ref2": U + "e9b1f6eb-image.jpg",
        "src1": U + "0cd56e43-image.jpg", "src2": U + "b41f7aea-image.jpg"}
prompts = ["person", "stone column", "ancient ruins", "rock"]
pred = load_predictor()
for name, p in imgs.items():
    im = cv2.imread(p)
    if im.shape[1] > 1100: im = cv2.resize(im, (1060, 928), interpolation=cv2.INTER_AREA)   # SAM works at 1008 anyway
    d = W / "sam_tmp_ref"; write_jpegs([im, im], d)
    for text in prompts:
        t = time.time()
        out = run_session(pred, d, [{"frame_index": 0, "text": text}], direction="forward")
        res = out.get(0, {})
        for oid, (m, pr) in res.items():
            cv2.imwrite(str(O / f"{name}__{text.replace(' ','_')}__{oid}.png"), m.astype(np.uint8) * 255)
        print(f"[refs] {name} '{text}': {[(k, int(m.sum()), None if q is None else round(q,2)) for k,(m,q) in res.items()]} {time.time()-t:.0f}s", flush=True)
    cv2.imwrite(str(O / f"{name}__img.png"), im)
print("[refs] done", flush=True)

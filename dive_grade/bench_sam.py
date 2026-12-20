import sys; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
import psutil
W = REPO / "work"
idx = list(range(40, 64))
fr = []
for i in idx:
    im = cv2.imread(str(W / f"frames_src/{i+1:04d}.png"), cv2.IMREAD_UNCHANGED)
    im = cv2.resize((im / 257.).astype(np.float32), (1008, 882), interpolation=cv2.INTER_AREA)
    fr.append(np.clip(im, 0, 255).astype(np.uint8))
n = write_jpegs(fr, W / "bench_frames"); print("jpegs", n, flush=True)
pred = load_predictor()
for text in ["person", "stone column"]:
    t = time.time()
    out = run_session(pred, W / "bench_frames", [{"frame_index": 0, "text": text}], direction="forward")
    dt = time.time() - t
    print(f"[bench] '{text}': {len(out)} frames in {dt:.1f}s = {dt/max(1,len(out)):.2f}s/frame; rss {psutil.Process().memory_info().rss/2**30:.1f}GB", flush=True)
    for fi in [0, 12, 23]:
        d = out.get(fi, {})
        print("  frame", fi, {k: (int(m.sum()), None if p is None else round(p, 2)) for k, (m, p) in d.items()}, flush=True)
    np.savez_compressed(W / f"bench_{text.replace(' ','_')}.npz", **{f"{fi}_{k}": m for fi, d in out.items() for k, (m, p) in d.items() if fi in (0, 12, 23)})

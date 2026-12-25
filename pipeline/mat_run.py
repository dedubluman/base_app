"""Run MatAnyone 2 (CPU, fp32) over the diver-tracking crop video from a seed frame.
  forward : seed .. end            backward : seed .. start (clip reversed, seed first)
Alpha (1024x1024, uint8) per frame -> work/mat/a1024/NNNNN.png.   The seed mask is mapped into the seed frame's crop.
    python -m pipeline.mat_run --seed-frame 93 --direction fwd --end 135
"""
import argparse, json, time
import numpy as np, cv2
from .common import *

MAT = WORK / "mat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-frame", type=int, required=True)
    ap.add_argument("--seed-mask", default=None, help="full-frame 0/255 png (default work/mat/seed_<frame>.png)")
    ap.add_argument("--direction", choices=["fwd", "bwd"], required=True)
    ap.add_argument("--end", type=int, default=None, help="last frame (fwd) / first frame (bwd) to process")
    ap.add_argument("--out", default="a1024")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--erode", type=int, default=0)
    ap.add_argument("--dilate", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-size", type=int, default=-1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from . import matany
    crops = json.loads((MAT / "crops.json").read_text())
    f0 = a.seed_frame
    x0, y0, s = crops[str(f0)]
    full = cv2.imread(a.seed_mask or str(MAT / f"seed_{f0}.png"), cv2.IMREAD_GRAYSCALE)
    seed = cv2.resize(full[y0:y0 + s, x0:x0 + s], (1024, 1024), interpolation=cv2.INTER_AREA)
    seed = ((seed > 127) * 255).astype(np.uint8)
    if a.direction == "fwd":
        order = list(range(f0, (a.end if a.end is not None else N_FRAMES - 1) + 1))
    else:
        order = list(range(f0, (a.end if a.end is not None else 0) - 1, -1))
    out = MAT / a.out; out.mkdir(parents=True, exist_ok=True)
    print(f"[mat] {a.direction} frames {order[0]}..{order[-1]} ({len(order)}), seed area {(seed>0).mean()*100:.1f}%", flush=True)
    core = matany.load(a.max_size)
    t0 = time.time()

    def frames():
        for i in order:
            yield cv2.imread(str(WORK / "mat_in" / f"{i:05d}.png"))[:, :, ::-1]

    def on_frame(k, alpha):
        i = order[k]
        cv2.imwrite(str(out / f"{i:05d}.png" if a.direction == "fwd" or i != f0 else out / f"{i:05d}_bwd.png"), alpha)
        print(f"[mat] f{i} done k={k} mean alpha {alpha.mean()/255:.3f}  {time.time()-t0:.0f}s", flush=True)

    matany.run(core, frames(), seed, n_warmup=a.warmup, r_erode=a.erode, r_dilate=a.dilate, on_frame=on_frame)
    print(f"[mat] finished {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

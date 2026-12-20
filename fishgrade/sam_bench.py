"""Benchmark SAM 3.1 CPU: speed + fp32 vs bf16 mask agreement on a short window."""
import argparse, time, shutil, sys
from pathlib import Path
import numpy as np
from fishgrade.common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--precision", default="fp32")
ap.add_argument("--start", type=int, default=60)
ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()

from fishgrade import sam_cpu
import resource
t0 = time.time()
pred = sam_cpu.build_predictor(a.precision)
print(f"[{a.precision}] model load {time.time()-t0:.0f}s", flush=True)
cdir = SAM_DIR / f"bench_{a.precision}"
shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
for k in range(a.n):
    (cdir / f"{k:05d}.jpg").symlink_to(SAM_DIR / "frames" / f"{a.start + k:05d}.jpg")
t0 = time.time()
sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
print(f"start_session {time.time()-t0:.1f}s", flush=True)
t0 = time.time()
r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": "fish"})
o = r["outputs"]
print(f"add_prompt {time.time()-t0:.1f}s ids={o['out_obj_ids']} probs={o.get('out_probs')}", flush=True)
res = {}
t0 = time.time()
for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "forward"}):
    o = resp["outputs"]
    fi = int(resp["frame_index"])
    res[fi] = (np.asarray(o["out_obj_ids"]), np.asarray(o["out_binary_masks"]), np.asarray(o.get("out_probs", [])))
    print(f"  frame {fi} t={time.time()-t0:.1f}s ids={res[fi][0].tolist()} area={[int(m.sum()) for m in res[fi][1]]} p={np.round(res[fi][2],3).tolist()}", flush=True)
print(f"propagate total {time.time()-t0:.1f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True)
np.savez_compressed(SAM_DIR / f"bench_{a.precision}.npz", **{f"m{k}": v[1] for k, v in res.items()}, **{f"i{k}": v[0] for k, v in res.items()})

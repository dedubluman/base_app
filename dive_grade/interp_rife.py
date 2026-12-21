"""RIFE v4.26 (Practical-RIFE family) on CPU: arbitrary-timestep interpolation along the speed-ramp timeline.
usage: interp_rife.py qa     -> triple test (k-1,k+1 -> k) on real frames, per-interval error table
       interp_rife.py run    -> frames_I/{j:04d}.png for the whole 30 fps timeline"""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/work/rife_pkg")
import numpy as np, cv2, torch
import torch.nn.functional as F
torch.set_num_threads(os.cpu_count()); torch.set_grad_enabled(False)
from IFNet_HDv3 import IFNet
from pathlib import Path
W = Path("/home/user/base_app/work"); N = 115
net = IFNet(); sd = torch.load(W / "rife_pkg/flownet.pkl", map_location="cpu")
sd = {k.replace("module.", ""): v for k, v in sd.items()}; print("[rife] load:", net.load_state_dict(sd, strict=False)); net.eval()
SRC = os.environ.get("RIFE_SRC", "frames_D"); DST = os.environ.get("RIFE_DST", "frames_I"); META = os.environ.get("RIFE_META", "interp_meta.json")
def load(t, src=None):
    src = src or SRC
    return torch.from_numpy(cv2.imread(str(W / f"{src}/{t:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32).copy() / 65535.).permute(2, 0, 1)[None]
def interp(a, b, t, scale=1.0):
    h, w = a.shape[2:]; tmp = max(128, int(128 / scale)); ph, pw = ((h - 1) // tmp + 1) * tmp, ((w - 1) // tmp + 1) * tmp
    pad = (0, pw - w, 0, ph - h)
    x = torch.cat((F.pad(a, pad, mode="replicate"), F.pad(b, pad, mode="replicate")), 1)
    flow, mask, merged = net(x, float(t), [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale])
    return merged[4][:, :, :h, :w].clamp(0, 1), flow[-1][:, :, :h, :w]
def save(x, path): cv2.imwrite(str(path), np.clip(x[0].permute(1, 2, 0).numpy()[..., ::-1] * 65535 + .5, 0, 65535).astype(np.uint16))

def qa():
    P = json.load(open(W / "plan.json")); bb = np.array(P["bbox"]); cx, cy = P["centre"]; S = 1080 / 1350
    rows = []; t0 = time.time()
    for k in range(1, N - 1, 2):
        a, b, g = load(k - 1), load(k + 1), load(k)
        p, fl = interp(a, b, 0.5)
        # diver bbox in W coords
        x0, y0, x1, y1 = [(bb[k, 0] - cx[k]) * S + 540, (bb[k, 1] - cy[k]) * S + 960, (bb[k, 2] - cx[k]) * S + 540, (bb[k, 3] - cy[k]) * S + 960]
        x0, y0, x1, y1 = [int(v) for v in (max(0, x0 - 30), max(0, y0 - 30), min(1080, x1 + 30), min(1920, y1 + 30))]
        e = (p - g).abs().mean(1)[0].numpy()
        mot = float(torch.hypot(fl[0, 0], fl[0, 1])[y0:y1, x0:x1].max())
        rows.append([k, float(e.mean()) * 255, float(e[y0:y1, x0:x1].mean()) * 255, float(np.percentile(e[y0:y1, x0:x1], 99)) * 255, mot])
        if k % 20 == 1 or k == 3: print(f"[rife-qa] k={k} {time.time()-t0:.0f}s err_all {rows[-1][1]:.2f} err_diver {rows[-1][2]:.2f} p99 {rows[-1][3]:.1f} maxflow {mot:.1f}", flush=True)
    rows = np.array(rows); np.save(W / "rife_qa.npy", rows)
    print("[rife-qa] diver-box MAE (8-bit levels): median %.2f p90 %.2f max %.2f ; whole-frame median %.2f ; max flow px median %.1f max %.1f" % (np.median(rows[:, 2]), np.percentile(rows[:, 2], 90), rows[:, 2].max(), np.median(rows[:, 1]), np.median(rows[:, 4]), rows[:, 4].max()))

# RIFE v4.26's timestep is not linear: the output snaps to img0 for tau<=0.13 and to img1 for tau>=0.85 (measured on 22+8 pairs: appearance progress
# p = MAD(S,A)/(MAD(S,A)+MAD(S,B)), std over pairs <= 0.02).  Left uncorrected, every 5th output frame of a 0.4x slow-motion segment is a duplicate
# (periodic dip).  tau_of(t) inverts the measured curve so that the output progress is linear in t.
TAU_PTS = [0.12, 0.13, 0.14, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.82, 0.84, 0.85, 0.86, 0.88]
P_PTS   = [0.00, 0.01, 0.05, 0.10, 0.15, 0.19, 0.25, 0.29, 0.34, 0.41, 0.50, 0.58, 0.65, 0.70, 0.76, 0.81, 0.87, 0.89, 0.92, 0.98, 0.99, 1.00]
def tau_of(t): return float(np.interp(t, P_PTS, TAU_PTS))
def run():
    P = json.load(open(W / "plan.json")); fj = np.array(P["fj"]); (W / DST).mkdir(exist_ok=True); meta = []
    cache = {}; t0 = time.time()
    for j, f in enumerate(fj):
        i0 = int(np.floor(f + 1e-6)); fr = f - i0
        if i0 >= N - 1: i0, fr = N - 2, 1.0                                    # last frame: end of the last pair
        if i0 not in cache or (i0 + 1) not in cache: cache = {i0: cache[i0] if i0 in cache else load(i0), i0 + 1: load(i0 + 1)}
        x, _ = interp(cache[i0], cache[i0 + 1], tau_of(fr))                    # EVERY output frame (also the ones on a source frame) is synthesised the same way
        meta.append([j, i0, i0 + 1, float(fr), bool(fr < 1e-6)])
        save(x, W / f"{DST}/{j:04d}.png")
        if j % 20 == 0: print(f"[rife] {j}/{len(fj)} {time.time()-t0:.0f}s", flush=True)
    json.dump(meta, open(W / META, "w")); print("[rife] done", len(fj), "frames, all synthesised with the corrected timestep", flush=True)
if __name__ == "__main__": {"qa": qa, "run": run}[sys.argv[1]]()

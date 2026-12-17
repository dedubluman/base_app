"""Per frame: ROI grade (full-res) -> single-resample virtual-camera crop (1080x1920) -> output-space vignette -> 16-bit PNG."""
import sys, json, time, pickle, argparse
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
from pipeline.common import *
from pipeline import grade as GR, camera as CM, params as PR

ap = argparse.ArgumentParser(); ap.add_argument("--frames", default=None); ap.add_argument("--out", default="crops16"); a = ap.parse_args()
P = PR.load_params(); DZ_ = PR.Dehaze(); DBAR = PR.dbar_all()
cam = json.loads((WORK / "camera.json").read_text())
out_dir = WORK / a.out; out_dir.mkdir(exist_ok=True)
frames = [int(x) for x in a.frames.split(",")] if a.frames else range(N_FRAMES)
PAD = 160
t0 = time.time()
for i in frames:
    M = np.array(cam["M"][i])
    corners = np.array([[0, 0, 1], [CM.OUT_W, 0, 1], [0, CM.OUT_H, 1], [CM.OUT_W, CM.OUT_H, 1]]) @ M.T
    x0 = int(max(np.floor(corners[:, 0].min()) - PAD, 0)); y0 = int(max(np.floor(corners[:, 1].min()) - PAD, 0))
    x1 = int(min(np.ceil(corners[:, 0].max()) + PAD, FULL_W)); y1 = int(min(np.ceil(corners[:, 1].max()) + PAD, FULL_H))
    rgb = load16(DEN16 / f"{i:04d}.png")[y0:y1, x0:x1]
    A, D = DZ_.get(i)
    ad = PR.diver_alpha_full(i)[y0:y1, x0:x1]
    g = GR.grade(rgb, A, D, P, ad, roi=(x0, y0, x1, y1), full_hw=(FULL_H, FULL_W), dbar=float(DBAR[i]), far=PR.far_args(i))
    M2 = M.copy(); M2[0, 2] -= x0; M2[1, 2] -= y0
    crop = CM.render_crop(g, M2)                      # the ONE resample
    crop = GR.apply_vignette(crop, P["V"])            # vignette re-applied in output-frame coordinates
    save16(out_dir / f"{i:04d}.png", crop)
    if i % 10 == 0:
        print(i, f"{time.time()-t0:.0f}s", flush=True)

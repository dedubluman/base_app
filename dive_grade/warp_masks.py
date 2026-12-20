"""After the frames were re-synthesised (corrected RIFE timesteps) the diver sits at slightly different sub-frame positions.
   Warp the SAM raw masks (person track + fin concept) from the old frame to the new frame with dense flow (new -> old),
   then mask_refine.refine() snaps the edges to the new frame with the guided filter.   -> work/maskW_raw/{j:04d}.png"""
import sys, json, os; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
cv2.setNumThreads(os.cpu_count())
W = Path("/home/user/base_app/work"); O = W / "maskW_raw"; O.mkdir(exist_ok=True)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def g8(p):
    x = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.; y = x[..., 1] * .6 + x[..., 0] * .1 + x[..., 2] * .3   # BGR order: G, B, R
    lo, hi = np.percentile(y, [1, 99.5]); return (np.clip((y - lo) / max(hi - lo, 1e-4), 0, 1) * 255).astype(np.uint8), y
gx, gy = np.meshgrid(np.arange(1080, dtype=np.float32), np.arange(1920, dtype=np.float32))
def contour_grad(y, m):
    c = (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) - cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8))) > 0
    g = np.hypot(*np.gradient(cv2.GaussianBlur(y, (0, 0), 1.0))); return float(g[c].mean() * 255)
rows = []
for j in range(400):
    f = W / f"maskC_raw/{j:04d}.png"; ff = W / f"maskF/{j:04d}.png"
    M = cv2.imread(str(f), 0) > 127
    if ff.exists(): M |= cv2.imread(str(ff), 0) > 127
    gn, yn = g8(W / f"frames_I/{j:04d}.png"); go, yo = g8(W / f"frames_I_old/{j:04d}.png")
    fl = dis.calc(gn, go, None)                                                   # new -> old
    ys, xs = np.nonzero(M); x0, x1, y0, y1 = max(xs.min() - 80, 0), min(xs.max() + 80, 1080), max(ys.min() - 80, 0), min(ys.max() + 80, 1920)
    keep = np.zeros(M.shape, np.float32); keep[y0:y1, x0:x1] = 1; keep = cv2.GaussianBlur(keep, (0, 0), 15); fl = fl * keep[..., None]      # flow only around the diver
    Mw = cv2.remap(M.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.5
    cv2.imwrite(str(O / f"{j:04d}.png"), Mw.astype(np.uint8) * 255)
    rows.append((contour_grad(yn, M), contour_grad(yn, Mw), float(np.hypot(fl[..., 0], fl[..., 1])[M].mean())))
    if j % 50 == 0: print("[wm]", j, flush=True)
r = np.array(rows); print(f"[wm] mean edge gradient on the NEW frames at the mask contour: old mask {r[:,0].mean():.2f}  warped mask {r[:,1].mean():.2f} (8-bit levels/px); mean shift applied inside the diver {r[:,2].mean():.2f} px (max {r[:,2].max():.1f})")

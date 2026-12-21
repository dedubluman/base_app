"""Pass 4 / step 2 - crop the RESTORED source windows with exactly the pass-3 geometry.
plan_path.warp():  M = [[S,0,OW/2-S*cx],[0,S,OH/2-S*cy]] on the full source frame (S = 1.0 -> a pure fractional translation, Lanczos4, replicate border).
Here the source is a window with origin (x0,y0) (multiple of 16), so the same translation is  M = [[1,0,x0+OW/2-cx],[0,1,y0+OH/2-cy]]  -> identical resampling.
usage: warp_restored.py [check]   -> work/frames_W2/{t:04d}.png (16-bit RGB-ordered like frames_W);  'check' compares the geometry with the old frames_W (flow)"""
import sys, json
import numpy as np, cv2
from pathlib import Path
W = Path("/home/user/base_app/work"); N = 115; OW, OH = 1080, 1920


def warp(ts=range(N)):
    P = json.load(open(W / "plan.json")); cx, cy = P["centre"]; assert P["CW"] == OW and P["CH"] == OH     # S == 1: no scaling anywhere
    meta = json.load(open(W / "frames_R/meta.json")); (W / "frames_W2").mkdir(exist_ok=True)
    for t in ts:
        x0, y0, x1, y1 = meta[str(t)]
        im = cv2.imread(str(W / f"frames_R/{t+1:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
        M = np.array([[1, 0, x0 + OW / 2 - cx[t]], [0, 1, y0 + OH / 2 - cy[t]]], np.float32)
        out = cv2.warpAffine(im, M, (OW, OH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(W / f"frames_W2/{t:04d}.png"), np.clip(out * 65535 + .5, 0, 65535).astype(np.uint16))
    print("[warp2] wrote", len(list(ts)), "frames", flush=True)


def check(ts=(0, 30, 60, 90, 114)):
    """geometry check: dense DIS flow old frames_W -> frames_W2 on luma; median / p99 displacement (px) over the frame (should be ~0)"""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); res = []
    for t in ts:
        a = cv2.imread(str(W / f"frames_W/{t:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
        b = cv2.imread(str(W / f"frames_W2/{t:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
        ga = np.clip(a.mean(2) * 255 * 2, 0, 255).astype(np.uint8); gb = np.clip(b.mean(2) * 255 * 2, 0, 255).astype(np.uint8)
        fl = dis.calc(ga, gb, None); mag = np.hypot(fl[..., 0], fl[..., 1])
        # global translation (median flow) and residual
        mx, my = np.median(fl[..., 0]), np.median(fl[..., 1])
        res.append((t, float(mx), float(my), float(np.median(mag)), float(np.percentile(mag, 99))))
        print(f"[warp2-check] t={t:3d} median flow ({mx:+.3f},{my:+.3f}) px  |flow| median {res[-1][3]:.3f} p99 {res[-1][4]:.3f}", flush=True)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check": check()
    else: warp()

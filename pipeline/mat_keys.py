"""Keyframe re-seeding for the far, hazy segment (f0..f36): SAM 3.1 crop seeds (mat_seed --out judge_<k>) every 4-6 frames,
MatAnyone 2 run forward from keyframe a to b and backward from b to a, blended by distance in crop space
(1024x1024 alpha) -> work/mat/a1024_keys/NNNNN.png.   python -m pipeline.mat_keys --run   |   --blend"""
import argparse, subprocess, sys
import numpy as np, cv2
from .common import *

MAT = WORK / "mat"
KEYS = [0, 4, 8, 12, 16, 20, 24, 30, 36]


def run():
    for a, b in zip(KEYS[:-1], KEYS[1:]):
        for f, d, end in ((a, "fwd", b), (b, "bwd", a)):
            out = f"keys/{a}_{b}_{d}"
            if (MAT / out / f"{(b if d == 'fwd' else a):05d}.png").exists():
                continue
            cmd = [sys.executable, "-m", "pipeline.mat_run", "--seed-frame", str(f), "--seed-mask", str(MAT / f"judge_{f}.png"),
                   "--direction", d, "--end", str(end), "--out", out]
            print(" ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def rd(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)


def blend():
    out = MAT / "a1024_keys"; out.mkdir(exist_ok=True)
    for a, b in zip(KEYS[:-1], KEYS[1:]):
        for f in range(a, b + 1):
            fa = MAT / f"keys/{a}_{b}_fwd" / f"{f:05d}.png"
            fb = MAT / f"keys/{a}_{b}_bwd" / (f"{f:05d}_bwd.png" if f == b else f"{f:05d}.png")
            if f == a:
                al = rd(fa)
            elif f == b:
                al = rd(fb)
            else:
                w = (f - a) / (b - a)
                al = (1 - w) * rd(fa) + w * rd(fb)
            if f == b and b != KEYS[-1]:
                continue  # frame b is written by the next segment as its keyframe a
            cv2.imwrite(str(out / f"{f:05d}.png"), np.clip(al + 0.5, 0, 255).astype(np.uint8))
    print("[keys] blended", len(list(out.glob("*.png"))), "frames")


def splice(w0=32, w1=37):
    """f<=w0: keyframe chain; w0<f<w1: linear crossfade into the first pass (a1024); f>=w1: first pass untouched."""
    out = MAT / "a1024_final"; out.mkdir(exist_ok=True)
    for f in range(0, w1):
        k = rd(MAT / "a1024_keys" / f"{f:05d}.png")
        if f > w0:
            w = (f - w0) / (w1 - w0)
            k = (1 - w) * k + w * rd(MAT / "a1024" / f"{f:05d}.png")
        cv2.imwrite(str(out / f"{f:05d}.png"), np.clip(k + 0.5, 0, 255).astype(np.uint8))
    print("[keys] spliced 0 ..", w1 - 1)


def cap(r=16, tau=0.3, feather=4.0):
    """Bound the matte by the SAM keyframe silhouettes. Between keyframes a<b the cap is the thresholded (tau)
    linear interpolation of the two silhouettes (pixels fade in / out gradually, so the cap evolves smoothly), dilated by
    r px (diver-motion allowance) and feathered. Removes matte leaking into concavities (rock/water between arm and
    torso) that SAM's native-resolution crop excludes.  alpha <- min(alpha, cap)."""
    J = {k: (cv2.imread(str(MAT / f"judge_{k}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32) for k in KEYS}
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for a, b in zip(KEYS[:-1], KEYS[1:]):
        for f in range(a, b + (1 if b == KEYS[-1] else 0)):
            w = (f - a) / (b - a)
            m = ((1 - w) * J[a] + w * J[b] > tau).astype(np.uint8)
            c = cv2.GaussianBlur(cv2.dilate(m, ker).astype(np.float32), (0, 0), feather)
            p = WORK / "masks_mat" / f"{f:05d}.png"
            al = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            cv2.imwrite(str(p), np.clip(np.minimum(al, c * 255) + 0.5, 0, 255).astype(np.uint8))
    print("[keys] capped frames 0 ..", KEYS[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true"); ap.add_argument("--blend", action="store_true"); ap.add_argument("--splice", action="store_true"); ap.add_argument("--cap", action="store_true")
    a = ap.parse_args()
    if a.run: run()
    if a.blend: blend()
    if a.splice: splice()
    if a.cap: cap()

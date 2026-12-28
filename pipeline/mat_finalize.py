"""MatAnyone alpha (1024x1024 crop-video space) -> full-resolution alpha, one resample per frame:
bicubic up to the crop's source size, then a guided filter against the full-res luma inside the edge band
(never nearest-neighbour). Writes work/masks_mat/NNNNN.png (full frame, uint8 soft alpha).
    python -m pipeline.mat_finalize [--src a1024] [--frames a-b] [--dst masks_mat]"""
import argparse, json
import numpy as np, cv2
from .common import *

MAT = WORK / "mat"


def finalize_frame(i, src="a1024", crops=None):
    crops = crops or json.loads((MAT / "crops.json").read_text())
    x0, y0, s = crops[str(i)]
    p = MAT / src / f"{i:05d}.png"
    a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    au = np.clip(cv2.resize(a.astype(np.float32) / 255, (s, s), interpolation=cv2.INTER_CUBIC), 0, 1)
    rgb = load16(DEN16 / f"{i:04d}.png")[y0:y0 + s, x0:x0 + s]
    g = luma(rgb).astype(np.float32)
    r = max(3, int(round(2.0 * s / 1024)))
    band = cv2.dilate(((au > 0.02) & (au < 0.98)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * r + 1, 6 * r + 1))) > 0
    gf = np.clip(guided_filter(g, au, r, 1e-4), 0, 1)
    al = np.where(band, gf, au)
    full = np.zeros((FULL_H, FULL_W), np.uint8)
    full[y0:y0 + s, x0:x0 + s] = np.clip(al * 255 + 0.5, 0, 255).astype(np.uint8)
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="a1024")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--dst", default="masks_mat")
    a = ap.parse_args()
    out = WORK / a.dst; out.mkdir(exist_ok=True)
    crops = json.loads((MAT / "crops.json").read_text())
    lo, hi = (0, N_FRAMES - 1) if a.frames is None else [int(v) for v in a.frames.split("-")]
    for i in range(lo, hi + 1):
        if not (MAT / a.src / f"{i:05d}.png").exists():
            continue
        cv2.imwrite(str(out / f"{i:05d}.png"), finalize_frame(i, a.src, crops))
    print("[finalize] done", flush=True)


if __name__ == "__main__":
    main()

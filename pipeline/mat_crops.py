"""Diver-tracking crop video for MatAnyone: square crop following the smoothed SAM bbox x 1.6, resized to 1024 px.
Outputs work/mat/crops.json ({i: [x0, y0, side]}) and work/mat_in/NNNNN.png (1024x1024 RGB, from the denoised frames).
The bbox track comes from the SAM 3.1 passes (work/masks_final = SAM masks, the previous mask stage)."""
import json, sys
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
from .common import *

MAT = WORK / "mat"
SIZE = 1024
MARGIN = 1.6


def bbox_track(src=WORK / "masks_final"):
    b = []
    for i in range(N_FRAMES):
        m = cv2.imread(str(src / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        ys, xs = np.nonzero(m)
        b.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return np.array(b, np.float64)


def build():
    MAT.mkdir(exist_ok=True); (WORK / "mat_in").mkdir(exist_ok=True)
    b = bbox_track()
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    raw = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    sm = lambda a: gaussian_filter1d(median_filter(a, 5, mode="nearest"), 1.5, mode="nearest")
    cx, cy, side = sm(cx), sm(cy), MARGIN * sm(raw)
    side = np.maximum(side, 1.3 * raw)                       # always keeps >= 15 % margin around the SAM bbox
    side = np.clip(side, 640, FULL_H)
    crops = {}
    for i in range(N_FRAMES):
        s = int(round(side[i]))
        x0 = int(round(min(max(cx[i] - s / 2, 0), FULL_W - s))); y0 = int(round(min(max(cy[i] - s / 2, 0), FULL_H - s)))
        crops[str(i)] = [x0, y0, s]
        rgb = load16(DEN16 / f"{i:04d}.png")[y0:y0 + s, x0:x0 + s]
        im = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA if s >= SIZE else cv2.INTER_CUBIC)
        cv2.imwrite(str(WORK / "mat_in" / f"{i:05d}.png"), np.clip(im[:, :, ::-1] * 255 + 0.5, 0, 255).astype(np.uint8))
    (MAT / "crops.json").write_text(json.dumps(crops))
    s = np.array([c[2] for c in crops.values()])
    print("crop side min/median/max", s.min(), int(np.median(s)), s.max(), "| scale to 1024: min %.2f max %.2f" % (SIZE / s.max(), SIZE / s.min()))


if __name__ == "__main__":
    build()

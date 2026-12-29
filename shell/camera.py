import numpy as np
from scipy.ndimage import gaussian_filter1d as G, minimum_filter1d as MN
SRC_W, SRC_H = 3840, 3360
def crop_height(i):                                      # source px; never below 1920, so nothing is upscaled
    s = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); i = np.asarray(i, float)
    return 1920 + 280 * s((i - 130) / 75) - 280 * s((i - 370) / 70)
def plan(cx, cy):                                        # stabilised centre of the whole-shell mask per source frame
    i = np.arange(len(cy)); H = crop_height(i); W = H * 9 / 16
    r = np.minimum(0, SRC_H - H - (cy - .5 * H)); r = G(MN(r, 33), 5, truncate=3)     # slide up smoothly before the bottom edge is reached
    y0 = cy - .5 * H + r; x0 = cx - .5 * W
    return np.clip(x0, 0, SRC_W - W), np.clip(y0, 0, SRC_H - H), W, H

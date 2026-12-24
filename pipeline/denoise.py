"""Temporal motion-compensated denoise + mild deblock/chroma clean-up (float32, full-res).

Stage 1: DIS flow (computed at 1/4 res on lightly blurred luma) from the centre frame to
         the +-1, +-2, +-3 neighbours; neighbours are warped (bicubic) onto the centre frame
         and blended with per-pixel robust weights. Pixels where a neighbour disagrees
         (particles, occlusions, mis-tracked diver edges) get ~0 weight, so specks and
         edges are never smeared.
Stage 2: coring against a guided-filtered copy (removes block/noise-level deviations only,
         keeps anything bigger than ~2T: specks, edges, rock texture), plus a stronger
         luma-guided chroma smooth against 4:2:0 chroma blotches.
"""
import numpy as np, cv2
from .common import *

TAU = 0.016          # temporal robust scale (blurred max-channel abs diff)
W_NEIGH = {1: 1.0, 2: 0.85, 3: 0.7}          # +-3 frames: averages the 8x8 compression grid away, which the skin lift would magnify
CORE_T = 0.004       # spatial coring threshold (luma)
CHROMA_R, CHROMA_EPS = 14, 0.02 ** 2


def _gray_small(rgb, scale=4):
    y = luma(rgb)
    y = cv2.GaussianBlur(y, (0, 0), 1.5)
    y = cv2.resize(y, (rgb.shape[1] // scale, rgb.shape[0] // scale), interpolation=cv2.INTER_AREA)
    return np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)


_dis = None
def flow_to(ref_small, mov_small, H, W, scale=4):
    """Flow so that ref(x) ~= mov(x + f), upsampled to HxW."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = _dis.calc(ref_small, mov_small, None)
    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) * float(scale)
    return f


def warp_nb(nb, flow):
    H, W = nb.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx = gx + flow[..., 0]; my = gy + flow[..., 1]
    return cv2.remap(nb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def temporal(center, nbs, tau=TAU):
    """center: HxWx3; nbs: list of (dist, neighbour_rgb)."""
    H, W = center.shape[:2]
    cs = _gray_small(center)
    cb = cv2.GaussianBlur(center, (0, 0), 1.0)
    acc = center.copy(); wsum = np.ones((H, W, 1), np.float32)
    for dist, nb in nbs:
        f = flow_to(cs, _gray_small(nb), H, W)
        wn = warp_nb(nb, f)
        d = np.abs(cv2.GaussianBlur(wn, (0, 0), 1.0) - cb).max(axis=2)
        d = cv2.dilate(d, np.ones((5, 5), np.uint8))
        w = (W_NEIGH[dist] * np.exp(-(d / tau) ** 2))[..., None].astype(np.float32)
        acc += w * wn; wsum += w
    return acc / wsum


def spatial(x, core_t=CORE_T):
    y = luma(x).astype(np.float32)
    # chroma: strong luma-guided smoothing of colour differences (opponent channels)
    cr, cg, cb_ = x[..., 0] - y, x[..., 1] - y, x[..., 2] - y
    ch = np.stack([cr, cb_], -1)
    ch_s = guided_filter(y, ch, CHROMA_R, CHROMA_EPS)
    cr, cb_ = ch_s[..., 0], ch_s[..., 1]
    cg = -(0.2126 * cr + 0.0722 * cb_) / 0.7152
    out = np.stack([y + cr, y + cg, y + cb_], -1)
    # luma coring (per-channel deviation from guided smooth, soft threshold)
    ys = guided_filter(y, y, 5, (0.012) ** 2)
    d = y - ys
    g = np.clip((np.abs(d) - core_t) / core_t, 0, 1)
    y_new = ys + d * g
    out += (y_new - y)[..., None]
    return out


def denoise_frame(i, cache, n=N_FRAMES):
    """cache: dict idx -> float32 rgb (caller keeps a sliding window)."""
    nbs = []
    for dist in (1, 2):
        for j in (i - dist, i + dist):
            if 0 <= j < n:
                nbs.append((dist, cache[j]))
    t = temporal(cache[i], nbs)
    return np.clip(spatial(t), 0, 1)

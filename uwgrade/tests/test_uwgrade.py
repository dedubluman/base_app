"""Self-contained checks (no SAM model, no video file needed).

    python -m uwgrade.tests.test_uwgrade
"""

from __future__ import annotations

import cv2
import numpy as np

from uwgrade import look as K
from uwgrade.config import Config, Segmenting, Stabilise
from uwgrade.shots import Segment, find_segments
from uwgrade.stabilise import Flow, clean_binary, stabilise_segment


def _iou(a, b):
    a, b = a > 0.5, b > 0.5
    return float((a & b).sum() / max((a | b).sum(), 1))


def _synthetic_clip(n=42, fw=270, fh=480, mw=135, mh=240):
    """Textured background with a textured disk moving right and down. Returns
    small frames (RGB uint8) and the exact disk masks at mask resolution."""
    rng = np.random.default_rng(3)
    bg = cv2.GaussianBlur(rng.random((fh + 80, fw + 80, 3)).astype(np.float32), (0, 0), 2.0)
    disk_tex = cv2.GaussianBlur(rng.random((fh + 80, fw + 80, 3)).astype(np.float32), (0, 0), 2.0)
    frames, masks = [], []
    for t in range(n):
        cx, cy = 70 + 3.0 * t, 160 + 3.0 * t
        yy, xx = np.mgrid[0:fh, 0:fw]
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) < 55 ** 2
        # the disk texture moves with the disk, the background stays put
        shift = np.float32([[1, 0, 3.0 * t], [0, 1, 3.0 * t]])
        tex = cv2.warpAffine(disk_tex, shift, (fw + 80, fh + 80))
        img = np.where(disk[..., None], tex[:fh, :fw], bg[:fh, :fw])
        frames.append((np.clip(img * 1.4 - 0.2, 0, 1) * 255).astype(np.uint8))
        masks.append(cv2.resize(disk.astype(np.float32), (mw, mh), interpolation=cv2.INTER_AREA))
    return np.stack(frames), np.stack(masks)


def test_segments_split_at_a_transition_zone():
    d = np.full(99, 0.02, np.float32)
    d[40:44] = [0.3, 0.35, 0.3, 0.6]          # splash: four unstable jumps in a row
    segs = find_segments(d, 100, Segmenting())
    assert [(s.kind, s.start, s.end) for s in segs] == [
        ("shot", 0, 40), ("transition", 41, 43), ("shot", 44, 99)], segs


def test_a_single_jump_is_a_hard_cut():
    d = np.full(59, 0.02, np.float32)
    d[30] = 0.9
    segs = find_segments(d, 60, Segmenting())
    assert [(s.kind, s.start, s.end) for s in segs] == [("shot", 0, 30), ("shot", 31, 59)], segs


def test_clean_binary_fills_holes_and_drops_specks():
    m = np.zeros((200, 200), np.uint8)
    m[40:160, 40:160] = 1
    m[90:93, 90:93] = 0                       # tiny hole
    m[5:7, 5:7] = 1                           # speck
    out = clean_binary(m, Stabilise())
    assert out[91, 91] == 1 and out[5, 5] == 0 and out[100, 100] == 1


def test_stabiliser_repairs_corrupted_samples_and_interpolates():
    frames, truth = _synthetic_clip()
    seg = Segment(0, len(frames) - 1, "shot")
    flow = Flow(frames, truth.shape[1:])
    stride = 3
    idx = list(range(0, len(frames), stride)) + [len(frames) - 1]
    clean = {i: truth[i] > 0.5 for i in idx}
    out, rep = stabilise_segment(clean, seg, flow, Stabilise(), stride)
    assert min(_iou(out[t], truth[t]) for t in range(seg.n)) > 0.93, "interpolation drifted"
    # sabotage: tracker loss, a drifted mask, garbage
    bad = {k: v.copy() for k, v in clean.items()}
    bad[idx[3]][:] = False
    bad[idx[6]] = cv2.warpAffine(bad[idx[6]].astype(np.uint8), np.float32([[1, 0, 30], [0, 1, 40]]),
                                 truth.shape[:0:-1]) > 0
    bad[idx[9]] = np.random.default_rng(0).random(truth.shape[1:]) > 0.5
    out2, rep2 = stabilise_segment(bad, seg, flow, Stabilise(), stride)
    assert {idx[3], idx[6], idx[9]} <= set(rep2["pops"]), rep2["pops"]
    worst = min(_iou(out2[t], truth[t]) for t in range(seg.n))
    assert worst > 0.9, f"repair left a bad frame (IoU {worst:.3f})"


def test_an_object_entering_the_frame_is_not_a_pop():
    """The reef is detected only in the last two samples of its shot; the
    samples before are empty. That is a real appearance, not tracker noise."""
    frames, truth = _synthetic_clip()
    seg = Segment(0, len(frames) - 1, "shot")
    flow = Flow(frames, truth.shape[1:])
    stride = 3
    idx = list(range(0, len(frames), stride)) + [len(frames) - 1]
    appear = 30
    gt = truth.copy()
    gt[:appear] = 0
    samples = {i: gt[i] > 0.5 for i in idx}
    out, rep = stabilise_segment(samples, seg, flow, Stabilise(), stride)
    assert not [p for p in rep["pops"] if p >= appear - stride], rep["pops"]
    assert _iou(out[-1], gt[-1]) > 0.9, "the last frame lost the object"


def test_look_is_bounded_and_white_stays_white():
    p = K.default_params()
    rng = np.random.default_rng(1)
    x = rng.random((4096, 3)).astype(np.float32) * 1.3
    y = K.grade_rgb(x, p)
    assert y.min() >= 0 and y.max() <= 1.0
    white = K.grade_rgb(np.full((1, 3), 1.2, np.float32), K.default_params())[0]
    assert white.min() > 0.8 and (white.max() - white.min()) < 0.2, white   # no pink/lavender flash


def test_adapt_cannot_amplify_a_bright_frame_into_clipping():
    p = K.default_params()
    x = np.full((8, 8, 3), 0.9, np.float32)
    ped = np.array([0.04, 0.1, 0.12], np.float32)
    # statistics smoothed across a splash say "dark" (0.17) but the frame itself is bright (0.9)
    dark_stats = K.adapt(x, ped, 0.17, p, (0.6, 1.9), med_raw=None)
    own_limit = K.adapt(x, ped, 0.17, p, (0.6, 1.9), med_raw=0.9)
    assert own_limit.max() < dark_stats.max() * 0.8


def test_a_dark_frame_lift_does_not_clip_its_bright_patch():
    p = K.default_params()
    x = np.full((8, 8, 3), 0.12, np.float32)
    x[:2] = 0.92                                  # sunlit surface patch in a dark frame
    ped = np.array([0.01, 0.1, 0.13], np.float32)
    z = K.adapt(x, ped, 0.15, p, (0.6, 1.9), med_raw=0.15)
    assert z[:2].max() < 1.15, z[:2].max()        # was ~1.5 with a uniform gain
    flat = K.adapt(x, ped, 0.15, dict(p, exp_norm=0.0), (0.6, 1.9), med_raw=0.15)
    assert z[4:].mean() > flat[4:].mean() * 1.2   # the dark part is still lifted


def test_cyan_teal_chroma_is_capped_below_the_gamut_peak():
    """The 'no neon' ceiling must really limit: saturated cyan/aqua/teal inputs
    (OKLab chroma up to 0.155 in sRGB) stay at or below ~chroma_limit."""
    p = K.default_params()
    cyans = np.array([[0, 1, 1], [0.1, 0.95, 0.95], [0, 0.9, 1.0], [0.05, 0.8, 0.7],
                      [0, 0.7, 0.8], [0.2, 1, 0.9]], np.float32)
    worst = 0.0
    for gain in (0.4, 0.7, 1.0):
        y = K.grade_rgb(cyans * gain, p)
        lab = K.rgb_to_oklab(y)
        worst = max(worst, float(np.hypot(lab[:, 1], lab[:, 2]).max()))
    assert worst <= p["chroma_limit"] + 0.015, worst
    # ... while an ordinary dull teal is left alone (the limiter has a linear part)
    dull = np.array([[0.1, 0.26, 0.26]], np.float32)
    lab_in, lab_out = K.rgb_to_oklab(dull), K.rgb_to_oklab(K.grade_rgb(dull, p))
    assert np.hypot(lab_out[:, 1], lab_out[:, 2]).max() < 0.09


if __name__ == "__main__":
    import sys

    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)

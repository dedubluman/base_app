"""Frame statistics, segment detection (cuts / transition zones) and the
segment-aware temporal smoothing of the per-frame tone statistics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .config import Segmenting, Tone
from .video import VideoInfo, iter_frames

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
LUMA_Q = (0.5, 2, 10, 25, 50, 75, 90, 98, 99.5)
SMALL_W = 270                     # analysis resolution (width px)


@dataclass
class Segment:
    start: int                    # first frame (inclusive)
    end: int                      # last frame (inclusive)
    kind: str                     # "shot" | "transition"

    @property
    def n(self) -> int:
        return self.end - self.start + 1


# --------------------------------------------------------------------------
# per-frame statistics
# --------------------------------------------------------------------------

def analyse_frames(video: Path, info: VideoInfo, cache: Path,
                   tone: Tone) -> dict[str, np.ndarray]:
    """One decode pass at 270 px width. Cached in ``cache/stats.npz`` and
    ``cache/small.npy`` (the small frames feed optical flow later)."""
    f_stats, f_small = cache / "stats.npz", cache / "small.npy"
    key = (info.n_frames, tone.pedestal_percentile)
    if f_stats.exists() and f_small.exists():
        z = np.load(f_stats)
        if tuple(z["key"]) == key:
            return {k: z[k] for k in z.files}
    cache.mkdir(parents=True, exist_ok=True)
    small, rows = [], {k: [] for k in ("luma_q", "chan_lo", "chan_med", "mean_rgb")}
    hists = []
    for f in iter_frames(video, info, scale_w=SMALL_W):
        small.append((np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8))
        y = f @ LUMA
        flat = f.reshape(-1, 3)
        rows["luma_q"].append(np.percentile(y, LUMA_Q))
        rows["chan_lo"].append(np.percentile(flat, tone.pedestal_percentile, axis=0))
        rows["chan_med"].append(np.median(flat, axis=0))
        rows["mean_rgb"].append(flat.mean(0))
        h = cv2.calcHist([small[-1]], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        hists.append(h / h.sum())
    hists = np.asarray(hists)
    out = {k: np.asarray(v, np.float32) for k, v in rows.items()}
    out["hist_dist"] = (0.5 * np.abs(np.diff(hists, axis=0)).sum(1)).astype(np.float32)
    out["key"] = np.asarray(key)
    np.save(f_small, np.stack(small))
    np.savez(f_stats, **out)
    return out


def load_small_frames(cache: Path) -> np.ndarray:
    return np.load(cache / "small.npy")


# --------------------------------------------------------------------------
# segments
# --------------------------------------------------------------------------

def find_segments(hist_dist: np.ndarray, n_frames: int,
                  cfg: Segmenting) -> list[Segment]:
    """Split the clip at unstable frame-to-frame jumps.

    ``hist_dist[i]`` is the colour-histogram distance between frame i and i+1.
    Unstable jumps closer than ``merge_gap`` form one transition zone covering
    the frames from just after the first jump to the last jump's own frame
    (frame ``last`` is still the transition; ``last + 1`` is the first clean
    frame of the next shot).
    """
    thr = max(cfg.unstable_min, cfg.unstable_factor * float(np.median(hist_dist)))
    unstable = np.flatnonzero(hist_dist > thr)
    zones: list[list[int]] = []
    for i in unstable:
        if zones and i - zones[-1][-1] <= cfg.merge_gap:
            zones[-1].append(int(i))
        else:
            zones.append([int(i)])
    segs, cur = [], 0
    for z in zones:
        a, b = z[0] + 1, z[-1]                    # transition frames, inclusive
        a, b = max(0, a - cfg.zone_pad), min(n_frames - 1, b + cfg.zone_pad)
        if len(z) == 1:                           # a single jump is a hard cut
            if z[0] + 1 > cur:
                segs.append(Segment(cur, z[0], "shot"))
            cur = z[0] + 1
            continue
        if a > cur:
            segs.append(Segment(cur, a - 1, "shot"))
        segs.append(Segment(a, b, "transition"))
        cur = b + 1
    if cur <= n_frames - 1:
        segs.append(Segment(cur, n_frames - 1, "shot"))
    return segs


def segment_ids(segs: list[Segment], n: int) -> np.ndarray:
    ids = np.zeros(n, np.int32)
    for k, s in enumerate(segs):
        ids[s.start:s.end + 1] = k
    return ids


# --------------------------------------------------------------------------
# segment-aware smoothing of per-frame statistics
# --------------------------------------------------------------------------

def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def smooth_stats(stats: dict[str, np.ndarray], segs: list[Segment],
                 tone: Tone) -> dict[str, np.ndarray]:
    """Median + Gaussian smoothing inside every stable shot. A transition zone
    (splash foam, flash frames ...) never contributes its own statistics: its
    values are a smooth blend from the previous shot's last smoothed value to
    the next shot's first one, so the exposure cannot pump on outlier frames."""
    out = {}
    for name in ("luma_q", "chan_lo", "chan_med", "mean_rgb"):
        a = stats[name].astype(np.float64)
        s = np.empty_like(a)
        for seg in segs:
            if seg.kind != "shot":
                continue
            x = a[seg.start:seg.end + 1]
            x = median_filter(x, size=(min(5, len(x) | 1), 1), mode="nearest")
            s[seg.start:seg.end + 1] = gaussian_filter1d(
                x, tone.stat_sigma, axis=0, mode="nearest")
        for k, seg in enumerate(segs):
            if seg.kind == "shot":
                continue
            prev = next((s[o.end] for o in reversed(segs[:k]) if o.kind == "shot"), None)
            nxt = next((s[o.start] for o in segs[k + 1:] if o.kind == "shot"), None)
            prev = nxt if prev is None else prev
            nxt = prev if nxt is None else nxt
            t = _smoothstep((np.arange(seg.n) + 1) / (seg.n + 1))
            s[seg.start:seg.end + 1] = (prev[None] * (1 - t)[:, None]
                                        + nxt[None] * t[:, None])
        out[name] = s.astype(np.float32)
    return out


def save_segments(segs: list[Segment], path: Path) -> None:
    path.write_text(json.dumps([asdict(s) for s in segs], indent=1))

"""Stage orchestration. Each stage reads and writes the on-disk cache, so any
stage can be re-run alone (``python -m uwgrade <stage>``)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .shots import (Segment, analyse_frames, find_segments, save_segments,
                    smooth_stats)
from .video import VideoInfo, probe

REPO = Path(__file__).resolve().parent.parent


def make_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    return log


@dataclass
class Context:
    cfg: Config
    video: Path
    cache: Path
    info: VideoInfo
    stats: dict
    smooth: dict
    segs: list[Segment]
    log: callable

    @property
    def n(self) -> int:
        return self.info.n_frames


def prepare(cfg: Config, video: Path, cache_root: Path | None = None,
            log=None) -> Context:
    video = video.resolve()
    cache = ((cache_root or REPO / ".cache" / "uwgrade") / video.stem).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    log = log or make_logger(cache / "run.log")
    info = probe(video)
    stats = analyse_frames(video, info, cache, cfg.tone)
    segs = find_segments(stats["hist_dist"], info.n_frames, cfg.segmenting)
    save_segments(segs, cache / "segments.json")
    smooth = smooth_stats(stats, segs, cfg.tone)
    (cache / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1, default=list))
    log(f"[prepare] {video.name}: {info.width}x{info.height} {float(info.fps):.3f} fps, "
        f"{info.n_frames} frames, segments "
        + ", ".join(f"{s.kind}[{s.start}-{s.end}]" for s in segs))
    return Context(cfg, video, cache, info, stats, smooth, segs, log)

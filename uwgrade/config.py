"""Every tunable value of the pipeline, in one place.

Any key can be overridden from a JSON file with ``--config my.json``; keys that
are left out keep the defaults below.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class Segmenting:
    """How the clip is split into temporally coherent segments.

    A segment boundary is a place where the picture changes faster than any
    tracker or smoother should be trusted across (a cut, or here the camera
    plunging through the water surface). SAM sessions restart at every
    boundary and mask smoothing never crosses one.
    """

    # frame i -> i+1 counts as "unstable" if its histogram distance exceeds
    # this many times the clip's median frame-to-frame distance ...
    unstable_factor: float = 7.0
    # ... and at least this absolute value (guards against near-static clips)
    unstable_min: float = 0.08
    # unstable frames closer together than this belong to one transition zone
    merge_gap: int = 3
    # frames of a transition zone are padded by this many frames on each side
    zone_pad: int = 0
    # longest stable segment SAM tracks in one session (RAM bound: SAM keeps
    # ~100 MB of features per frame); longer ones are chunked with overlap
    chunk_frames: int = 24            # in sampled frames
    chunk_overlap: int = 4


@dataclass
class Sam:
    sam_root: str = "sam3"
    checkpoint: str = "checkpoints/sam3.1/sam3.1_multiplex.pt"
    # SAM 3.1 text concepts (one tracking session per concept and chunk).
    #   region   which grading region the concept feeds ("rock" | "reef" | "water")
    #   segments indices of the stable shots (see `segments.json`) it runs on
    #   reverse  process the shot from its end backward in time (for things that
    #            are only visible at the end: SAM tracks what the first frame shows)
    #   prob     detection threshold (default 0.5)
    # Probed on this clip's frames: "cave wall" / "water" are reliable above
    # the surface (shot 0); "water" under the surface flips between "nothing"
    # and "the whole frame", so there water is the complement of rock/reef.
    # "reef" finds the reef edge of the underwater shot (shot 2).
    concepts: list[dict] = field(default_factory=lambda: [
        {"name": "cave_wall", "text": "cave wall", "region": "rock", "segments": [0]},
        {"name": "water", "text": "water", "region": "water", "segments": [0]},
        {"name": "reef", "text": "reef", "region": "reef", "segments": [2],
         "reverse": True, "prob": 0.4},
    ])
    max_num_objects: int = 12
    detector_batch: int = 2
    cpu_threads: int = 0              # 0 = all cores
    jpeg_quality: int = 2
    # Frames SAM actually sees = every `stride`-th frame of a segment (always
    # including its last frame). Masks of the frames in between come from the
    # flow-aligned temporal fusion in stabilise.py. 1 = every frame.
    stride: int = 3
    # SAM output mask width (px) kept in the cache; height follows the aspect.
    mask_width: int = 540


@dataclass
class Stabilise:
    """Temporal mask stabilisation (all inside one segment)."""

    # optical flow resolution (width px) used to align neighbouring masks
    flow_width: int = 270
    # half-window (frames) of the flow-aligned temporal filter
    window: int = 3
    # Gaussian sigma of the temporal weights, in frames
    sigma: float = 1.6
    # a frame whose flow-aligned IoU against the aligned neighbours' consensus
    # falls below this is a "pop": replaced by the consensus
    pop_iou: float = 0.82
    # a sample can only be judged if the neighbours on both sides agree with
    # each other at least this well (otherwise the change may be real: an
    # object entering or leaving the frame)
    neighbour_iou: float = 0.60
    # morphological clean-up on the soft masks (fractions of mask width)
    close_frac: float = 0.006
    hole_area_frac: float = 0.0006    # holes smaller than this get filled
    speck_area_frac: float = 0.0004   # islands smaller than this are removed
    # edge feather: Gaussian sigma as a fraction of the output width, plus an
    # edge-aware (guided-filter) refinement against the video frame
    feather_frac: float = 0.006
    guide_radius_frac: float = 0.006
    guide_eps: float = 4e-3


@dataclass
class Tone:
    """Per-frame adaptive normalisation in front of the shared look."""

    # temporal smoothing (frames, Gaussian sigma) of the per-frame statistics
    stat_sigma: float = 7.0
    # how much of the veiling light / colour cast (per-channel low percentile)
    # is removed from the shadows
    pedestal_removal: float = 0.92
    pedestal_percentile: float = 1.0
    # partial exposure normalisation: 0 = keep source exposure, 1 = every
    # frame lands on `target_median`. The footage's own brightness changes
    # (looking up into the sun vs. down into the blue) stay partly alive.
    exposure_norm: float = 0.65
    target_median: float = 0.30
    gain_limits: tuple[float, float] = (0.6, 1.9)


@dataclass
class Look:
    """Reference-fitted grade (parameters are written by ``fit``)."""

    params_file: str = "uwgrade/look_params.json"
    lut_size: int = 65
    # master strength of the regional modulation driven by the SAM masks
    region_strength: float = 1.0
    grain: float = 0.011              # luma-dependent film grain amplitude
    grain_size: float = 1.15          # px, grain correlation length
    clarity_rock: float = 0.42        # micro-contrast on rock (unsharp amount)
    clarity_water: float = 0.16       # crisp separation of particles in water
    clarity_radius_frac: float = 0.0016


@dataclass
class Encode:
    crf: int = 17
    preset: str = "slow"
    profile: str = "high"
    dither: bool = True
    # Output canvas. None = the source frame size. "WxH" forces a canvas;
    # "fit" mode letterboxes (contain) or crops (cover) into it.
    size: str | None = None
    fit: str = "contain"


@dataclass
class Config:
    segmenting: Segmenting = field(default_factory=Segmenting)
    sam: Sam = field(default_factory=Sam)
    stabilise: Stabilise = field(default_factory=Stabilise)
    tone: Tone = field(default_factory=Tone)
    look: Look = field(default_factory=Look)
    encode: Encode = field(default_factory=Encode)

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(obj, data: dict):
    for f in fields(obj):
        if f.name not in data:
            continue
        cur, new = getattr(obj, f.name), data[f.name]
        if is_dataclass(cur) and isinstance(new, dict):
            _merge(cur, new)
        elif isinstance(cur, tuple):
            setattr(obj, f.name, tuple(new))
        else:
            setattr(obj, f.name, new)
    return obj


def load_config(path: str | None) -> Config:
    cfg = Config()
    if path:
        _merge(cfg, json.loads(Path(path).read_text()))
    return cfg

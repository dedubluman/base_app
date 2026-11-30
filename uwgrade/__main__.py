"""Command line: ``python -m uwgrade <stage> --input clip.mov [...]``.

Stages (each reads/writes the cache, so they can be run one by one):

  analyse   frame statistics + segments            (seconds)
  sam       SAM 3.1 masks per concept/chunk        (slow on CPU; resumable)
  fit       fit the look to the reference pairs    (about a minute)
  render    stabilise masks, grade, encode the MP4
  verify    ffprobe + mask-stability + colour-continuity QC
  all       analyse -> sam -> fit -> render -> verify
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .pipeline import REPO, prepare


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="uwgrade", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["analyse", "sam", "fit", "render", "verify", "all"])
    ap.add_argument("--input", "-i", required=True, type=Path)
    ap.add_argument("--output", "-o", type=Path, default=None,
                    help="final .mp4 (default output/<stem>_graded.mp4)")
    ap.add_argument("--config", type=str, default=None, help="JSON overrides")
    ap.add_argument("--only", nargs="*", help="sam: only these concept names")
    ap.add_argument("--size", type=str, default=None,
                    help="output canvas WxH (default: source size)")
    ap.add_argument("--fit", choices=["contain", "cover"], default=None,
                    help="how a different --size is fitted (default contain)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="render only the first N frames (testing; never the deliverable)")
    ap.add_argument("--regions-only", action="store_true",
                    help="fit: keep the base look, refit only the regional offsets")
    ap.add_argument("--keep-cache", action="store_true",
                    help="render/all: keep the working cache afterwards")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.size:
        cfg.encode.size = a.size
    if a.fit:
        cfg.encode.fit = a.fit
    ctx = prepare(cfg, a.input)
    out = a.output or REPO / "output" / f"{a.input.stem}_graded.mp4"
    if a.max_frames:        # a truncated test render must never land in output/
        out = ctx.cache / f"test_{a.max_frames}frames.mp4"

    if a.stage in ("sam", "all"):
        from .sam_masks import run_sam
        run_sam(ctx.video, ctx.n, ctx.segs, cfg, REPO, ctx.cache, only=a.only, log=ctx.log)
    if a.stage in ("fit", "all"):
        from .stages import do_fit
        do_fit(ctx, regions_only=a.regions_only)
    if a.stage in ("render", "all"):
        from .stages import do_render
        do_render(ctx, out, max_frames=a.max_frames)
    ok = True
    if a.stage in ("verify", "all"):
        from .stages import cleanup, do_verify
        ok = do_verify(ctx, out)
        if ok and a.stage == "all":
            cleanup(ctx, a.keep_cache)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

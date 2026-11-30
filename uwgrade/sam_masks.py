"""SAM 3.1 segmentation of the semantic regions, with anti-drift safeguards.

* One SAM 3.1 session per (concept, segment, chunk). Segments come from
  ``shots.find_segments``, so a tracker never has to follow an object through
  a cut or a splash.
* Every session is prompted with the text concept on its own first frame
  (fresh detection) and covers at most ``chunk_frames`` sampled frames, so
  tracking error cannot accumulate: it restarts from a new detection.
* A concept's mask is the *union of all instances* SAM reports, so the
  region never depends on object ids that may differ between sessions.
* Chunks overlap; in the overlap each sampled frame takes the mask of the
  chunk in which it sits closer to the (freshly detected) start.
* Raw results are cached per chunk (resumable) at ``cache/sam/<concept>/``.
  Stabilisation (``stabilise.py``) runs afterwards on these samples.

SAM runs on the *sampled* frames only (every ``stride``-th frame of a
segment); the frames in between get their masks from flow-aligned temporal
fusion. The CPU port from ``shades.sam31_cpu`` is used when there is no CUDA.
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from shades.config import Masking
from shades.masking import _build_predictor, _PeakRSS

from .config import Config
from .shots import Segment


def sample_frames(seg: Segment, stride: int) -> list[int]:
    """Frames SAM sees: every stride-th of the segment, always incl. its last."""
    idx = list(range(seg.start, seg.end + 1, max(1, stride)))
    if idx[-1] != seg.end:
        idx.append(seg.end)
    return idx


def plan_chunks(n_samples: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """[(first, last_exclusive)] over sample positions, overlapping."""
    out, s = [], 0
    while True:
        e = min(n_samples, s + size)
        out.append((s, e))
        if e == n_samples:
            return out
        s = e - overlap


def extract_jpegs(video: Path, out_dir: Path, quality: int, n_frames: int) -> None:
    if out_dir.exists() and len(list(out_dir.glob("*.jpg"))) == n_frames:
        return
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video),
                    "-fps_mode", "passthrough", "-q:v", str(quality),
                    "-start_number", "0", str(out_dir / "%05d.jpg")], check=True)


def chunk_file(cache: Path, concept: str, seg_i: int, ci: int) -> Path:
    return cache / "sam" / concept / f"seg{seg_i:02d}_chunk{ci:02d}.npz"


def concept_jobs(segs: list[Segment], cfg: Config) -> list[tuple[dict, int, list[int], list[tuple[int, int]]]]:
    """[(concept, seg index, sampled frames in processing order, chunk plan)].

    A concept with ``"reverse": true`` is processed from the END of the shot
    backward in time. SAM tracks objects that are visible on the first frame
    of a session; one that only *appears* later has to pass a stricter
    new-detection test. For things that are only present at the end of a shot
    (the reef in the last frames here) the session therefore starts there."""
    jobs = []
    for c in cfg.sam.concepts:
        for si in c["segments"]:
            seg = segs[si]
            if seg.kind != "shot":
                raise ValueError(f"concept {c['name']}: segment {si} is a transition")
            idx = sample_frames(seg, cfg.sam.stride)
            if c.get("reverse"):
                idx = idx[::-1]
            jobs.append((c, si, idx, plan_chunks(len(idx), cfg.segmenting.chunk_frames,
                                                 cfg.segmenting.chunk_overlap)))
    return jobs


def run_sam(video: Path, n_frames: int, segs: list[Segment], cfg: Config,
            repo_root: Path, cache: Path, only: list[str] | None = None,
            log=print) -> None:
    """Run SAM 3.1 for every configured concept over its segments; resumable."""
    scfg = cfg.sam
    todo = []
    for c, si, idx, chunks in concept_jobs(segs, cfg):
        if only and c["name"] not in only:
            continue
        for ci, (a, b) in enumerate(chunks):
            if not chunk_file(cache, c["name"], si, ci).exists():
                todo.append((c, si, ci, idx[a:b]))
    total = sum(len(t[3]) for t in todo)
    if not todo:
        log("[sam] all chunks cached")
        return
    log(f"[sam] {len(todo)} chunks / {total} sampled frames to run")

    frames_dir = (cache / "sam_frames").resolve()
    extract_jpegs(video, frames_dir, scfg.jpeg_quality, n_frames)
    fh, fw = cv2.imread(str(frames_dir / "00000.jpg")).shape[:2]
    mw = scfg.mask_width
    mh = int(round(fh * mw / fw))
    mcfg = Masking(sam_root=scfg.sam_root, checkpoint=scfg.checkpoint,
                   max_num_objects=scfg.max_num_objects,
                   detector_batch=scfg.detector_batch, cpu_threads=scfg.cpu_threads)
    rss, t0 = _PeakRSS(), time.time()
    pred, on_gpu = _build_predictor(mcfg, repo_root, repo_root / ".cache")
    log(f"[sam] SAM 3.1 loaded on {'CUDA' if on_gpu else 'CPU (port)'} "
        f"in {time.time() - t0:.0f}s, peak RSS {rss.take():.1f} GB")

    done, t_all = 0, time.time()
    for c, si, ci, frames in todo:
        t0 = time.time()
        cdir = (cache / "sam_chunk_tmp").resolve()
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir()
        for j, fi in enumerate(frames):            # chunk-local <index>.jpg for SAM
            (cdir / f"{j:05d}.jpg").symlink_to(frames_dir / f"{fi:05d}.jpg")
        sid = pred.handle_request(
            {"type": "start_session", "resource_path": str(cdir)})["session_id"]
        prob = float(c.get("prob") or 0.5)
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0,
                             "text": c["text"], "output_prob_thresh": prob})
        masks = np.zeros((len(frames), mh, mw), np.uint8)
        n_inst = np.zeros(len(frames), np.int16)
        got = np.zeros(len(frames), bool)
        for resp in pred.handle_stream_request(
                {"type": "propagate_in_video", "session_id": sid,
                 "propagation_direction": "forward", "output_prob_thresh": prob}):
            j = int(resp["frame_index"])
            out = resp["outputs"]
            bm = np.asarray(out["out_binary_masks"])
            union = bm.any(0) if (bm.ndim == 3 and len(bm)) else np.zeros((fh, fw), bool)
            if union.shape != (mh, mw):
                union = cv2.resize(union.astype(np.float32), (mw, mh),
                                   interpolation=cv2.INTER_AREA) > 0.5
            masks[j] = union
            n_inst[j] = len(out["out_obj_ids"])
            got[j] = True
        pred.handle_request({"type": "close_session", "session_id": sid})
        if not got.all():
            log(f"[sam] WARNING {c['name']} seg{si} chunk{ci}: no output for sample "
                f"positions {np.flatnonzero(~got).tolist()} (treated as empty)")
        f = chunk_file(cache, c["name"], si, ci)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, frames=np.asarray(frames), masks=masks, n_inst=n_inst,
                            text=c["text"])
        done += len(frames)
        el = time.time() - t_all
        log(f"[sam] {c['name']} seg{si} chunk{ci} frames {frames[0]}-{frames[-1]} "
            f"({len(frames)} samples): instances {n_inst.min()}-{n_inst.max()}, "
            f"area {masks.mean():.3f}, {time.time() - t0:.0f}s, "
            f"peak RSS {rss.take():.1f} GB | {done}/{total} done, "
            f"ETA {el / done * (total - done) / 60:.0f} min")
        gc.collect()
    shutil.rmtree(cache / "sam_chunk_tmp", ignore_errors=True)
    log(f"[sam] finished in {(time.time() - t_all) / 60:.1f} min")


def load_samples(cache: Path, concept: dict, seg_i: int, seg: Segment,
                 cfg: Config) -> dict[int, np.ndarray]:
    """Merge a segment's chunk files into {frame index -> binary mask}."""
    idx = sample_frames(seg, cfg.sam.stride)          # count only; chunk files hold the frames
    chunks = plan_chunks(len(idx), cfg.segmenting.chunk_frames, cfg.segmenting.chunk_overlap)
    best: dict[int, tuple[float, np.ndarray]] = {}
    for ci in range(len(chunks)):
        z = np.load(chunk_file(cache, concept["name"], seg_i, ci))
        for j, fi in enumerate(z["frames"]):
            # position inside the chunk: 0 = freshly detected, 1 = most drift
            rel = j / max(1, len(z["frames"]) - 1)
            if int(fi) not in best or rel < best[int(fi)][0]:
                best[int(fi)] = (rel, z["masks"][j])
    return {k: v[1] for k, v in best.items()}

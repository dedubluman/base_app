#!/usr/bin/env python3
"""Head-crop SAM 3.1 pass for the hair-only mask.

On the full 1232x1078 frame the head is ~130 px wide and SAM 3.1's text-prompted
"hair" mask bleeds into the ear / dive mask / cheek. Here SAM sees a head-centred
window upsampled to 1008x1008 (a few times more pixels on the hair boundary).
The crop is only an input to SAM; the graded video is always rendered from the
original frames. Writes masks/diver__haircrop/subject/NNNNN.png (full-frame size).

  python diver_head_crop.py prep                      # window track + crop frames
  python diver_head_crop.py probe 150,176,195 [text]  # detector only, writes PNG sheet
  python diver_head_crop.py run [--start a --end b]   # chunked tracking (resumable)
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d

REPO = Path(__file__).resolve().parent
STEM = "diver"
WIN = 264          # window side in source px
SAMS = 1008
CACHE = REPO / ".cache" / "sam_frames_diver_head"
TRACK = REPO / ".cache" / "head_window.json"
OUT = REPO / "masks" / "diver__haircrop" / "subject"


def source_frames():
    d = REPO / ".cache" / "sam_frames_diver_bwd"      # 00000.jpg ... (q=2 jpeg of the source)
    return d


def prep(args):
    import subprocess
    n = 272
    # head centre from the existing (rough) hair mask + the part masks' residual zone
    hair = [cv2.imread(str(REPO / f"masks/diver__hair/subject/{i:05d}.png"), 0) for i in range(n)]
    pts = []
    for h in hair:
        ys, xs = np.nonzero(h > 127)
        pts.append([xs.mean(), ys.mean()] if len(ys) > 200 else [np.nan, np.nan])
    pts = np.array(pts)
    idx = np.arange(n)
    for c in range(2):
        ok = ~np.isnan(pts[:, c]); pts[:, c] = np.interp(idx, idx[ok], pts[ok, c])
    # hair centroid is above the face centre; look a bit lower so mask + ears fit
    pts[:, 1] += 0.18 * WIN
    pts = np.stack([gaussian_filter1d(pts[:, 0], 3), gaussian_filter1d(pts[:, 1], 3)], 1)
    H, W = 1078, 1232
    win = []
    for i in range(n):
        x0 = int(np.clip(round(pts[i, 0] - WIN / 2), 0, W - WIN)); y0 = int(np.clip(round(pts[i, 1] - WIN / 2), 0, H - WIN))
        win.append([x0, y0])
    TRACK.write_text(json.dumps({"win": WIN, "xy": win}))
    shutil.rmtree(CACHE, ignore_errors=True); CACHE.mkdir(parents=True)
    src = REPO / "inputs/diver.mov"
    tmp = CACHE.parent / "head_src_png"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vsync", "0", str(tmp / "%05d.png")], check=True)
    for i in range(n):
        im = cv2.imread(str(tmp / f"{i + 1:05d}.png"))
        x0, y0 = win[i]
        c = cv2.resize(im[y0:y0 + WIN, x0:x0 + WIN], (SAMS, SAMS), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(CACHE / f"{i:05d}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 97])
    shutil.rmtree(tmp)
    print("prepared", n, "crops; window", WIN, "x range", min(w[0] for w in win), max(w[0] for w in win))


def paste(mask_crop, i, track):
    """crop-space (1008x1008) bool mask -> full-frame uint8 mask."""
    x0, y0 = track["xy"][i]; w = track["win"]
    m = cv2.resize(mask_crop.astype(np.float32), (w, w), interpolation=cv2.INTER_AREA) > 0.5
    full = np.zeros((1078, 1232), np.uint8)
    full[y0:y0 + w, x0:x0 + w] = m
    return full


def pick(masks, lo=8000, hi=140000):
    """the hair detection: plausible area, nearest the window's upper-centre."""
    best, bs = None, -1
    for mm in masks:
        m = np.asarray(mm) > 0
        a = int(m.sum())
        if not lo <= a <= hi:
            continue
        ys, xs = np.nonzero(m)
        d = np.hypot(xs.mean() - SAMS * 0.5, ys.mean() - SAMS * 0.42)
        sc = a / (1 + d / 300)
        if sc > bs:
            best, bs = m, sc
    return best


def old_seed(i, track):
    """the earlier full-frame hair mask, cut to the head window and scaled to SAM's input size."""
    m = cv2.imread(str(REPO / f"masks/diver__hair/subject/{i:05d}.png"), 0)
    if m is None:
        return None
    x0, y0 = track["xy"][i]; w = track["win"]
    c = cv2.resize((m[y0:y0 + w, x0:x0 + w] > 127).astype(np.uint8), (SAMS, SAMS), interpolation=cv2.INTER_NEAREST) > 0
    return c if 8000 <= c.sum() <= 140000 else None


def run(args):
    sys.path.insert(0, str(REPO))
    from diver_masks_bwd import prompts_from_mask
    from shades.config import Masking
    from shades.masking import _build_predictor
    track = json.loads(TRACK.read_text()); n = len(track["xy"])
    OUT.mkdir(parents=True, exist_ok=True)
    pred, on_gpu = _build_predictor(Masking(parts={}), REPO, REPO / ".cache")

    def _build_sam2_output(inference_state, frame_idx, refined_obj_id_to_mask=None):
        o = dict(inference_state["cached_frame_outputs"].get(frame_idx, {}))
        o.update(refined_obj_id_to_mask or {})
        return o
    pred.model._build_sam2_output = _build_sam2_output
    stop = n if args.end is None else min(n, args.end)
    chunks, s = [], args.start
    while True:
        e = min(stop, s + args.chunk)
        chunks.append((s, e))
        if e == stop:
            break
        s = e - args.overlap
    for cs, ce in chunks:
        if not args.force and all((OUT / f"{i:05d}.png").exists() for i in range(cs, ce)):
            print(f"[head] chunk {cs}-{ce - 1} done, skip", flush=True); continue
        t0 = time.time()
        cdir = REPO / ".cache" / "sam_chunk_diver_head"
        shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
        for i in range(cs, ce):
            (cdir / f"{i - cs:05d}.jpg").symlink_to(CACHE / f"{i:05d}.jpg")
        sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        mid = cs + (ce - cs) // 2
        seed = None
        for f in ([mid, cs + (ce - cs) // 4] if not args.no_detect else []):
            r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": f - cs, "text": args.text})
            m = pick(r["outputs"]["out_binary_masks"])
            if m is not None:
                seed = (f, m); print(f"[head] detector seed on frame {f}", flush=True); break
        if seed is None:        # dark frames: the text detector finds nothing -> refine the rough mask with SAM clicks
            for f in (mid, cs + (ce - cs) // 4, cs + 3 * (ce - cs) // 4):
                m = old_seed(f, track)
                if m is not None:
                    seed = (f, m); print(f"[head] rough-mask seed on frame {f}", flush=True); break
        got = {}
        if seed is not None:
            f, m = seed
            pts, lab = prompts_from_mask(m, n_pos=4, n_neg=6)
            pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": f - cs,
                                 "points": pts, "point_labels": lab, "obj_id": 101})
            got[f] = m
            direction = "forward" if f == cs else "backward" if f == ce - 1 else "both"
            for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                    "propagation_direction": direction, "start_frame_index": f - cs}):
                fi = cs + int(resp["frame_index"]); o = resp["outputs"]
                for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
                    if int(oid) == 101 and fi != f:
                        got[fi] = np.asarray(mm) > 0
        pred.handle_request({"type": "close_session", "session_id": sid})
        for i in range(cs, ce):
            dst = OUT / f"{i:05d}.png"
            if dst.exists() and not args.force and i < cs + args.overlap:
                continue
            m = got.get(i)
            cv2.imwrite(str(dst), paste(m, i, track) * 255 if m is not None else np.zeros((1078, 1232), np.uint8))
        print(f"[head] chunk {cs}-{ce - 1}: seed {seed[0] if seed else None}, got {len(got)}, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("--text", default="hair")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-detect", action="store_true", help="skip the text detector, seed from the rough mask")
    a = ap.parse_args()
    prep(a) if a.cmd == "prep" else run(a)


if __name__ == "__main__":
    main()

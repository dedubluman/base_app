#!/usr/bin/env python3
"""SAM 3.1 segmentation of the freediver and its gear, keyframes + tracking.

Stage A  keyframes   SAM 3.1 detector (text prompts) on a sparse set of frames:
                     person + hair / snorkel / flipper / watch / shorts.
                     The entry frame of the freediver is found by scanning
                     backwards from a frame where the diver is known to be in.
Stage B  tracking    between consecutive keyframes SAM 3.1's multiplex tracker
                     propagates every detected part forward from the left
                     keyframe and backward from the right keyframe (two short
                     sessions, so drift is bounded by the keyframe spacing).
                     The two passes are blended with linear weights, giving a
                     soft mask that is exact on keyframes.

Everything is resumable: re-running skips finished keyframes / segments.

Outputs (under WORK):
    kf/kf_meta.json              detections per keyframe
    kf/<frame>/<part>_<k>.png    detector masks (uint8 0/255)
    raw/<part>/<frame>.png       blended soft masks (uint8 0..255)
    raw/seg_<a>_<b>.done         segment markers
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.sam_util import *  # noqa
from diver_masks_bwd import prompts_from_mask

PARTS = ["person", "hair", "snorkel", "flipper", "watch", "shorts"]
PERSON_FALLBACK = ["diver", "swimmer"]
KF = WORK / "kf"
RAW = WORK / "raw"
LAST = 293


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def detect(pred, sid, text):
    r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": text})
    o = r["outputs"]
    masks = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
    probs = [float(x) for x in o.get("out_probs", [])] or [1.0] * len(masks)
    return masks, probs


def detect_frame(pred, f, parts, meta):
    """Run the text prompts on frame f (one detector call per prompt)."""
    t0 = time.time()
    sid = one_frame_session(pred, f)
    d = KF / f"{f:05d}"
    d.mkdir(parents=True, exist_ok=True)
    found = {}
    order = list(parts)
    for name in order:
        texts = [name] + (PERSON_FALLBACK if name == "person" else [])
        for text in texts:
            masks, probs = detect(pred, sid, text)
            keep = []
            for m, p in zip(masks, probs):
                if m.sum() < (1500 if name == "person" else 40) or p < 0.4:
                    continue
                keep.append((m, p))
            if name == "person" and keep:           # single best instance
                keep = [max(keep, key=lambda t: t[1])]
            if keep:
                break
        entries = []
        for k, (m, p) in enumerate(keep):
            fn = f"{name}_{k}.png"
            cv2.imwrite(str(d / fn), m.astype(np.uint8) * 255)
            entries.append({"file": fn, "prob": round(p, 3), "area": int(m.sum()), "text": text})
        found[name] = entries
    pred.handle_request({"type": "close_session", "session_id": sid})
    meta[str(f)] = found
    (KF / "kf_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[kf] frame {f}: " + ", ".join(f"{k}:{len(v)}" for k, v in found.items()) + f"  ({time.time()-t0:.0f}s)")
    return found


def load_kf_masks(meta, f):
    out = {}
    for name, entries in meta[str(f)].items():
        out[name] = [cv2.imread(str(KF / f"{f:05d}" / e["file"]), 0) > 127 for e in entries]
    return out


def track(pred, ka, kb, seeds, direction):
    """Propagate seed masks inside frames ka..kb. seeds: {(part, k): mask}.
    Returns {(part,k): {frame: bool mask}}."""
    cdir = WORK / "sam_chunk"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True)
    for i in range(ka, kb + 1):
        (cdir / f"{i-ka:05d}.jpg").symlink_to(SAM_FRAMES / f"{i:05d}.jpg")
    sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
    seed_local = 0 if direction == "forward" else kb - ka
    # a text prompt on the seed frame makes the wrapper process and keep that frame
    pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local, "text": "person"})
    oid = {}
    for n, (key, m) in enumerate(seeds.items()):
        oid[key] = 100 + n
        pts, lab = prompts_from_mask(m, n_pos=4 if key[0] != "person" else 8, n_neg=4 if key[0] != "person" else 8)
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local,
                             "points": pts, "point_labels": lab, "obj_id": oid[key]})
    got = {key: {} for key in seeds}
    inv = {v: k for k, v in oid.items()}
    for resp in pred.handle_stream_request({
            "type": "propagate_in_video", "session_id": sid,
            "propagation_direction": direction, "start_frame_index": seed_local}):
        fi = ka + int(resp["frame_index"])
        o = resp["outputs"]
        for i_, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
            if int(i_) in inv:
                got[inv[int(i_)]][fi] = np.asarray(mm) > 0
    pred.handle_request({"type": "close_session", "session_id": sid})
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--entry-from", type=int, default=154, help="frame known to contain the freediver")
    ap.add_argument("--stage", default="AB")
    ap.add_argument("--max-segments", type=int, default=999)
    a = ap.parse_args()

    KF.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    write_sam_frames()
    t0 = time.time()
    pred, on_gpu = build_predictor(a.threads)
    log(f"predictor ready in {time.time()-t0:.0f}s (gpu={on_gpu}, threads={a.threads})")
    meta_f = KF / "kf_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}

    # ---- entry frame ------------------------------------------------------
    entry_f = WORK / "entry_frame.json"
    if entry_f.exists():
        entry = json.loads(entry_f.read_text())["entry"]
    else:
        entry, miss, f = a.entry_from, 0, a.entry_from
        while f > 100 and miss < 2:
            f -= 2
            if str(f) not in meta:
                detect_frame(pred, f, ["person"], meta)
            ok = bool(meta[str(f)].get("person"))
            if ok:
                entry, miss = f, 0
            else:
                miss += 1
        entry_f.write_text(json.dumps({"entry": entry}))
    log(f"freediver enters at frame {entry}")

    # ---- keyframes --------------------------------------------------------
    kfs = list(range(entry, 201, 8))
    kfs += list(range(kfs[-1] + 12, LAST, 12)) + [LAST]
    kfs = sorted(set(kfs))
    log(f"keyframes ({len(kfs)}): {kfs}")
    if "A" in a.stage:
        for f in kfs:
            have = meta.get(str(f), {})
            if all(p in have for p in PARTS):
                continue
            detect_frame(pred, f, PARTS, meta)
    # a keyframe is usable only if the person was found
    kfs = [f for f in kfs if meta.get(str(f), {}).get("person")]
    log(f"usable keyframes ({len(kfs)}): {kfs}")
    (WORK / "keyframes.json").write_text(json.dumps(kfs))

    # ---- tracking ---------------------------------------------------------
    if "B" not in a.stage:
        return
    for part in PARTS:
        (RAW / part).mkdir(parents=True, exist_ok=True)
    nseg = 0
    for ka, kb in zip(kfs[:-1], kfs[1:]):
        if (RAW / f"seg_{ka}_{kb}.done").exists():
            continue
        if nseg >= a.max_segments:
            break
        t0 = time.time()
        A, B = load_kf_masks(meta, ka), load_kf_masks(meta, kb)
        seedsA = {(p, k): m for p, ms in A.items() for k, m in enumerate(ms)}
        seedsB = {(p, k): m for p, ms in B.items() for k, m in enumerate(ms)}
        fwd = track(pred, ka, kb, seedsA, "forward") if seedsA else {}
        t1 = time.time()
        bwd = track(pred, ka, kb, seedsB, "backward") if seedsB else {}
        n = kb - ka
        H, W = next(iter(seedsA.values())).shape
        for part in PARTS:
            # frames ka..kb ; keyframes are exact detector masks
            for i in range(ka, kb + 1):
                w = (i - ka) / n
                if i == ka:
                    acc = np.zeros((H, W), np.float32)
                    for m in A.get(part, []):
                        acc = np.maximum(acc, m.astype(np.float32))
                elif i == kb:
                    acc = np.zeros((H, W), np.float32)
                    for m in B.get(part, []):
                        acc = np.maximum(acc, m.astype(np.float32))
                else:
                    af = np.zeros((H, W), np.float32)
                    ab = np.zeros((H, W), np.float32)
                    for (p, k), fr in fwd.items():
                        if p == part and i in fr:
                            af = np.maximum(af, fr[i].astype(np.float32))
                    for (p, k), fr in bwd.items():
                        if p == part and i in fr:
                            ab = np.maximum(ab, fr[i].astype(np.float32))
                    hasA = any(p == part for p, _ in seedsA)
                    hasB = any(p == part for p, _ in seedsB)
                    if hasA and hasB:
                        acc = (1 - w) * af + w * ab
                    elif hasA:                       # only the left keyframe saw it
                        acc = af if w <= 0.5 else np.zeros((H, W), np.float32)
                    elif hasB:
                        acc = ab if w >= 0.5 else np.zeros((H, W), np.float32)
                    else:
                        acc = np.zeros((H, W), np.float32)
                cv2.imwrite(str(RAW / part / f"{i:05d}.png"), np.clip(acc * 255 + 0.5, 0, 255).astype(np.uint8))
        (RAW / f"seg_{ka}_{kb}.done").write_text("ok")
        nseg += 1
        log(f"[seg] {ka}-{kb}: fwd {t1-t0:.0f}s, bwd {time.time()-t1:.0f}s, objs A={len(seedsA)} B={len(seedsB)}")
    log("DONE")


if __name__ == "__main__":
    main()

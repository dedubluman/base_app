#!/usr/bin/env python3
"""Corrective SAM 3.1 pass after the keyframe/tracker run.

A. person re-detection on frames flagged by find_suspects.py (+- 2 neighbours):
   the detector is independent per frame, so it cannot drift or drop an arm the
   way the tracker did in the fast selfie motion.  The detector mask replaces
   the tracked one (the tracked one is kept in raw/person_tracked/).
B. dive-mask lens: on the opening close-up (frames 148-152) the lens is lit by
   reflections, so it is not "dark" and the luminance rule cannot find it, and
   no text prompt does either.  On frame SEED (153) the lens IS clearly dark:
   the dark-gear blob there seeds SAM's tracker (points derived from the blob),
   which follows it backward through the reflective frames.
"""
import json, shutil, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.sam_util import *  # noqa
from uwskin.skin import skin_from_parts, ell
from diver_masks_bwd import prompts_from_mask

RAW = WORK / "raw"
PARTS = ["person", "hair", "snorkel", "flipper", "watch", "shorts"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rd_soft(sub, i, shape):
    m = cv2.imread(str(RAW / sub / f"{i:05d}.png"), 0)
    return np.zeros(shape, np.float32) if m is None else m.astype(np.float32) / 255


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "AB"
    pred, _ = build_predictor(4)
    H, W = 1078, 1232
    kfs = set(json.loads((WORK / "keyframes.json").read_text()))
    if "A" in mode or "D" in mode or "F" in mode:
        if "F" in mode:      # explicit frames:  sam_fix.py F 152,153
            fix = [int(v) for v in sys.argv[2].split(",")]
            (RAW / "person_tracked").mkdir(exist_ok=True)
        elif "D" in mode:      # every tracked-phase frame that has not been re-detected yet
            (RAW / "person_tracked").mkdir(exist_ok=True)
            fix = [f for f in range(148, 197) if f not in kfs and not (RAW / "person_tracked" / f"{f:05d}.png").exists()]
        else:
            sus = json.loads((WORK / "suspects.json").read_text())["suspects"]
            fix = sorted({j for t in sus for j in range(t - 2, t + 3) if 148 <= j <= 293 and j not in kfs})
        log(f"[A] re-detecting person on {len(fix)} frames: {fix}")
        (RAW / "person_tracked").mkdir(exist_ok=True)
        for f in fix:
            sid = one_frame_session(pred, f)
            best = None
            for text in ("person", "diver", "swimmer"):
                r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": text})
                o = r["outputs"]
                ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
                pr = [float(x) for x in o.get("out_probs", [])] or [1.0] * len(ms)
                cand = [(p, m) for m, p in zip(ms, pr) if m.sum() >= 1500 and p >= 0.4]
                if cand:
                    best = max(cand, key=lambda t: t[0]); break
            pred.handle_request({"type": "close_session", "session_id": sid})
            tracked = rd_soft("person", f, (H, W))
            if best is None:
                log(f"[A] frame {f}: no detection, tracked mask kept"); continue
            p, m = best
            inter = float(((tracked >= 0.5) & m).sum()); uni = float(((tracked >= 0.5) | m).sum())
            iou = inter / uni if uni else 0.0
            if iou < 0.25 and p < 0.6 and tracked.sum() > 0:    # low-confidence AND contradicting: keep tracked
                log(f"[A] frame {f}: detection (prob {p:.2f}) disagrees with tracked mask (IoU {iou:.2f}); kept tracked"); continue
            if not (RAW / "person_tracked" / f"{f:05d}.png").exists():
                shutil.copy(RAW / "person" / f"{f:05d}.png", RAW / "person_tracked" / f"{f:05d}.png")
            cv2.imwrite(str(RAW / "person" / f"{f:05d}.png"), m.astype(np.uint8) * 255)
            log(f"[A] frame {f}: detector person replaces tracked (prob {p:.2f}, IoU with tracked {iou:.2f}, area {int(m.sum())} vs {int((tracked>=0.5).sum())})")

    if "C" in mode:
        # dense detector keyframes (person + shorts) every 4th frame of the swim-away phase
        dense = [f for f in range(200, 294, 4) if f not in kfs]
        meta_f = WORK / "kf" / "dense_meta.json"
        dmeta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        log(f"[C] dense detection on {len(dense)} frames: {dense}")
        for f in dense:
            if str(f) in dmeta:
                continue
            sid = one_frame_session(pred, f)
            d = WORK / "kf" / "dense" / f"{f:05d}"; d.mkdir(parents=True, exist_ok=True)
            found = {}
            for name in ("person", "shorts"):
                texts = [name] + (["diver", "swimmer"] if name == "person" else [])
                keep = []
                for text in texts:
                    r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": text})
                    o = r["outputs"]
                    ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
                    pr = [float(x) for x in o.get("out_probs", [])] or [1.0] * len(ms)
                    keep = [(p, m) for m, p in zip(ms, pr) if m.sum() >= (1500 if name == "person" else 40) and p >= 0.4]
                    if keep: break
                if name == "person" and keep:
                    keep = [max(keep, key=lambda t: t[0])]
                ents = []
                for k, (p, m) in enumerate(keep):
                    cv2.imwrite(str(d / f"{name}_{k}.png"), m.astype(np.uint8) * 255)
                    ents.append({"file": f"{name}_{k}.png", "prob": round(p, 3), "area": int(m.sum())})
                found[name] = ents
            pred.handle_request({"type": "close_session", "session_id": sid})
            dmeta[str(f)] = found
            meta_f.write_text(json.dumps(dmeta, indent=1))
            log(f"[C] frame {f}: " + ", ".join(f"{k}:{len(v)}" for k, v in found.items()))
    if "B" in mode:
        SEED, FIRST = 153, 148
        rgb = cv2.cvtColor(cv2.imread(str(frame_path(SEED))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        parts = {n: rd_soft(n, SEED, (H, W)) for n in PARTS}
        skin, dbg = skin_from_parts(rgb, parts)
        gear = dbg["gear"].astype(np.uint8)
        hair = parts["hair"] >= 0.5
        ys, xs = np.nonzero(hair)
        hw = xs.max() - xs.min()
        # lens blob = largest dark-gear component that sits just below the hair
        nl, lb, st, cen = cv2.connectedComponentsWithStats(gear, connectivity=8)
        cand = [(st[i, cv2.CC_STAT_AREA], i) for i in range(1, nl)
                if abs(cen[i][0] - (xs.min() + xs.max()) / 2) < 0.6 * hw and 0 < cen[i][1] - ys.max() < 1.0 * hw and st[i, cv2.CC_STAT_AREA] > 800]
        if not cand:
            log("[B] no lens blob found at the seed frame"); return
        _, bi = max(cand)
        blob = lb == bi
        blob = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_CLOSE, ell(8)) > 0
        log(f"[B] lens blob at frame {SEED}: area {int(blob.sum())}, centroid {np.round(cen[bi]).tolist()}, hair width {hw}")
        cdir = WORK / "sam_chunk_lens"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
        for i in range(FIRST, SEED + 1):
            (cdir / f"{i-FIRST:05d}.jpg").symlink_to(SAM_FRAMES / f"{i:05d}.jpg")
        sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        seed_local = SEED - FIRST
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local, "text": "person"})
        pts, lab = prompts_from_mask(blob, n_pos=8, n_neg=8)
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local, "points": pts, "point_labels": lab, "obj_id": 200})
        got = {}
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "backward", "start_frame_index": seed_local}):
            fi = FIRST + int(resp["frame_index"]); o = resp["outputs"]
            for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
                if int(oid) == 200:
                    got[fi] = np.asarray(mm) > 0
        pred.handle_request({"type": "close_session", "session_id": sid})
        (RAW / "lens").mkdir(exist_ok=True)
        for fi, m in sorted(got.items()):
            cv2.imwrite(str(RAW / "lens" / f"{fi:05d}.png"), m.astype(np.uint8) * 255)
            log(f"[B] lens frame {fi}: area {int(m.sum())}")
    if "H" in mode:
        # second hop: seed from an already-good lens mask and track a few more frames backward
        SEED, FIRST = int(sys.argv[2]), int(sys.argv[3])
        blob = cv2.imread(str(RAW / "lens" / f"{SEED:05d}.png"), 0) > 127
        cdir = WORK / "sam_chunk_lens2"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
        for i in range(FIRST, SEED + 1):
            (cdir / f"{i-FIRST:05d}.jpg").symlink_to(SAM_FRAMES / f"{i:05d}.jpg")
        sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        seed_local = SEED - FIRST
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local, "text": "person"})
        pts, lab = prompts_from_mask(blob, n_pos=10, n_neg=8)
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local, "points": pts, "point_labels": lab, "obj_id": 200})
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "backward", "start_frame_index": seed_local}):
            fi = FIRST + int(resp["frame_index"]); o = resp["outputs"]
            for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
                if int(oid) == 200 and fi < SEED:
                    m = np.asarray(mm) > 0
                    cv2.imwrite(str(RAW / "lens" / f"{fi:05d}.png"), m.astype(np.uint8) * 255)
                    log(f"[H] lens frame {fi}: area {int(m.sum())} (seed {int(blob.sum())})")
        pred.handle_request({"type": "close_session", "session_id": sid})
    log("DONE")


if __name__ == "__main__":
    main()

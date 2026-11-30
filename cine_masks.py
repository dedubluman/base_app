#!/usr/bin/env python3
"""Anchor-and-track SAM 3.1 segmentation of the snorkeller and their gear.

Detector passes are expensive on CPU, tracker passes are cheap, so:

  anchors : SAM 3.1 detector, one text prompt per class, on anchor frames.
            Every candidate is kept (masks/<stem>/cand/<frame>/...) and the
            chosen instance per class is written to masks/<stem>/anchor/<cls>/.
  track   : between consecutive anchors a..b the SAM 3.1 tracker follows every
            class forward from a and backward from b. The two predictions are
            stored separately (fwd/, bwd/) so cine_fuse.py can blend them and
            use their disagreement as a quality signal.

    python cine_masks.py anchors --frames 0,24,48,...
    python cine_masks.py track   [--pairs 0-24,24-48]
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

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from diver_masks_bwd import prompts_from_mask  # noqa: E402
import cine_seeds as SEEDS  # noqa: E402
from shades.config import Masking  # noqa: E402
from shades.masking import _build_predictor, extract_jpeg_frames  # noqa: E402

STEM = "dive"
CACHE = REPO / ".cache"
MROOT = REPO / "masks" / f"{STEM}_cine"
FRAMES = CACHE / f"sam_frames_{STEM}"

# class -> text prompts tried on every anchor (all candidates are kept).
# Override per run with --texts "body=person;stick=pole|selfie stick;..."
TEXT = {
    "body": ["person"],
    "shorts": ["shorts"],
    "fins": ["flipper"],
}
# SAM 3.1's text detector returns nothing for these on this footage (tested at
# thresholds down to 0.05), so they are decoded by the interactive tracker from
# colour-derived clicks (cine_seeds.py). There is deliberately NO separate mask
# for the diving mask / snorkel (user instruction): they stay inside "body".
# Hair is not tracked either (it lies inside body); it is derived from colour.
CLICK = ["stick"]
ALL = ["body", "shorts", "stick", "fins"]
PROB_THRESH = 0.05   # keep weak candidates too; the choice is made later, per class
OBJ = {c: 10 + i for i, c in enumerate(["body", "shorts", "stick", "gear", "hair", "fins"])}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build():
    pred, _ = _build_predictor(Masking(parts={}, max_num_objects=8, detector_batch=2), REPO, CACHE)

    def _keep_tracked(inference_state, frame_idx, refined_obj_id_to_mask=None):
        o = dict(inference_state["cached_frame_outputs"].get(frame_idx, {}))
        o.update(refined_obj_id_to_mask or {})
        return o

    # tracker-only frames have no detector cache entry; keep their masks
    pred.model._build_sam2_output = _keep_tracked
    return pred


def ensure_frames():
    if not (FRAMES / "00000.jpg").exists():
        extract_jpeg_frames(REPO / "inputs/dive.mov", FRAMES, 2)
    return len(list(FRAMES.glob("*.jpg")))


def link_session_dir(name: str, frames: list[int]) -> Path:
    d = CACHE / f"sam_chunk_{name}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for k, f in enumerate(frames):
        (d / f"{k:05d}.jpg").symlink_to(FRAMES / f"{f:05d}.jpg")
    return d


def write_mask(path: Path, m: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), m.astype(np.uint8) * 255)


def read_mask(path: Path):
    m = cv2.imread(str(path), 0)
    return None if m is None else m > 127


def pick_anchor(f: int, cls: str):
    """Chosen detector instance for a text class on anchor f (None if absent).
    body: the largest 'person'; shorts / fins: the best-probability instance that
    lies on the body (>=60% inside the dilated body mask)."""
    info = json.loads((MROOT / "cand" / f"{f:05d}" / f"{cls}.json").read_text()) \
        if (MROOT / "cand" / f"{f:05d}" / f"{cls}.json").exists() else []
    body = read_mask(MROOT / "cand" / f"{f:05d}" / "body" / "person_0.png")
    best, score = None, 0.0
    for c in info:
        m = read_mask(MROOT / "cand" / f"{f:05d}" / cls / f"{c['tag']}.png")
        if m is None:
            continue
        if cls != "body" and body is not None:
            near = cv2.dilate(body.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
            if (m & near).sum() < 0.6 * m.sum():
                continue
        sc = (c["prob"] or 0.0) * (c["area"] if cls == "body" else 1.0)
        if sc > score:
            best, score = m, sc
    return best


def click_seeds(f: int, masks: dict):
    """Colour-derived click seeds (pos, neg) for the click classes on frame f."""
    img = frame_rgb(f)
    body = masks.get("body")
    out = {}
    if body is None or body.sum() < 1500:
        return out
    st, sp, sn = SEEDS.stick_seed(img, body)
    if sp:
        out["stick"] = (sp, sn)
    return out


def frame_rgb(f: int) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(FRAMES / f"{f:05d}.jpg")), cv2.COLOR_BGR2RGB)


def add_clicks(pred, sid, local_idx, obj_id, pos, neg, W, H, clear_old=True):
    import torch
    pts = [[x / W, y / H] for x, y in pos] + [[x / W, y / H] for x, y in neg]
    lab = [1] * len(pos) + [0] * len(neg)
    r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": local_idx,
                             "points": torch.tensor(pts, dtype=torch.float32),
                             "point_labels": torch.tensor(lab, dtype=torch.int32), "obj_id": obj_id,
                             "clear_old_points": clear_old})
    o = r["outputs"]
    for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
        if int(oid) == obj_id:
            return np.asarray(mm) > 0
    return None


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def _fix_clicks(err: np.ndarray, k: int = 2, min_area: int = 40):
    """Up to k points, each at the deepest pixel of one of the largest blobs of an
    error region (false negatives -> positive clicks, false positives -> negative)."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(err.astype(np.uint8), connectivity=8)
    order = [i for i in np.argsort(-st[1:, 4]) + 1 if st[i, 4] >= min_area][:k]
    out = []
    for i in order:
        d = cv2.distanceTransform((lbl == i).astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        out.append((float(x), float(y)))
    return out


def exclusive_targets(f: int):
    """Mutually exclusive seed regions on anchor f (body without shorts/fins/stick,
    shorts, fins) plus the stick's click seeds. Overlapping seeds would lose pixels
    to the tracker's non-overlap constraint."""
    body = pick_anchor(f, "body")
    shorts = pick_anchor(f, "shorts")
    fins = pick_anchor(f, "fins")
    t = {}
    if body is None:
        return t, {}
    body_x = body.copy()
    for m in (shorts, fins):
        if m is not None:
            body_x &= ~m
    clicks = click_seeds(f, {"body": body})
    t["body"] = body_x
    if shorts is not None:
        t["shorts"] = shorts
    if fins is not None and fins.sum() >= 60:
        t["fins"] = fins
    return t, clicks


def seed_session(pred, sid, local_idx, f, W, H, rounds=6):
    """Seed every class on frame f of an open session. Returns the decoded masks
    (after corrective-click refinement toward the detector masks), the targets and
    the per-class IoU achieved."""
    # a text prompt makes the wrapper keep and process the seed frame
    pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": local_idx, "text": "person"})
    targets, clicks = exclusive_targets(f)
    dec, iou = {}, {}
    for cls, m in targets.items():
        if m.sum() < 30:
            continue
        n_pos = 14 if m.sum() > 20000 else 8 if m.sum() > 4000 else 3
        pts, lab = prompts_from_mask(m, n_pos=n_pos, n_neg=max(4, n_pos // 2))
        pos = [(x * W, y * H) for (x, y), l in zip(pts, lab) if l == 1]
        neg = [(x * W, y * H) for (x, y), l in zip(pts, lab) if l == 0]
        d = add_clicks(pred, sid, local_idx, OBJ[cls], pos, neg, W, H)
        for _ in range(rounds):          # corrective clicks toward the detector mask
            if d is None or _iou(d, m) > 0.96:
                break
            cp, cn = _fix_clicks(m & ~d), _fix_clicks(d & ~m)
            if not cp and not cn:
                break
            nd = add_clicks(pred, sid, local_idx, OBJ[cls], cp, cn, W, H, clear_old=False)
            d = nd if nd is not None else d
        dec[cls] = d
        iou[cls] = None if d is None else round(_iou(d, m), 3)
    for cls, (pos, neg) in clicks.items():
        if cls in CLICK:
            dec[cls] = add_clicks(pred, sid, local_idx, OBJ[cls], pos, neg, W, H)
    return dec, targets, iou


# ----------------------------------------------------------------- anchors
def cmd_anchors(a):
    if a.texts:
        TEXT.clear()
        for part in a.texts.split(";"):
            cls, txt = part.split("=", 1)
            TEXT[cls.strip()] = [t.strip() for t in txt.split("|")]
    pred = build()
    n = ensure_frames()
    frames = [int(x) for x in a.frames.split(",")]
    for f in frames:
        if all((MROOT / "cand" / f"{f:05d}" / f"{c}.json").exists() for c in TEXT) and not a.force:
            log(f"anchor {f}: cached")
            continue
        t0 = time.time()
        d = link_session_dir("cine_anchor", [f])
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        for cls, texts in TEXT.items():
            info = []
            for text in texts:
                r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0,
                                         "text": text, "output_prob_thresh": PROB_THRESH})["outputs"]
                probs = list(r.get("out_probs", [])) or [None] * len(r["out_binary_masks"])
                for k, (mm, p) in enumerate(zip(r["out_binary_masks"], probs)):
                    m = np.asarray(mm) > 0
                    if m.sum() < 30:
                        continue
                    tag = f"{text.replace(' ', '_')}_{k}"
                    write_mask(MROOT / "cand" / f"{f:05d}" / cls / f"{tag}.png", m)
                    ys, xs = np.nonzero(m)
                    info.append({"text": text, "k": k, "tag": tag, "prob": None if p is None else float(p),
                                 "area": int(m.sum()), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
            (MROOT / "cand" / f"{f:05d}").mkdir(parents=True, exist_ok=True)
            (MROOT / "cand" / f"{f:05d}" / f"{cls}.json").write_text(json.dumps(info))
            log(f"  anchor {f} {cls}: {[(i['tag'], round(i['prob'] or 0, 2), i['area']) for i in info]}")
        pred.handle_request({"type": "close_session", "session_id": sid})
        log(f"anchor {f} done in {time.time() - t0:.0f}s")


def cmd_decode(a):
    pred = build()
    ensure_frames()
    for f in [int(x) for x in a.frames.split(",")]:
        t0 = time.time()
        d = link_session_dir("cine_decode", [f])
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        H, W = frame_rgb(f).shape[:2]
        dec, targets, iou = seed_session(pred, sid, 0, f, W, H)
        pred.handle_request({"type": "close_session", "session_id": sid})
        log(f"seed IoU vs detector masks: {iou}")
        for cls, m in dec.items():
            if m is not None:
                write_mask(MROOT / "decode" / f"{f:05d}" / f"{cls}.png", m)
        log(f"decode {f}: " + ", ".join(f"{c}={0 if m is None else int(m.sum())}" for c, m in dec.items())
            + f" ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------- keyframes
def save_cand(f: int, cls: str, text: str, r: dict):
    probs = list(r.get("out_probs", [])) or [None] * len(r["out_binary_masks"])
    info = []
    for k, (mm, p) in enumerate(zip(r["out_binary_masks"], probs)):
        m = np.asarray(mm) > 0
        if m.sum() < 30:
            continue
        tag = f"{text.replace(' ', '_')}_{k}"
        write_mask(MROOT / "cand" / f"{f:05d}" / cls / f"{tag}.png", m)
        ys, xs = np.nonzero(m)
        info.append({"text": text, "k": k, "tag": tag, "prob": None if p is None else float(p),
                     "area": int(m.sum()), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    (MROOT / "cand" / f"{f:05d}").mkdir(parents=True, exist_ok=True)
    (MROOT / "cand" / f"{f:05d}" / f"{cls}.json").write_text(json.dumps(info))
    return info


def cmd_keyframes(a):
    """SAM 3.1 detector keyframes: person + shorts (+ flipper on --fins frames) from text
    prompts, and the stick decoded by SAM 3.1's interactive head from colour clicks."""
    pred = build()
    ensure_frames()
    frames = [int(x) for x in a.frames.split(",")]
    fins_at = {int(x) for x in a.fins.split(",")} if a.fins else set()
    H, W = frame_rgb(0).shape[:2]
    for f in frames:
        cdir = MROOT / "cand" / f"{f:05d}"
        have = (cdir / "body.json").exists() and (cdir / "shorts.json").exists()
        need_fins = f in fins_at and not (cdir / "fins.json").exists()
        need_stick = not (MROOT / "stick" / f"{f:05d}.png").exists()
        if have and not need_fins and not need_stick and not a.force:
            continue
        t0 = time.time()
        d = link_session_dir("cine_kf", [f])
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]

        def detect(text):
            return pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": text,
                                        "output_prob_thresh": PROB_THRESH})["outputs"]
        r = detect("person")
        if not have or a.force:
            save_cand(f, "body", "person", r)
            save_cand(f, "shorts", "shorts", detect("shorts"))
        if need_fins:
            save_cand(f, "fins", "flipper", detect("flipper"))
        if need_stick:
            body = pick_anchor(f, "body")
            st = None
            if body is not None and body.sum() > 1500:
                pos_neg = click_seeds(f, {"body": body}).get("stick")
                if pos_neg:
                    st = add_clicks(pred, sid, 0, OBJ["stick"], pos_neg[0], pos_neg[1], W, H)
            write_mask(MROOT / "stick" / f"{f:05d}.png", st if st is not None else np.zeros((H, W), bool))
        pred.handle_request({"type": "close_session", "session_id": sid})
        log(f"keyframe {f} done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------- track
STEP = 2          # SAM tracks every STEP-th frame; odd frames are flow-interpolated later


def anchor_frames() -> list[int]:
    d = MROOT / "cand"
    return sorted(int(p.name) for p in d.glob("*") if p.name.isdigit() and (p / "body.json").exists())


def cmd_track(a):
    pred = build()
    ensure_frames()
    anchors = [f for f in anchor_frames() if f % STEP == 0]
    pairs = list(zip(anchors[:-1], anchors[1:]))
    if a.pairs:
        want = {tuple(map(int, p.split("-"))) for p in a.pairs.split(",")}
        pairs = [p for p in pairs if p in want]
    for (s, e) in pairs:
        for direction in ("fwd", "bwd"):
            tag = MROOT / "track_done" / f"{direction}_{s:05d}_{e:05d}"
            if tag.exists() and not a.force:
                log(f"pair {s}-{e} {direction}: cached")
                continue
            t0 = time.time()
            seed = s if direction == "fwd" else e
            frames = list(range(s, e + 1, STEP))
            d = link_session_dir(f"cine_track_{direction}", frames)
            sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
            H, W = frame_rgb(seed).shape[:2]
            local_seed = frames.index(seed)
            dec, targets, iou = seed_session(pred, sid, local_seed, seed, W, H)
            t_seed = time.time() - t0
            got = {c: {} for c in dec}
            for resp in pred.handle_stream_request({
                    "type": "propagate_in_video", "session_id": sid,
                    "propagation_direction": "forward" if direction == "fwd" else "backward",
                    "start_frame_index": local_seed}):
                fi = frames[int(resp["frame_index"])]
                o = resp["outputs"]
                for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
                    for cls in dec:
                        if int(oid) == OBJ[cls]:
                            got[cls][fi] = np.asarray(mm) > 0
            pred.handle_request({"type": "close_session", "session_id": sid})
            for cls in dec:
                for fi in frames:
                    m = got[cls].get(fi)
                    if m is None:
                        m = dec[cls] if (fi == seed and dec[cls] is not None) else np.zeros((H, W), bool)
                    write_mask(MROOT / "trk" / f"{s:05d}_{e:05d}" / direction / cls / f"{fi:05d}.png", m)
            tag.parent.mkdir(parents=True, exist_ok=True)
            tag.write_text(json.dumps({"seconds": time.time() - t0, "seed_iou": iou}))
            log(f"pair {s}-{e} {direction}: {len(frames)} keyframes, seed IoU {iou}, "
                f"seed {t_seed:.0f}s, total {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("anchors"); pa.add_argument("--frames", required=True); pa.add_argument("--force", action="store_true")
    pa.add_argument("--texts", default="", help='e.g. "stick=pole|selfie stick;gear=snorkel"')
    pd = sub.add_parser("decode"); pd.add_argument("--frames", required=True)
    pk = sub.add_parser("keyframes"); pk.add_argument("--frames", required=True); pk.add_argument("--fins", default="")
    pk.add_argument("--force", action="store_true")
    pt = sub.add_parser("track"); pt.add_argument("--pairs", default="")
    pt.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"anchors": cmd_anchors, "track": cmd_track, "decode": cmd_decode, "keyframes": cmd_keyframes}[a.cmd](a)


if __name__ == "__main__":
    main()

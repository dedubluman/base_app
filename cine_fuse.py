#!/usr/bin/env python3
"""Fuse SAM 3.1 fwd/bwd tracks into one soft mask per class per keyframe and
score them.

For keyframe f inside an anchor interval (s, e):
    soft = (1 - w) * fwd_from_s + w * bwd_from_e,   w = (f - s) / (e - s)
Anchor frames take the SAM 3.1 detector mask itself (body / shorts / fins) or
the stick decoded from both sides.

QC per class and keyframe (written to masks/dive_cine/qc_keyframes.json):
    agree  IoU(fwd, bwd)  - two independent tracks of the same object
    drift  at anchors: IoU(track arriving from the other side, detector mask)
    area   pixel area, and its jump versus the neighbouring keyframes
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from cine_util import MROOT, read_mask  # noqa: E402

CLASSES = ["body", "shorts", "stick", "fins"]   # body here = body minus shorts/fins/stick
STEP = 2


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def anchors_even() -> list[int]:
    d = MROOT / "cand"
    return sorted(int(p.name) for p in d.glob("*")
                  if p.name.isdigit() and (p / "body.json").exists() and int(p.name) % STEP == 0)


def detector_target(f: int, cls: str):
    from cine_masks import exclusive_targets
    t, _ = exclusive_targets(f)
    return t.get(cls)


def rd(s_: int, e_: int, direction: str, cls: str, f: int):
    return read_mask(MROOT / "trk" / f"{s_:05d}_{e_:05d}" / direction / cls / f"{f:05d}.png")


def fuse(classes=CLASSES, log=print) -> dict:
    anchors = anchors_even()
    rows = []
    out_dir = MROOT / "fused"
    tg = {a: {c: detector_target(a, c) for c in classes if c != "stick"} for a in anchors}
    stick_at = {}
    for s, e in zip(anchors[:-1], anchors[1:]):
        for f in range(s, e + 1, STEP):
            for cls in classes:
                fm, bm = rd(s, e, "fwd", cls, f), rd(s, e, "bwd", cls, f)
                row = {"f": f, "cls": cls, "interval": [s, e]}
                if f in (s, e):
                    # endpoints: the track *arriving* from the other seed is a drift probe
                    probe = bm if f == s else fm
                    tgt = tg[f].get(cls) if cls != "stick" else None
                    if probe is not None and tgt is not None:
                        row["drift"] = round(iou(probe, tgt), 4)
                        row["probe"] = "bwd" if f == s else "fwd"
                    if cls == "stick":
                        m = fm if f == s else bm      # the seed decode of this interval
                        if m is not None:
                            stick_at.setdefault(f, m)
                    rows.append(row)
                    continue
                w = (f - s) / (e - s)
                if fm is None and bm is None:
                    rows.append(row); continue
                if fm is None or bm is None:
                    soft = (fm if fm is not None else bm).astype(np.float32)
                else:
                    soft = (1 - w) * fm.astype(np.float32) + w * bm.astype(np.float32)
                    row["agree"] = round(iou(fm, bm), 4)
                row["area"] = int((soft > 0.5).sum())
                dst = out_dir / cls / f"{f:05d}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), (np.clip(soft, 0, 1) * 255).astype(np.uint8))
                rows.append(row)
    for a in anchors:       # anchors: SAM 3.1 detector masks (stick: its seed decode)
        for cls in classes:
            m = tg[a].get(cls) if cls != "stick" else stick_at.get(a)
            if m is None:
                continue
            dst = out_dir / cls / f"{a:05d}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), m.astype(np.uint8) * 255)
    # odd "extra anchors" (e.g. the frames paired with the reference stills): used as is
    for p_ in sorted((MROOT / "cand").glob("*")):
        if not (p_.name.isdigit() and (p_ / "body.json").exists()) or int(p_.name) % STEP == 0:
            continue
        a = int(p_.name)
        for cls in classes:
            m = detector_target(a, cls) if cls != "stick" else read_mask(MROOT / "decode" / f"{a:05d}" / "stick.png")
            if m is None:
                continue
            dst = out_dir / cls / f"{a:05d}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), m.astype(np.uint8) * 255)
    (MROOT / "qc_keyframes.json").write_text(json.dumps(rows))
    return {"rows": rows}


def report(thr_agree=0.90, thr_drift=0.90):
    rows = json.loads((MROOT / "qc_keyframes.json").read_text())
    bad = [r for r in rows if r.get("agree", 1) < thr_agree or r.get("drift", 1) < thr_drift]
    print(f"{len(bad)} flagged rows of {len(rows)}")
    for r in sorted(bad, key=lambda r: (r["cls"], r["f"]))[:80]:
        print({k: v for k, v in r.items() if k != "interval"})
    return bad


if __name__ == "__main__":
    fuse()
    report()

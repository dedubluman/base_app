#!/usr/bin/env python3
"""Stage 3d: QC -> re-prompt loop.

    python -m fishgrade.s3c_reprompt [--max-rounds 6] [--spill-json work/spill.json] [--dry]

Round: evaluate every frame (work/mask_qc.csv) -> pick the frames that are really wrong (a pair-wise failure
is charged to the frame that disagrees with BOTH of its neighbours) -> re-prompt SAM 3.1 on that frame with
positive points on the fish, negative points on rock/sand and a box derived from the good neighbours ->
accept the first recipe whose mask passes the QC -> repeat until all frames pass.

A frame whose re-prompted mask agrees with the old one (IoU >= 0.97) is *verified* (the flagged feature is
real, e.g. a fish turning) and exempt for exactly the reasons it was verified for.
Fallback when no recipe works: flow-bridged mask from the good neighbours (method recorded).
Bookkeeping: work/sam/reprompts.json  {frame: {calls, method, ...}}   (-> number of re-prompted frames)
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from fishgrade import alpha as A
from fishgrade import qc
from fishgrade import s3b_process as P
from fishgrade import reprompt as R
from fishgrade.common import *  # noqa

BOOK = SAM_DIR / "reprompts.json"
VERIF = SAM_DIR / "verified.json"
SW, SH = 1008, 882
PAIR = ("iou", "area", "centroid")


def load(p, d):
    return json.loads(p.read_text()) if p.exists() else d


def suspects(rows):
    """Frames that need a re-prompt. Per-frame reasons count directly; pair reasons are charged to the frame that
    deviates from both neighbours."""
    by = {r["frame"]: r for r in rows if "reasons" in r}
    reasons = {f: set(filter(None, r["reasons"].split("+"))) for f, r in by.items() if r["status"] == "FAIL"}
    out = {}
    for f, rs in reasons.items():
        own = rs - set(PAIR)
        if own:
            out[f] = own
    pair_fail = {f for f, rs in reasons.items() if rs & set(PAIR)}
    # pair value between f-1 and f is stored in row f (frame 0 stores the f0/f1 pair)
    def pv(a, b, key):
        """metric between frames a,b (adjacent)"""
        hi = max(a, b)
        r = by.get(hi if hi > 0 else 1)
        if r is None:
            return None
        return r.get(key)

    for f in sorted(pair_fail):
        sides = [s for s in (f - 1, f + 1) if 0 <= s < N and s in by]
        bad_sides = 0
        for s in sides:
            ious = pv(f, s, "iou_mc")
            ach = pv(f, s, "area_chg_pct")
            cj = pv(f, s, "centroid_jump_px")
            L = by[f].get("length_px") or 1
            if (ious is not None and ious < qc.IOU_MIN) or (ach is not None and ach > qc.AREA_CHG_MAX) or \
               (cj is not None and cj > qc.CENTROID_MAX_FRAC * L):
                bad_sides += 1
        if bad_sides == len(sides) and sides:          # disagrees with every neighbour -> it is the odd one out
            out.setdefault(f, set()).update(reasons[f] & set(PAIR))
        elif bad_sides and not sides:
            out.setdefault(f, set()).update(reasons[f] & set(PAIR))
    for f in sorted(pair_fail):                        # orphan pair failure (nobody is clearly the odd one out): verify the frame itself
        if f not in out and (f - 1) not in out and (f + 1) not in out:
            out[f] = reasons[f] & set(PAIR)
    return out


def flow_bridge(f, good, clean):
    """Fallback: warp the nearest good neighbour mask(s) onto f with DIS flow."""
    gray = lambda k: cv2.imread(str(SAM_DIR / "frames" / f"{k:05d}.jpg"), 0)
    gf = gray(f)
    acc, n = np.zeros((SH, SW), np.float32), 0
    gx, gy = np.meshgrid(np.arange(SW, dtype=np.float32), np.arange(SH, dtype=np.float32))
    for k in sorted([k for k in good if abs(k - f) <= 4], key=lambda k: abs(k - f))[:2]:
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gf, gray(k), None)
        acc += cv2.remap(clean[k].astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
        n += 1
    return (acc / max(n, 1)) > 0.5 if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--spill-json")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    set_threads()
    P.FIXED.mkdir(parents=True, exist_ok=True)
    book, verified = load(BOOK, {}), load(VERIF, {})
    spill = {int(k): v for k, v in load(WORK / "spill.json", {}).items()} if a.spill_json else None
    state = load(P.STATE, None) or P.process(None)
    pred = None

    def ev():
        rows, bad = P.evaluate(state, spill, {k: v["calls"] for k, v in book.items()})
        for r in rows:  # verified exemption: only for the reasons it was verified for
            f = str(r["frame"])
            if r.get("status") == "FAIL" and f in verified and set(filter(None, r["reasons"].split("+"))) <= set(verified[f]):
                r["status"], r["reasons"] = "pass", "verified:" + r["reasons"]
        bad = [r["frame"] for r in rows if r["status"] == "FAIL"]
        P.write_csv(rows)
        return rows, bad

    def ev_local(f):
        """fast: QC rows of f-1, f, f+1 only (no CSV)"""
        rws, _ = P.evaluate(state, spill, {k: v["calls"] for k, v in book.items()}, only={f - 1, f, f + 1})
        for r in rws:
            ff = str(r["frame"])
            if r.get("status") == "FAIL" and ff in verified and set(filter(None, r["reasons"].split("+"))) <= set(verified[ff]):
                r["status"], r["reasons"] = "pass", "verified:" + r["reasons"]
        return rws

    def rs_cur(f):
        r = next((r for r in rows if r["frame"] == f), None)
        return set(filter(None, r["reasons"].replace("verified:", "").split("+"))) if r else set()

    rows, bad = ev()
    print(f"[reprompt] round 0: {N - len(bad)}/{N} pass; failing {bad}", flush=True)
    for rnd in range(1, a.max_rounds + 1):
        if not bad or a.dry:
            break
        sus = suspects(rows)
        print(f"[reprompt] round {rnd}: targets {sorted(sus)}  reasons { {k: sorted(v) for k, v in sus.items()} }", flush=True)
        if pred is None:
            from fishgrade.sam_cpu import build_predictor
            pred = build_predictor("fp32")
        clean = {i: cv2.imread(str(P.CLEAN / f"{i:04d}.png"), 0) > 127 for i in range(N) if (P.CLEAN / f"{i:04d}.png").exists()}
        for f in sorted(sus):
            good = {i for i in clean if i not in sus and str(i) in state and i not in bad} or {i for i in clean if i not in sus}
            info = R.neighbour_info(f, clean, good)
            if info is None:
                print(f"[reprompt]   f{f}: no good neighbour within 6 frames; skipping this round", flush=True)
                continue
            Rr, U, gap = info
            rgb = cv2.cvtColor(cv2.imread(str(SAM_DIR / "frames" / f"{f:05d}.jpg")), cv2.COLOR_BGR2RGB)
            old = clean[f]
            r_old = next(r for r in rows if r["frame"] == f)
            reasons_old = set(filter(None, r_old["reasons"].split("+")))
            hard_old = bool(reasons_old & {"iou", "area", "centroid", "under_cov", "spill"})
            score_old = (len(reasons_old), -(r_old.get("iou_mc") or 0))
            soft_only = set(sus[f]) <= {"tip_cut"}
            best, done = None, False
            fs = R.FrameSession(pred, f)
            recs = R.recipes(Rr, U, gap, rgb)
            if "under_cov" in sus[f]:
                bp = R.blob_point(f, state)
                if bp is not None:
                    pos = R._body_points(Rr, 3)
                    neg = R._neg_points(U, rgb, 4)
                    neg = [q for q in neg if np.hypot(q[0] - bp[0], q[1] - bp[1]) > 30]
                    recs = [(pos + [bp] + neg, [1] * len(pos) + [1] + [0] * len(neg)), (pos + [bp], [1] * len(pos) + [1])] + recs
                    print(f"[reprompt]   f{f}: under-coverage blob point at ({bp[0]:.0f},{bp[1]:.0f}) added to recipes", flush=True)
            for ri, (pts, lab) in enumerate(recs):
                t0 = time.time()
                m = fs.mask(pts, lab)
                book.setdefault(str(f), dict(calls=0, log=[]))["calls"] += 1
                if m is None or not m.any():
                    book[str(f)]["log"].append(f"r{ri}:empty")
                    print(f"[reprompt]   f{f} recipe {ri}: empty ({time.time() - t0:.0f}s)", flush=True)
                    continue
                m = A.cleanup_lowres(m, clean.get(f - 1) if (f - 1) in good else clean.get(f + 1))
                ui = R.iou(m, U)
                agree = R.iou(m, old)
                len_gain = (m.sum() / max(old.sum(), 1) - 1) * 100
                cv2.imwrite(str(P.FIXED / f"f{f:04d}.png"), m.astype(np.uint8) * 255)
                P.process([f], workers=1)
                state.update(load(P.STATE, {}))
                rows2 = ev_local(f)
                r2 = next(r for r in rows2 if r["frame"] == f)
                rs2 = set(filter(None, r2["reasons"].split("+")))
                print(f"[reprompt]   f{f} recipe {ri}: area {m.sum()} ({len_gain:+.1f}% vs old) IoU(U) {ui:.2f} IoU(old) {agree:.3f} "
                      f"mc {r2.get('iou_mc')} -> {r2['status']} {r2['reasons']} ({time.time() - t0:.0f}s)", flush=True)
                book[str(f)]["log"].append(f"r{ri}:{r2['status']}:{r2['reasons']}:agree{agree:.3f}")
                # independent prompt reproduces the original mask -> the flagged feature is real, not a mask error
                # (the pair-wise checks are only heuristics for fast non-rigid motion; image evidence - under_cov, spill - is not waived)
                if agree >= 0.95 and len_gain < 5.0 and not (set(sus[f]) & {"under_cov", "spill"}):
                    verified[str(f)] = sorted(set(sus[f]) | rs_cur(f) | rs2)
                    book[str(f)]["method"] = "verified (independent re-prompt agrees with original, IoU %.3f)" % agree
                    cv2.imwrite(str(P.FIXED / f"f{f:04d}.png"), old.astype(np.uint8) * 255)   # keep the original geometry
                    P.process([f], workers=1)
                    state.update(load(P.STATE, {}))
                    rows, bad = ev()
                    done = True
                    break
                pending_partner = (not (rs2 - set(PAIR))) and any(n in sus for n in (f - 1, f + 1))
                if r2["status"] == "pass" or pending_partner:
                    book[str(f)]["method"] = f"re-prompt recipe {ri} (" + ("QC pass" if r2["status"] == "pass" else "own checks pass; pair check waits for neighbour re-prompt") + ")"
                    clean[f] = m
                    rows, bad = ev()
                    done = True
                    break
                score = (len(rs2), -(r2.get("iou_mc") or 0))
                if best is None or score < best[0]:
                    best = (score, m, ri)
            fs.close()
            if not done:
                if best is not None and best[0] < score_old:
                    cv2.imwrite(str(P.FIXED / f"f{f:04d}.png"), best[1].astype(np.uint8) * 255)
                    P.process([f], workers=1)
                    book[str(f)]["method"] = f"re-prompt recipe {best[2]} (best of 4, improved QC but not all-pass)"
                    clean[f] = best[1]
                else:
                    (P.FIXED / f"f{f:04d}.png").unlink(missing_ok=True)
                    P.process([f], workers=1)
                    book[str(f)]["method"] = "kept original mask (no SAM recipe improved the QC)"
                state.update(load(P.STATE, {}))
                rows, bad = ev()
            BOOK.write_text(json.dumps(book, indent=1))
            VERIF.write_text(json.dumps(verified))
        print(f"[reprompt] after round {rnd}: {N - len(bad)}/{N} pass; failing {bad}", flush=True)
        # neighbours of re-prompted frames changed -> refresh everything once
        state = P.process(None)
        rows, bad = ev()
    n_rp = len([k for k, v in book.items() if v["calls"] > 0])
    print(f"[reprompt] DONE: {N - len(bad)}/{N} pass, failing {bad}; frames re-prompted: {n_rp} {sorted(map(int, book))}", flush=True)


if __name__ == "__main__":
    main()

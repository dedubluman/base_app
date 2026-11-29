#!/usr/bin/env python3
"""Pick, per anchor frame, the SAM 3.1 detection that is the real object, and write the
curated seed masks (CUR/{frame}_{obj}.png). Selection rules are geometric sanity checks
against the person mask (containment, area range, shape) -- a detection that fails them
is dropped (the tracker later carries that object from the neighbouring anchor)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *
from uwc.seg_anchors import load_anchor
from uwc.seg_track import CUR, OBJS

COL = {"person": (0, 255, 255), "hair": (255, 255, 0), "snorkel": (0, 0, 255), "shorts": (0, 255, 0),
       "watch": (255, 255, 255), "mask": (255, 0, 255), "stick": (0, 128, 255)}


def dil(m, k):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def contain(m, region):
    return float((m & region).sum() / max(1, m.sum()))


def best(insts, probs, ok):
    c = [(p, m) for m, p in zip(insts, probs) if ok(m)]
    return max(c, key=lambda t: (t[0], t[1].sum()))[1] if c else None


def curate(f, log):
    out = {}
    pe, pp = load_anchor(f, "person")
    person = best(pe, pp, lambda m: m.sum() > 2500)
    if person is None:
        log.append(f"{f}: NO person"); return out
    out["person"] = person
    pdil = dil(person, 41)
    h, w = person.shape
    ins, pr = load_anchor(f, "hair")
    m = best(ins, pr, lambda m: contain(m, pdil) > 0.75 and 300 < m.sum() < 30000)
    if m is not None: out["hair"] = m & pdil
    ins, pr = load_anchor(f, "snorkel")
    m = best(ins, pr, lambda m: contain(m, dil(person, 121)) > 0.6 and 150 < m.sum() < 20000)
    if m is not None: out["snorkel"] = m
    ins, pr = load_anchor(f, "shorts")
    m = best(ins, pr, lambda m: contain(m, pdil) > 0.8 and 300 < m.sum() < 25000)
    if m is not None: out["shorts"] = m & pdil
    ins, pr = load_anchor(f, "watch")
    m = best(ins, pr, lambda m: contain(m, pdil) > 0.5 and 60 < m.sum() < 4000)
    if m is not None: out["watch"] = m
    ins, pr = load_anchor(f, "mask")
    m = best(ins, pr, lambda m: contain(m, pdil) > 0.7 and 800 < m.sum() < 16000)
    if m is not None: out["mask"] = m & pdil
    ins, pr = load_anchor(f, "stick")
    ys = lambda m: np.nonzero(m.any(1))[0]
    m = best(ins, pr, lambda m: m.sum() > 6000 and ys(m).max() >= h - 3)
    if m is not None: out["stick"] = m
    log.append(f"{f}: kept {[k for k in OBJS if k in out]}  missing {[k for k in OBJS if k not in out]}")
    return out


def overlay(f, objs, scale=0.4):
    img = cv2.imread(str(FRAMES / f"{f:05d}.png"))
    o = img.copy()
    for n in OBJS:
        if n in objs:
            o[objs[n]] = (0.5 * o[objs[n]] + 0.5 * np.array(COL[n])).astype(np.uint8)
    for n in OBJS:
        if n in objs:
            cnt, _ = cv2.findContours(objs[n].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(o, cnt, -1, COL[n], 2)
    o = cv2.resize(o, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.putText(o, str(f), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return o


def sheet(frames, path, cols=4, scale=0.4):
    tiles = [overlay(f, {n: (cv2.imread(str(CUR / f"{f:05d}_{n}.png"), 0) > 127) for n in OBJS
                         if (CUR / f"{f:05d}_{n}.png").exists()}, scale) for f in frames]
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--sheet", default=None)
    a = ap.parse_args()
    CUR.mkdir(parents=True, exist_ok=True)
    log = []
    for f in a.frames:
        # never overwrite hand-fixed or carried masks
        objs = curate(f, log)
        for n, m in objs.items():
            p = CUR / f"{f:05d}_{n}.png"
            if not (CUR / f"{f:05d}_{n}.locked").exists():
                cv2.imwrite(str(p), m.astype(np.uint8) * 255)
    print("\n".join(log))
    if a.sheet:
        sheet(a.frames, a.sheet)


if __name__ == "__main__":
    main()

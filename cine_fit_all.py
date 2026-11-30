#!/usr/bin/env python3
"""Fit the reference grade (global look + per-class corrections) and
cross-validate it on the two (original, graded) pairs.

    python cine_fit_all.py [--pairs A,B] [--save work/grade_model]

Pair A = source frame 133 / IMG_2279, pair B = source frame 237 / IMG_2278.
Masks come from the SAM 3.1 pipeline (cine_final.finalize_frame) at those frames.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import cine_fit  # noqa: E402
import cine_grade as G  # noqa: E402
from cine_final import finalize_frame  # noqa: E402
from cine_pairs import PAIR_FRAME, load_pair  # noqa: E402

CLASSES = ["skin", "dark", "shorts", "stick", "fins"]


def erode(m, r):
    return cv2.erode(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def pair_data(k: str):
    o, r, f = load_pair(k)
    x = o.astype(np.float32) / 255
    ref = r.astype(np.float32) / 255
    al = finalize_frame(PAIR_FRAME[k])
    return x, ref, al


def class_pixels(x, al, key):
    """Hard class regions for fitting (eroded so edges and misregistration stay out)."""
    bx = np.clip(al["body"] - al["shorts"], 0, 1)        # body alpha includes the shorts
    w = {"skin": bx * key, "dark": bx * (1 - key),
         "shorts": al["shorts"], "stick": al["stick"], "fins": al["fins"]}
    er = {"skin": 3, "dark": 3, "shorts": 3, "stick": 3, "fins": 2}
    return {c: erode(w[c] > 0.9, er[c]) for c in w}


def de_mean(a, b):
    a = cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return deltaE_ciede2000(rgb2lab(np.clip(a, 0, 1)), rgb2lab(np.clip(b, 0, 1)))


def glow_exclusion(shape):
    h, w = shape
    m = np.zeros((h, w), bool)
    m[:int(.40 * h), int(.18 * w):int(.82 * w)] = True     # glow painted on reference A only
    return m


def fit_model(train: list[str], data, lam=0.05, log=print) -> G.Grade:
    pairs = []
    for k in train:
        x, ref, _ = data[k]
        pairs.append((x, ref, glow_exclusion(x.shape[:2]) if k == "A" else None))
    base = cine_fit.fit(pairs, log=log)
    gr = G.Grade(base, {})
    pools = {c: ([], []) for c in CLASSES}
    for k in train:
        x, ref, al = data[k]
        y0 = gr.global_look(x)
        key = gr.skin_key(x)
        regions = class_pixels(x, al, key)
        yb, rb = cv2.GaussianBlur(y0, (0, 0), 2), cv2.GaussianBlur(ref, (0, 0), 2)
        for c, m in regions.items():
            if m.sum() > 200:
                pools[c][0].append(yb[m]); pools[c][1].append(rb[m])
    for c, (xs, ys) in pools.items():
        if xs:
            gr.corr[c] = G.fit_affine(np.concatenate(xs), np.concatenate(ys), lam)
    return gr


def evaluate(gr: G.Grade, k: str, data, tag: str, log=print):
    x, ref, al = data[k]
    y0 = gr.global_look(x)
    y = gr.secondaries(x, y0, al)
    key = gr.skin_key(x)
    regions = class_pixels(x, al, key)
    d0, d1 = de_mean(y0, ref), de_mean(y, ref)
    s = f"  {tag} pair {k}: whole frame dE {d0.mean():.2f} -> {d1.mean():.2f} |"
    for c, m in regions.items():
        ms = cv2.resize(m.astype(np.uint8), (d0.shape[1], d0.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if ms.sum() > 50:
            s += f" {c} {d0[ms].mean():.1f}->{d1[ms].mean():.1f}"
    log(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="A,B")
    ap.add_argument("--save", default="")
    ap.add_argument("--lam", type=float, default=0.05)
    a = ap.parse_args()
    ks = a.pairs.split(",")
    data = {k: pair_data(k) for k in ks}
    if len(ks) == 2:
        for tr, te in (("A", "B"), ("B", "A")):
            gr = fit_model([tr], data, a.lam, log=lambda *_: None)
            print(f"train {tr} -> test {te}")
            evaluate(gr, te, data, "held-out")
    gr = fit_model(ks, data, a.lam, log=lambda *_: None)
    print("train on all pairs")
    for k in ks:
        evaluate(gr, k, data, "in-sample")
    for c, v in gr.corr.items():
        print(c, "A=", np.round(v.A, 2).tolist(), "t=", np.round(v.t, 3).tolist())
    if a.save:
        gr.save(Path(a.save))
        print("saved", a.save)


if __name__ == "__main__":
    main()

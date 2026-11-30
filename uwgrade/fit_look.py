#!/usr/bin/env python3
"""Fit a global colour transform raw->graded from the reference still pairs.

Pairs: work/ref/raw_{A,B}.jpg (ungraded video frames 261 and 0) vs graded_{A,B}.jpg.
Model: ridge regression on a cubic polynomial of RGB (20 terms) fitted on
heavily blurred pixels (so the grader's local clarity / texture does not
pollute the *colour* mapping). Saves coefficients + a 33^3 .cube.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

REF = Path("work/ref")

def feats(x):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    one = np.ones_like(r)
    return np.stack([one, r, g, b, r*r, g*g, b*b, r*g, g*b, r*b,
                     r**3, g**3, b**3, r*r*g, r*r*b, g*g*r, g*g*b, b*b*r, b*b*g, r*g*b], 1)

def load_pair(k, size=(270, 480), blur=2.0):
    out = []
    for n in (f"raw_{k}", f"graded_{k}"):
        im = cv2.imread(str(REF / f"{n}.jpg"))
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        im = cv2.GaussianBlur(im, (0, 0), blur)
        out.append(im[..., ::-1].reshape(-1, 3).astype(np.float64) / 255)
    return out

def fit(pairs, lam=1e-3):
    X = np.concatenate([feats(p[0]) for p in pairs]); Y = np.concatenate([p[1] for p in pairs])
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ Y)

def apply(W, x):
    return np.clip(feats(x.reshape(-1, 3).astype(np.float64)) @ W, 0, 1).reshape(x.shape)

if __name__ == "__main__":
    P = {k: load_pair(k) for k in "AB"}
    for tr, te in (("A", "B"), ("B", "A")):
        W = fit([P[tr]])
        err = np.abs(apply(W, P[te][0]) - P[te][1]).mean(0)
        print(f"fit {tr} -> test {te}: mean abs err RGB {err.round(4)}")
    W = fit(list(P.values()))
    for k in "AB":
        print("joint in-sample", k, np.abs(apply(W, P[k][0]) - P[k][1]).mean(0).round(4))
    np.save("uwgrade/look_poly.npy", W)

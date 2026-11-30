#!/usr/bin/env python3
"""Fit the three scene looks (B = backlit surface, A = seabed, C = overhead) to the three
reference images, separately for water/background, diver skin and diver gear, and bake
each into a 33^3 LUT (work/looks.npz). Masks come from the SAM 3.1 anchor masks.

    python -m uwc.fit_looks
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import FRAMES, WORK
from uwc.colormodel import *
from uwc.seg_track import CUR

U = Path("/root/.claude/uploads/d6437d5a-f7b6-5791-88da-bad48d6cea22")
PAIRS = {"B": (0, U / "392a8722-image.png"), "A": (113, U / "c99bfe28-image.png"),
         "C": (296, U / "1e91a9a1-image.png")}
GEAR = ["snorkel", "shorts", "watch", "mask", "stick"]   # hair is its own class


def cur(f, n):
    p = CUR / f"{f:05d}_{n}.png"
    return (cv2.imread(str(p), 0) > 127) if p.exists() else None


def er(m, k):
    return cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def dl(m, k):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


FIN = WORK / "masks_final"


def fin(f, n):
    p = FIN / n / f"{f:05d}.png"
    return (cv2.imread(str(p), 0) > 127) if p.exists() else None


def class_masks(f, shape):
    """Class masks of a pair frame from the final (validated) SAM 3.1 masks."""
    z = np.zeros(shape, bool)
    skin = fin(f, "skin"); skin = z if skin is None else skin
    hair = fin(f, "hair"); hair = z if hair is None else hair
    gear = z.copy()
    for n in GEAR:
        m = fin(f, n)
        if m is not None:
            gear |= m
    water = ~dl(skin | hair | gear, 21)
    return {"skin": er(skin, 9), "gear": er(gear, 3), "hair": er(hair, 5), "water": water}


def load_pair(k):
    f, ref = PAIRS[k]
    A = cv2.imread(str(FRAMES / f"{f:05d}.png"))
    B = cv2.imread(str(ref))
    B = cv2.resize(B, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA)
    W = np.load(WORK / f"ref_affine_{f}.npy")
    B = cv2.warpAffine(B, W, (A.shape[1], A.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REPLICATE)
    return A, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n", type=int, default=50000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rng = np.random.RandomState(0)
    data = {c: {} for c in ("water", "skin", "gear", "hair")}
    ev = {c: {} for c in data}
    stats = {}
    for k in PAIRS:
        A, B = load_pair(k)
        sig = 3.0
        Ab = cv2.GaussianBlur(A, (0, 0), sig); Bb = cv2.GaussianBlur(B, (0, 0), sig)
        Ag = cv2.GaussianBlur(A, (0, 0), 1.2); Bg = cv2.GaussianBlur(B, (0, 0), 1.2)
        cm = class_masks(PAIRS[k][0], A.shape[:2])
        edge = np.ones(A.shape[:2], bool); edge[:30] = edge[-30:] = False; edge[:, :30] = edge[:, -30:] = False
        for c, m in cm.items():
            m = m & edge
            ys, xs = np.nonzero(m)
            stats[f"{k}.{c}"] = int(len(ys))
            if len(ys) < 300:
                continue
            sel = rng.choice(len(ys), min(a.n, len(ys)), replace=False)
            sa, sb = (Ag, Bg) if c != "water" else (Ab, Bb)
            x = torch.from_numpy(sa[ys[sel], xs[sel]][:, ::-1].copy() / 255.).float()
            y = torch.from_numpy(sb[ys[sel], xs[sel]][:, ::-1].copy() / 255.).float()
            data[c][k] = (x, y, torch.ones(len(x)))
            ev[c][k] = (x[:15000], y[:15000])
    print("pixel counts:", stats, flush=True)
    luts, report = {}, {}
    for c in ("water", "skin", "gear", "hair"):
        if not data[c]:
            continue
        t = time.time()
        print(f"== fitting {c}: looks {list(data[c])}", flush=True)
        maps, shared = fit_hier(data[c], steps=a.steps, resid=(c == "water"),
                                lam_tie={"water": 0.02, "skin": 0.05, "gear": 0.05, "hair": 0.05}[c])
        for k in data[c]:
            m0 = eval_de(Map(False), *ev[c][k])
            m1 = eval_de(maps[k], *ev[c][k])
            report[f"{k}.{c}"] = {"raw_vs_ref_dE": round(m0[0], 2), "fit_dE_mean": round(m1[0], 2),
                                  "fit_dE_median": round(m1[1], 2), "fit_dE_p90": round(m1[2], 2)}
            print(f"  {k}.{c}: raw->ref ΔE {m0[0]:.1f}   fitted ΔE mean {m1[0]:.2f} median {m1[1]:.2f} p90 {m1[2]:.2f}", flush=True)
            luts[f"{k}_{c}"] = bake_lut(maps[k], 33)
        luts[f"shared_{c}"] = bake_lut(shared, 33)
        print(f"   ({time.time() - t:.0f}s)", flush=True)
    np.savez_compressed(WORK / "looks.npz", **luts)
    (WORK / "looks_report.json").write_text(json.dumps(report, indent=1))
    print("FIT_DONE", flush=True)


if __name__ == "__main__":
    main()

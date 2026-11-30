#!/usr/bin/env python3
"""Natural-skin correction baked into the skin LUTs.

The fitted skin LUTs reproduce the reference *statistics*, but the reference skin regions average cool
(sunlit golden patches mixed with cyan shadow), which reads grey-green on a diver in motion. The brief asks for
natural warm skin, golden highlights, no cyan/green contamination and natural shadow colour. This adds a
luminance-dependent chroma OFFSET (not a replacement, so skin texture/variation survives):

    (a*, b*) += s * w(L*) * ( target(L*) - mean_chroma_of_this_look(L*) )

target(L*) is a natural warm skin chroma (hue ~62 deg in CIELAB, chroma rising with lightness, a slight extra
golden push above L*~62); w fades the correction out in deep shadow so the shadow colour stays natural/cool.

    python -m uwc.skin_warm            # looks.npz -> looks_final.npz
"""
from __future__ import annotations
import sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import WORK
from uwc.fit_looks import PAIRS, load_pair, class_masks
from uwc.colormodel import apply_lut, srgb_to_lab

S = 0.85                      # correction strength
HUE = np.radians(62.0)        # skin hue angle in CIELAB (a*,b*) plane


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def target_ab(Lc):
    c = 6.0 + 12.0 * smooth((Lc - 25.0) / 35.0)                    # chroma 6 -> 18
    a, b = c * np.cos(HUE), c * np.sin(HUE)
    b = b + 3.0 * smooth((Lc - 60.0) / 15.0)                       # golden highlights
    return a, b


def weight(Lc):
    return smooth((Lc - 8.0) / 20.0)


def lab_to_srgb(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    eps = 216 / 24389
    f = lambda t: np.where(t ** 3 > eps, t ** 3, (116 * t - 16) / (24389 / 27))
    xyz = np.stack([f(fx) * 0.95047, f(fy), f(fz) * 1.08883], -1)
    M = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
    lin = np.clip(xyz @ M.T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-9), 1 / 2.4) - 0.055)


def srgb_to_lab_np(rgb):
    return srgb_to_lab(torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32))).numpy()


def offsets_for_look(lut, k):
    f = PAIRS[k][0]
    A, _ = load_pair(k)
    m = class_masks(f, A.shape[:2])["skin"]
    x = (A[..., ::-1].astype(np.float32) / 255.0)
    y = apply_lut(x, lut)[m]
    lab = srgb_to_lab_np(y)
    edges = np.arange(0, 104, 4.0)
    mid = 0.5 * (edges[:-1] + edges[1:])
    ma, mb, ok = np.zeros(len(mid)), np.zeros(len(mid)), np.zeros(len(mid), bool)
    for i in range(len(mid)):
        s = (lab[:, 0] >= edges[i]) & (lab[:, 0] < edges[i + 1])
        if s.sum() >= 150:
            ma[i], mb[i], ok[i] = lab[s, 1].mean(), lab[s, 2].mean(), True
    # bins without data hold the nearest bin that has data (the offset then extrapolates smoothly)
    idx = np.where(ok)[0]
    for i in range(len(mid)):
        if not ok[i]:
            j = idx[np.argmin(np.abs(idx - i))]
            ma[i], mb[i] = ma[j], mb[j]
    ta, tb = target_ab(mid)
    w = weight(mid)
    da = S * w * (ta - ma); db = S * w * (tb - mb)
    kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2); kern /= kern.sum()
    da = np.convolve(np.pad(da, 3, mode="edge"), kern, mode="valid")
    db = np.convolve(np.pad(db, 3, mode="edge"), kern, mode="valid")
    return mid, da, db, (ma, mb, ok)


def main():
    looks = dict(np.load(WORK / "looks.npz"))
    for k in ("B", "A", "C"):
        lut = looks[f"{k}_skin"]
        mid, da, db, (ma, mb, ok) = offsets_for_look(lut, k)
        lab = srgb_to_lab_np(lut.reshape(-1, 3))
        Lc = lab[:, 0]
        lab[:, 1] += np.interp(Lc, mid, da)
        lab[:, 2] += np.interp(Lc, mid, db)
        # a skin that was already warm must not be pushed to orange: soft-cap the excess over the target
        # chroma (a* +2, b* +3.5); cool deviations (natural shadow colour) are left untouched.
        ta, tb = target_ab(Lc)
        for ch, tgt, cap in ((1, ta, 2.0), (2, tb, 3.5)):
            dev = lab[:, ch] - tgt
            lab[:, ch] = tgt + np.where(dev < 0, dev, cap * np.tanh(dev / cap))
        new = lab_to_srgb(lab).astype(np.float32).reshape(lut.shape)
        looks[f"{k}_skin"] = new
        print(f"{k}: shift at L*=30/45/60/75: da={np.interp([30,45,60,75], mid, da).round(1)}  db={np.interp([30,45,60,75], mid, db).round(1)}")
    np.savez_compressed(WORK / "looks_final.npz", **looks)
    print("SKIN_WARM_DONE")


if __name__ == "__main__":
    main()

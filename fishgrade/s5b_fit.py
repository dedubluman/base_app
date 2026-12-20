#!/usr/bin/env python3
"""Step 5b-5d: align the references to their frames, fit the background LUT + gain map + fish transform,
validate with mean CIEDE2000 (fish / background separately), cross-validate between the two references."""
import json
import sys
import time

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from fishgrade import grade, look
from fishgrade.common import *  # noqa
from fishgrade.s5a_match import lcn

cv2.setNumThreads(4)
RW, RH = 1060, 927
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def sift_affine(ref_gray, frame_gray):
    sift = cv2.SIFT_create(nfeatures=5000)
    cl = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    k1, d1 = sift.detectAndCompute(cl.apply(ref_gray), None)
    k2, d2 = sift.detectAndCompute(cl.apply(frame_gray), None)
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.8 * b.distance]
    A, _ = cv2.estimateAffinePartial2D(np.float32([k1[g.queryIdx].pt for g in good]),
                                       np.float32([k2[g.trainIdx].pt for g in good]), method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return A


def ecc_align(ref_bgr, frame_gray8):
    """Warp the graded reference onto the frame (both at 1060x927). Returns (ref_aligned_rgb_f32, valid, rho)."""
    rg = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    A = sift_affine(rg, frame_gray8)
    Wm = cv2.invertAffineTransform(A).astype(np.float32)           # frame -> ref coordinates
    tmpl, inp = lcn(frame_gray8, 6), lcn(rg, 6)
    rho, Wm = cv2.findTransformECC(tmpl, inp, Wm, cv2.MOTION_AFFINE,
                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 5)
    sh = (RW, RH)
    rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    warped = cv2.warpAffine(rgb, Wm, sh, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones((RH, RW), np.uint8), Wm, sh, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    return warped, valid, float(rho), Wm


def ds(img, w=RW, h=RH):
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def fish_align(frame_ds_rgb, Y, a_ds):
    """The graded ref was captured at an arbitrary instant, so after the global (background) alignment the *fish* is
    still a few px off. Re-align the ref inside the fish zone: fish-masked affine ECC, then a residual DIS flow.
    Returns Yf (RH,RW,3): the ref warped onto the frame's fish; elsewhere identical to Y."""
    g = lambda im: np.clip(im @ LUM * 255, 0, 255).astype(np.uint8)
    fr_l, ref_l = lcn(g(frame_ds_rgb), 4).astype(np.float32), lcn(g(Y), 4).astype(np.float32)
    msk = cv2.dilate((a_ds > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8))
    W0 = np.eye(2, 3, dtype=np.float32)
    try:
        rho, W0 = cv2.findTransformECC(fr_l, ref_l, W0, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 400, 1e-8), msk, 5)
    except cv2.error:
        rho, W0 = 0.0, np.eye(2, 3, dtype=np.float32)
    Y2 = cv2.warpAffine(Y, W0, (RW, RH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    ys, xs = np.nonzero(a_ds > 0.5)
    y0, y1, x0, x1 = max(0, ys.min() - 30), min(RH, ys.max() + 30), max(0, xs.min() - 30), min(RW, xs.max() + 30)
    l2 = lcn(g(Y2), 4)
    to8 = lambda x: np.clip(x[y0:y1, x0:x1] * 40 + 128, 0, 255).astype(np.uint8)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(to8(fr_l), to8(l2), None)
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    Yf = Y2.copy()
    Yf[y0:y1, x0:x1] = cv2.remap(Y2, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Yf, float(rho)


def build_ref(name, cand_frames, P, ctx):
    ref_bgr = cv2.imread(str(REFS[name]))
    best = None
    for f in cand_frames:
        full = load_frame_f32(f)
        gray8 = np.clip(ds(full) @ LUM * 255, 0, 255).astype(np.uint8)
        try:
            warped, valid, rho, Wm = ecc_align(ref_bgr, gray8)
        except cv2.error as e:
            print(f"   [{name}] frame {f}: ECC failed ({e})"); continue
        print(f"   [{name}] frame {f}: ECC correlation rho = {rho:.4f}")
        if best is None or rho > best[0]:
            best = (rho, f, full, warped, valid, Wm)
    rho, f, full, warped, valid, Wm = best
    print(f"   [{name}] -> source frame {f} (rho {rho:.4f})")
    alpha = cv2.imread(str(MASK_DIR / "alpha" / f"{f:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    base = grade.base_correct(full, ctx["A"][f], ctx["T"][f], (0, 0, W, H), P)
    a_ds = ds(alpha)
    Yf, rho_f = fish_align(ds(full), warped, a_ds)
    print(f"   [{name}] fish-local re-alignment: masked-ECC rho {rho_f:.3f}")
    return dict(name=name, frame=f, full=full, base=base, alpha=alpha, X=ds(base), Y=warped, Yf=Yf, valid=valid, a_ds=a_ds, rho=rho)


def masks_for(r):
    a = r["a_ds"]
    fish = (cv2.erode((a > 0.98).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & r["valid"]
    near = cv2.dilate((a > 0.005).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    bg = r["valid"] & ~near
    return bg, fish


def strat_sample(lum, mask, per_bin=30000, bins=24, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask.ravel())
    b = np.minimum((lum.ravel()[idx] * bins * 1.6).astype(int), bins - 1)
    out = []
    for k in range(bins):
        s = idx[b == k]
        if len(s):
            out.append(rng.choice(s, min(per_bin, len(s)), replace=False))
    return np.concatenate(out)


def uv_grid():
    u = ((np.arange(RW) + 0.5) / RW) * 2 - 1
    v = ((np.arange(RH) + 0.5) / RH) * 2 - 1
    U, V = np.meshgrid(u.astype(np.float32), v.astype(np.float32))
    return U, V


def dE(a_rgb, b_rgb):
    return deltaE_ciede2000(rgb2lab(np.clip(a_rgb, 0, 1)), rgb2lab(np.clip(b_rgb, 0, 1)))


def fit_look(refs, lam_s=4.0, deg_gain=4, verbose=True):
    U, V = uv_grid()
    Xs, Ys, Us, Vs, Ws = [], [], [], [], []
    for r in refs:
        bg, _ = masks_for(r)
        idx = strat_sample(r["X"] @ LUM, bg)
        Xs.append(r["X"].reshape(-1, 3)[idx]); Ys.append(r["Y"].reshape(-1, 3)[idx])
        Us.append(U.ravel()[idx]); Vs.append(V.ravel()[idx])
    X, Y, u, v = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Us), np.concatenate(Vs)
    lk = look.Look(); lk.deg_gain = deg_gain
    c = np.zeros(look.gain_feats(0.0, 0.0, deg_gain).shape[-1])
    for it in range(5):
        g = np.exp(look.gain_feats(u, v, deg_gain) @ c)[:, None]
        lk.lut = look.fit_lut(X, np.clip(Y / g, 0, 1), lam_s=lam_s)
        P = look.apply_lut(lk.lut, X)
        c = look.fit_gain(Y @ LUM, P @ LUM, u, v, np.ones(len(u)), deg_gain)
        c[0] = 0.0                                     # gain 1.0 at the frame centre; the LUT carries the level
        if verbose:
            print(f"   gain/LUT iteration {it}: gain range at corners {np.exp(look.gain_feats(np.array([-1,1,-1,1.]), np.array([-1,-1,1,1.]), deg_gain) @ c).round(3)}")
    lk.gain_c = c
    # fish
    Xf, Yf = [], []
    gfull = lambda: np.exp(look.gain_feats(U, V, deg_gain) @ c)[..., None]
    G = gfull()
    for r in refs:
        _, fm = masks_for(r)
        Xf.append(r["X"][fm]); Yf.append(np.clip(r["Yf"][fm] / G[fm], 0, 1))
    lk.fit_fish(np.concatenate(Xf), np.concatenate(Yf))
    return lk


def evaluate(lk, r, tag=""):
    bg, fm = masks_for(r)
    roi = (0, 0, RW, RH)
    U, V = uv_grid()
    G = np.exp(look.gain_feats(U, V, lk.deg_gain) @ lk.gain_c)[..., None]
    bgp = look.apply_lut(lk.lut, r["X"]) * G
    fp = lk.fish(r["X"], r["a_ds"]) * G
    d_bg = dE(bgp[bg], r["Y"][bg]); d_f = dE(fp[fm], r["Yf"][fm])
    # luma-detail retention inside the fish: high-pass energy ratio output/input (tone-curve compensated)
    return float(d_bg.mean()), float(np.median(d_bg)), float(np.percentile(d_bg, 90)), float(d_f.mean()), float(np.median(d_f)), int(bg.sum()), int(fm.sum())


def main():
    t0 = time.time()
    ctx = dict(np.load(WORK / "dehaze_ctx.npz"))
    P = dict(grade.P)
    m = json.loads((WORK / "match.json").read_text())["match"]
    cands = {"rocks": [m["rocks"]["frame"]], "sand": sorted({m["sand"]["frame"], m["sand"]["runner_up"][0][0]})}
    print("[fit] building reference pairs (full-frame step-4 correction + ECC alignment)")
    refs = [build_ref(n, c, P, ctx) for n, c in cands.items()]
    print(f"[fit] pairs ready in {time.time() - t0:.0f}s: " + ", ".join(f"{r['name']}=frame {r['frame']}" for r in refs))
    # cross-validation: fit on one, test on the other
    for a, b in ((0, 1), (1, 0)):
        lk = fit_look([refs[a]])
        res = evaluate(lk, refs[b])
        print(f"[cv ] fit on {refs[a]['name']} -> test on {refs[b]['name']}: bg dE00 mean {res[0]:.2f} (median {res[1]:.2f}), fish mean {res[3]:.2f}")
    lk = fit_look(refs)
    out = {}
    for r in refs:
        res = evaluate(lk, r)
        out[r["name"]] = dict(frame=r["frame"], bg_mean=res[0], bg_median=res[1], bg_p90=res[2], fish_mean=res[3], fish_median=res[4],
                              n_bg=res[5], n_fish=res[6], ecc_rho=r["rho"])
        print(f"[fit] ref_{r['name']:5s} (frame {r['frame']}): background dE00 mean {res[0]:.2f} (median {res[1]:.2f}, p90 {res[2]:.2f}) | "
              f"fish dE00 mean {res[3]:.2f} (median {res[4]:.2f})  [{res[5]} bg px, {res[6]} fish px]")
    lk.save(WORK / "look.npz")
    (WORK / "fit_metrics.json").write_text(json.dumps({"P": P, "metrics": out}, indent=1))
    print(f"[fit] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

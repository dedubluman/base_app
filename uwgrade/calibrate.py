#!/usr/bin/env python3
"""Calibrate the look against the reference pairs (raw frame <-> graded still).

  1. T_bg   : quadratic RGB polynomial on pixels far (>60 px) from the fish
  2. gain   : soft vignette / bottom falloff (log-luma ratio on background)
  3. subject: per-channel gain + gamma, window sigma/strength, found by grid search
              minimising error on the fish + its surroundings
"""
import sys, pickle, itertools
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from grade import Look, ridge, feats
from matte import refine_alpha

REF = Path("work/ref"); PAIRS = {"A": 261, "B": 0}; MASKTAG = {261: "r261", 0: "r0"}
S = (270, 480)

def small(img): return cv2.GaussianBlur(cv2.resize(img, S, interpolation=cv2.INTER_AREA), (0, 0), 1.5)

def load():
    D = {}
    for k, f in PAIRS.items():
        raw = cv2.imread(str(REF / f"raw_{k}.jpg")); gr = cv2.imread(str(REF / f"graded_{k}.jpg"))
        m = cv2.imread(f"masks/clip__fish/{MASKTAG[f]}/obj_1/{f:05d}.png", 0) > 127
        a = refine_alpha(m, raw); a_s = cv2.resize(a, S, interpolation=cv2.INTER_AREA)
        far = cv2.resize(cv2.dilate((a > 0.02).astype(np.uint8), np.ones((61, 61), np.uint8)), S, interpolation=cv2.INTER_NEAREST) == 0
        core = cv2.erode((a_s > 0.95).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        D[k] = dict(r=small(raw)[..., ::-1].astype(np.float32) / 255, g=small(gr)[..., ::-1].astype(np.float32) / 255,
                    a=a_s, far=far, core=core)
    return D

def main():
    D = load()
    Xb = np.concatenate([d["r"][d["far"]] for d in D.values()]).astype(np.float64)
    Yb = np.concatenate([d["g"][d["far"]] for d in D.values()]).astype(np.float64)
    Wbg = ridge(feats(Xb), Yb, 1e-3)
    GT = Look.gain_terms(S[1], S[0]); rows, ys = [], []
    for d in D.values():
        pred = np.clip(feats(d["r"].reshape(-1, 3).astype(np.float64)) @ Wbg, 0, 1).reshape(d["r"].shape)
        lp, lg = pred.mean(-1), d["g"].mean(-1); ok = d["far"] & (lp > .05) & (lg > .03)
        rows.append(GT[ok]); ys.append(np.log(lg[ok] / lp[ok]))
    gain = ridge(np.concatenate(rows), np.concatenate(ys), 1e-2)

    Cs, Ys = [], []
    for d in D.values():
        g = d["g"][d["far"]]; Cs.append(g.max(-1) - g.min(-1)); Ys.append(g.mean(-1))
    Cs, Ys = np.concatenate(Cs), np.concatenate(Ys); bins = np.linspace(0, 0.7, 8); cx, cy = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (Ys >= lo) & (Ys < hi)
        if sel.sum() > 300: cx.append((lo + hi) / 2); cy.append(np.percentile(Cs[sel], 97))
    c1, c0 = np.polyfit(cx, cy, 1); chroma = (float(max(c0, 0.10)), float(c1), float(0.5))
    print("background chroma p97 by luma:", np.round(cy, 3), "-> ceiling c0=%.3f c1=%.3f cap=%.2f" % chroma)
    # cool pixels (red = minimum channel) -> tighter ceiling
    cc, cy2 = [], []
    for d in D.values():
        g = d["g"][d["far"]]; coolpx = g[:, 0] <= g.min(-1) + 1e-6
        Cc, Yc = (g.max(-1) - g.min(-1))[coolpx], g.mean(-1)[coolpx]
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (Yc >= lo) & (Yc < hi)
            if sel.sum() > 200: cc.append((lo + hi) / 2); cy2.append(np.percentile(Cc[sel], 97))
    k1, k0 = np.polyfit(cc, cy2, 1); cool = (float(max(k0, 0.05)), float(max(k1, 0.1)), 0.25)
    print("cool-pixel chroma p97:", np.round(cy2, 3), "-> cool ceiling c0=%.3f c1=%.3f cap=%.2f" % cool)
    best = None
    for sig, stn, gam in itertools.product((40, 60, 85, 115), (0.9, 1.0), (0.9, 1.1, 1.3, 1.5)):
        look = Look(Wbg, np.ones(3), gain, win_sigma=sig, win_strength=stn, clarity=0.0, fg_gamma=gam, chroma=chroma, cool=cool)
        # closed-form per-channel subject gain (ridge to 1) for this (sig, stn, gam)
        num, den = np.zeros(3), np.zeros(3)
        for d in D.values():
            W = look.weight(d["a"]); sel = W > 0.05
            x = np.clip(d["r"][sel], 0, 1) ** gam; w = W[sel][:, None]
            tb = look.tone(d["r"], None)[sel]
            num += (w * x * (d["g"][sel] - (1 - w) * tb)).sum(0); den += (w * w * x * x).sum(0)
        lam = 0.02 * den.mean(); look.fg_gain = (num + lam) / (den + lam)
        err = 0
        for d in D.values():
            o = look.apply(d["r"], d["a"]); near = d["a"] > -1
            dist = cv2.distanceTransform((d["a"] < 0.5).astype(np.uint8), cv2.DIST_L2, 5) * 4
            reg = dist < 250
            err += np.abs(o - d["g"])[reg].mean()
        if best is None or err < best[0]:
            best = (err, sig, stn, gam, look.fg_gain.copy())
    err, sig, stn, gam, fgg = best
    print(f"grid best: window sigma {sig}px strength {stn} subject gamma {gam} gains {fgg.round(3)}  (sum MAE near fish {err:.4f})")
    look = Look(Wbg, fgg, gain, win_sigma=sig, win_strength=stn, clarity=1.0, fg_gamma=gam, chroma=chroma, cool=cool)
    pickle.dump(look, open("uwgrade/look.pkl", "wb"))
    for k, d in D.items():
        o = look.apply(d["r"], d["a"])
        dist = cv2.distanceTransform((d["a"] < .5).astype(np.uint8), cv2.DIST_L2, 5) * 4
        E = np.abs(o - d["g"])
        print(f"pair {k} (frame {PAIRS[k]}) MAE RGB all {E.mean((0, 1)).round(3)} | near fish (<250px) {E[dist < 250].mean(0).round(3)} | far {E[d['far']].mean(0).round(3)}"
              f" | mean luma ours {o.mean():.3f} ref {d['g'].mean():.3f}")

if __name__ == "__main__":
    main()

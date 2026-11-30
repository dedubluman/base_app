#!/usr/bin/env python3
"""Step 2: derive the grade from (ungraded still, graded reference) and preview it.

    python starart_fit.py --src inputs/src_ungraded.jpg --ref inputs/ref_graded.jpg --frame 202
Writes starart/look.json and out/fit_preview.jpg (src | mine | reference).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2, numpy as np
from starart import grade as G
from starart import stabilize as S

REPO = Path(__file__).resolve().parent


def load_mask(d, frame, size):
    p = d / f"{frame:05d}.png"
    m = cv2.imread(str(p), 0) if p.exists() else None
    return None if m is None else cv2.resize(m, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=REPO / "inputs/src_ungraded.jpg")
    ap.add_argument("--ref", type=Path, default=REPO / "inputs/ref_graded.jpg")
    ap.add_argument("--masks", type=Path, default=REPO / "masks/player_export__sa")
    ap.add_argument("--frame", type=int, default=202)
    ap.add_argument("--out", type=Path, default=REPO / "out")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    ref = cv2.cvtColor(cv2.imread(str(a.ref)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    h, w = ref.shape[:2]
    src = cv2.cvtColor(cv2.resize(cv2.imread(str(a.src)), (w, h), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    star = load_mask(a.masks / "starfish", a.frame, (w, h))
    art = load_mask(a.masks / "artifact", a.frame, (w, h))
    if star is None:  # fallback before tracking has reached this frame: colour key
        hsv = cv2.cvtColor((src * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        star = ((hsv[..., 1] > 110) & (hsv[..., 0] < 20)).astype(np.float32)
        print("[fit] starfish matte: colour-key fallback")
    if art is None:
        art = cv2.resize(cv2.imread(str(a.masks / "seeds/artifact_200.png"), 0), (w, h)).astype(np.float32) / 255
        print("[fit] artifact matte: seed fallback (frame 200)")
    star_b, art_b = star > 0.5, art > 0.5
    excl = cv2.dilate((star_b | art_b).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    params = G.fit_global(src, ref, ~excl, star, art)
    print(f"[fit] global fit blurred mean-abs err {params['fit_err_blurred']:.4f}; gain coef {np.round(params['gain_coef'], 3)}")

    # reference stats for the two subjects (Lab) -> printed to tune PARAMS
    lr, ls = G._lab(ref), G._lab(src)
    for nm, m in (("starfish", star_b), ("artifact", art_b)):
        print(f"[ref] {nm}: Lab mean ref {lr[m].mean(0).round(1)} std {lr[m].std(0).round(1)} | src {ls[m].mean(0).round(1)}")
    look = {"global": params, "params": json.loads(json.dumps(G.PARAMS))}
    (REPO / "starart/look.json").write_text(json.dumps(look, indent=1))

    mine = render_still(src, params, star, art, G.PARAMS)
    lm = G._lab(mine)
    for nm, m in (("starfish", star_b), ("artifact", art_b)):
        print(f"[mine] {nm}: Lab mean {lm[m].mean(0).round(1)} std {lm[m].std(0).round(1)}")
    sheet = np.hstack([src, mine, ref])
    cv2.imwrite(str(a.out / "fit_preview.jpg"),
                cv2.cvtColor((sheet * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def render_still(rgb, params, star, art, P):
    w = rgb.shape[1]
    return G.render_frame(rgb, params, S.feather(star, 0.8 * w / 1080), S.feather(art, 0.8 * w / 1080), P)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 7a: hero moment + speed curve + output->source time map (work/timeline.npz).

Hero frame from the mask data: the fish is large, side-on (elongated) and/or turning (axis rotates fast).
Speed: v_base (1.25-1.5x) through the rest, smoothstep ramps (0.4-0.6 s) into v_hero (0.5x, the slowest the
15 fps source allows) around the hero frame and back out. `floor` (per source pair) caps slow-mo where RIFE
produced artifacts (ghost check) - see s7b.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.signal import savgol_filter

from fishgrade import s3b_process as P
from fishgrade.common import *  # noqa

T_SRC = (N - 1) / FPS
V_BASE, V_HERO, RAMP = 1.35, 0.5, 0.5
OUT_FPS = 30
TARGET_LEN = 11.5


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hero_scores():
    state = json.loads(P.STATE.read_text())
    area, elong, ang = [], [], []
    for i in range(N):
        a, _ = P.load_alpha_roi(i, state)
        ys, xs = np.nonzero(a > 0.5)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts[::max(1, len(pts) // 20000)] - c, full_matrices=False)
        t = (pts - c) @ vt[0]
        n = (pts - c) @ vt[1]
        L, Wd = t.max() - t.min(), n.max() - n.min()
        area.append(len(xs)); elong.append(L / max(Wd, 1)); ang.append(np.arctan2(vt[0][1], vt[0][0]))
    area, elong = np.array(area, float), np.array(elong)
    ang = np.unwrap(np.array(ang) * 2) / 2                                   # axis angle mod 180 deg
    turn = np.abs(savgol_filter(np.gradient(ang) * FPS, 9, 2))               # rad/s
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    sm = lambda x: savgol_filter(x, 15, 2)
    score = sm(z(area)) + sm(z(elong)) + 0.7 * sm(z(turn))
    return score, area, elong, turn


def speed_profile(tau, hero_t, a, floor=None):
    up = smoothstep((tau - (hero_t - a - RAMP)) / RAMP)
    dn = 1.0 - smoothstep((tau - (hero_t + a)) / RAMP)
    bump = np.minimum(up, dn)
    v = V_BASE + (V_HERO - V_BASE) * bump
    if floor is not None:
        v = np.maximum(v, floor)
    return v


def build(hero_t, a, floor=None):
    tau = np.linspace(0, T_SRC, 40001)
    v = speed_profile(tau, hero_t, a, floor)
    O = np.concatenate([[0], np.cumsum(0.5 * (1 / v[1:] + 1 / v[:-1]) * np.diff(tau))])
    return tau, v, O


def main(floor_pairs=None):
    score, area, elong, turn = hero_scores()
    hero = int(np.argmax(score[5:-5]) + 5)
    hero_t = hero / FPS
    floor = None
    if floor_pairs:                                                         # {pair index i: min speed}
        tau = np.linspace(0, T_SRC, 40001)
        floor = np.zeros_like(tau)
        for i, vmin in floor_pairs.items():
            floor[(tau >= i / FPS) & (tau <= (i + 1) / FPS)] = vmin
        k = np.ones(601) / 601
        floor = np.convolve(floor, k, "same")
    lo, hi = 0.15, 4.0
    for _ in range(40):
        a = 0.5 * (lo + hi)
        tau, v, O = build(hero_t, a, floor)
        if O[-1] < TARGET_LEN:
            lo = a
        else:
            hi = a
    tau, v, O = build(hero_t, a, floor)
    L = O[-1]
    K = int(np.floor(L * OUT_FPS)) + 1
    t_out = np.arange(K) / OUT_FPS
    tau_k = np.interp(t_out, O, tau)
    s_k = tau_k * FPS
    spd = np.interp(tau_k, tau, v)
    np.savez(WORK / "timeline.npz", s=s_k, t_out=t_out, speed=spd, hero=hero, hold=a, length=L)
    print(f"[time] hero frame {hero} (t={hero_t:.2f}s src; score z-sum {score[hero]:.2f}; area {area[hero]:.0f}px, elongation {elong[hero]:.2f}, "
          f"turn {turn[hero]:.2f} rad/s)")
    print(f"[time] speed {V_BASE}x -> {V_HERO}x (hold +-{a:.2f}s source, ramps {RAMP}s): output {L:.2f}s = {K} frames at {OUT_FPS} fps; "
          f"speed range used {spd.min():.2f}-{spd.max():.2f}x; fractional source positions {np.sum(np.abs(s_k - np.round(s_k)) > 0.02)} of {K}")
    return hero


if __name__ == "__main__":
    main()

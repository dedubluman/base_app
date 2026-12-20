#!/usr/bin/env python3
"""Step 5a: find the source frame of each graded reference and warp the reference onto it.

Structure matching that ignores the grade: CLAHE luminance -> SIFT + ratio test + RANSAC
similarity (per frame), then NCC of local-contrast-normalised luminance between the warped
reference and each stabilized frame. The best-NCC frame wins. As an independent check, the
two un-graded 1920x1680 stills the user supplied are correlated directly with the raw
(un-stabilized) video frames, which must give the same frame indices.

Outputs work/match.json (+ aligned refs are produced later at the reference resolution).
"""
from __future__ import annotations

import json
import subprocess

import cv2
import numpy as np

from fishgrade.common import *  # noqa

cv2.setNumThreads(1)
RW, RH = 1060, 927


def lcn(g, s=12):
    """Local contrast normalisation: removes the grade (gain/gamma/vignette), keeps structure."""
    g = g.astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), s)
    d = g - mu
    sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), s)) + 1e-3 * (g.max() + 1e-6) + 1.0
    return d / sd


def ncc(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def raw_lowres(w=480, h=420):
    cmd = ["ffmpeg", "-v", "error", "-i", str(INPUT), "-an", "-vf", f"scale={w}:{h}:flags=area,format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    buf = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(buf, np.uint8).reshape(-1, h, w)


def main():
    out = {}
    # ---- independent ground truth: the un-graded stills vs the raw video
    raw = raw_lowres()
    stills = {"rocks": WORK / "stills/still_rocks_1920.jpg", "sand": WORK / "stills/still_sand_1920.jpg"}
    truth = {}
    for k, p in stills.items():
        s = cv2.resize(cv2.imread(str(p), 0), (480, 420), interpolation=cv2.INTER_AREA)
        ls = lcn(s)
        sc = np.array([ncc(ls, lcn(f)) for f in raw])
        order = np.argsort(-sc)
        truth[k] = int(order[0])
        print(f"[truth] still_{k}: raw frame {order[0]} (NCC {sc[order[0]]:.4f}); next {order[1]} ({sc[order[1]]:.4f}), {order[2]} ({sc[order[2]]:.4f})")
    out["stills_truth"] = truth

    # ---- spec method: graded ref vs stabilized frames
    sift = cv2.SIFT_create(nfeatures=4000)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    frames = [cv2.resize(cv2.imread(str(SAM_DIR / "frames" / f"{i:05d}.jpg"), 0), (RW, RH), interpolation=cv2.INTER_LINEAR)
              for i in range(N)]
    kd = []
    for f in frames:
        kp, de = sift.detectAndCompute(clahe.apply(f), None)
        kd.append((np.float32([k.pt for k in kp]), de))
    res = {}
    for name, p in REFS.items():
        ref = cv2.imread(str(p), 0)
        assert ref.shape == (RH, RW), ref.shape
        rc = clahe.apply(ref)
        kp, de = sift.detectAndCompute(rc, None)
        rpts = np.float32([k.pt for k in kp])
        rows = []
        for i, (fp, fd) in enumerate(kd):
            if fd is None or de is None or len(fp) < 8:
                rows.append((i, 0, 0.0, None))
                continue
            m = bf.knnMatch(de, fd, k=2)
            good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.8 * b.distance]
            if len(good) < 8:
                rows.append((i, len(good), 0.0, None))
                continue
            src = rpts[[g.queryIdx for g in good]]
            dst = fp[[g.trainIdx for g in good]]
            A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if A is None:
                rows.append((i, len(good), 0.0, None))
                continue
            warped = cv2.warpAffine(ref, A, (RW, RH), flags=cv2.INTER_LINEAR)
            valid = cv2.warpAffine(np.full_like(ref, 255), A, (RW, RH), flags=cv2.INTER_NEAREST) > 0
            valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            s = ncc(lcn(warped), lcn(frames[i]), valid)
            rows.append((i, int(inl.sum()), s, A))
        rows.sort(key=lambda r: -r[2])
        best = rows[0]
        print(f"[match] ref_{name}: frame {best[0]} NCC {best[2]:.4f} inliers {best[1]}; "
              f"runner-ups {[(r[0], round(r[2], 4)) for r in rows[1:4]]}")
        res[name] = {"frame": best[0], "ncc": best[2], "inliers": best[1], "A": best[3].tolist(),
                     "runner_up": [(r[0], r[2]) for r in rows[1:4]]}
        assert best[0] == truth[name], f"structure match ({best[0]}) disagrees with the stills ({truth[name]})"
    out["match"] = res
    (WORK / "match.json").write_text(json.dumps(out, indent=1))
    print("[match] structure matching agrees with the independent still-vs-raw check for both references")


if __name__ == "__main__":
    main()

"""Mask refinement + temporal validation for the SAM 3.1 tracker masks.
 1. clean topology (largest component / small-component removal, hole filling)
 2. optical-flow (Farneback) aligned 3-frame temporal median -> removes single-frame flicker without lag
 3. edge-aware refinement: guided filter on the full-res source luma (snaps soft edges to real edges, no feather)
 4. diagnostics: area/centroid series, flow-warped consecutive IoU, outlier flags
Writes col/refined/<name>/NNNNN.png and col/refine_report.json"""
import sys, json, time
from pathlib import Path
import numpy as np, cv2
REPO = Path("/home/user/base_app"); FR = REPO/".cache/sam_frames_column"
W, H, w, h = 1080, 1920, 540, 960
NAMES = ["column", "sculpt_r", "sculpt_ul", "amph_l", "pile"]
def guided(I, p, r, eps):
    k = (2*r+1, 2*r+1); mI = cv2.boxFilter(I, -1, k); mp = cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(I*p, -1, k) - mI*mp; var = cv2.boxFilter(I*I, -1, k) - mI*mI
    a = cov/(var+eps); b = mp - a*mI
    return cv2.boxFilter(a, -1, k)*I + cv2.boxFilter(b, -1, k)
def clean(a, name):
    b = (a > .5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n > 1:
        if name == "pile": keep = [i for i in range(1, n) if st[i, 4] >= 300]
        else: keep = [1 + int(np.argmax(st[1:, 4]))]
        b = np.isin(lab, keep).astype(np.uint8)
    inv = (1 - b).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        if st[i, 4] < 600 and not (st[i, 0] == 0 or st[i, 1] == 0): b[lab == i] = 1   # fill interior holes only
    return b.astype(np.float32)
def main(f0, f1, names, src="col/masks", dst="col/refined"):
    N = f1 - f0; report = {}
    gray = [cv2.resize(cv2.cvtColor(cv2.imread(str(FR/f"{f:05d}.jpg")), cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA) for f in range(f0, f1)]
    flows_f, flows_b = [], []  # flow t->t+1 and t+1->t
    for t in range(N-1):
        flows_f.append(cv2.calcOpticalFlowFarneback(gray[t+1], gray[t], None, .5, 4, 25, 3, 7, 1.5, 0))   # maps t+1 coords -> t
        flows_b.append(cv2.calcOpticalFlowFarneback(gray[t], gray[t+1], None, .5, 4, 25, 3, 7, 1.5, 0))   # maps t coords -> t+1
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    def warp(a, fl): return cv2.remap(a, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for name in names:
        (REPO/dst/name).mkdir(parents=True, exist_ok=True)
        raw = []
        for f in range(f0, f1):
            m = cv2.imread(str(REPO/src/name/f"{f:05d}.png"), 0); raw.append(clean(cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)/255, name))
        ious, areas, cents, flags = [], [], [], []
        for t in range(1, N):  # flow-aligned consecutive IoU (drift / flicker metric)
            pw = warp(raw[t-1], flows_f[t-1]) > .5; c = raw[t] > .5; u = np.logical_or(pw, c).sum()
            ious.append(float(np.logical_and(pw, c).sum()/u) if u else 1.0)
        soft = []
        for f in range(f0, f1):
            m = cv2.imread(str(REPO/src/name/f"{f:05d}.png"), 0); soft.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)/255)
        R = 3; out = []
        for t in range(N):                       # flow-aligned, triangular-weighted average of soft masks over +-R frames
            acc = soft[t].copy(); wsum = 1.0
            cur = soft[t]
            for k in range(1, R+1):              # neighbours t-k, warped chain-wise onto frame t
                if t-k >= 0:
                    x = soft[t-k]
                    for j in range(t-k, t): x = warp(x, flows_f[j])
                    acc += (R+1-k)/(R+1) * x; wsum += (R+1-k)/(R+1)
                if t+k < N:
                    x = soft[t+k]
                    for j in range(t+k-1, t-1, -1): x = warp(x, flows_b[j])
                    acc += (R+1-k)/(R+1) * x; wsum += (R+1-k)/(R+1)
            avg = acc / wsum
            topo = clean(avg, name)              # topology: stray components / holes
            keep = cv2.dilate(topo, np.ones((7, 7), np.uint8))
            out.append(avg * keep)
        for t in range(N):
            f = f0 + t; a = cv2.resize(out[t], (W, H), interpolation=cv2.INTER_LINEAR)
            I = cv2.cvtColor(cv2.imread(str(FR/f"{f:05d}.jpg")), cv2.COLOR_BGR2GRAY).astype(np.float32)/255
            I = cv2.GaussianBlur(I, (0, 0), 0.8)
            ar = np.clip(guided(I, cv2.GaussianBlur(a, (0, 0), 1.2), 5, 4e-4), 0, 1)
            ar = np.where(a > .98, np.maximum(ar, .98), np.where(a < .02, np.minimum(ar, .02), ar))   # never let edge-refinement leak far from the SAM boundary
            ar = np.clip((ar - .5)*1.6 + .5, 0, 1)                      # tighten the soft edge (no feather)
            cv2.imwrite(str(REPO/dst/name/f"{f:05d}.png"), (ar*255 + .5).astype(np.uint8))
            b = ar > .5; areas.append(int(b.sum()))
            if b.any(): ys, xs = np.nonzero(b); cents.append((float(xs.mean()), float(ys.mean())))
            else: cents.append(None)
        ar_ = np.array(areas, float); med = np.array([np.median(ar_[max(0, i-3):i+4]) for i in range(N)])
        dev = np.abs(ar_ - med)/np.maximum(med, 1); flagged = [f0+i for i in range(N) if dev[i] > .15 and med[i] > 500]
        report[name] = dict(min_warped_iou=round(min(ious), 4) if ious else None, mean_warped_iou=round(float(np.mean(ious)), 4) if ious else None,
                            worst_frame=f0 + 1 + int(np.argmin(ious)) if ious else None, area_range=[int(ar_.min()), int(ar_.max())],
                            area_outliers=flagged, empty_frames=[f0+i for i in range(N) if areas[i] == 0])
        print(name, report[name], flush=True)
    (REPO/("col/refine_report2.json" if dst != "col/refined" else "col/refine_report.json")).write_text(json.dumps(report, indent=1))
if __name__ == "__main__":
    f0, f1 = int(sys.argv[1]), int(sys.argv[2]); main(f0, f1, sys.argv[3:] or NAMES)

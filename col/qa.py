"""python col/qa.py MASKDIR OUT.json name1 name2 ...  -- per-object temporal mask QA (half-res).
 area: frame-to-frame area change (%); iou: IoU of flow-warped previous mask vs current; jit: centroid residual (px, full-res) of
 current centroid vs previous centroid advanced by the mean optical flow inside the previous mask (global/camera motion compensated).
Thresholds: area<15%, jit<2px, iou>=0.9. Frames where the object is truly absent/at the frame border are reported separately."""
import sys, json, numpy as np, cv2
from pathlib import Path
R = Path("/home/user/base_app"); FR = R/".cache/sam_frames_column"; w, h = 540, 960; N = 454
mdir, outp, names = sys.argv[1], sys.argv[2], sys.argv[3:]
gray = [cv2.resize(cv2.cvtColor(cv2.imread(str(FR/f"{f:05d}.jpg")), cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA) for f in range(N)]
gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
flows = [cv2.calcOpticalFlowFarneback(gray[t+1], gray[t], None, .5, 4, 25, 3, 7, 1.5, 0) for t in range(N-1)]   # t+1 coords -> t
def ld(n, f):
    m = cv2.imread(f"{mdir}/{n}/{f:05d}.png", 0)
    return np.zeros((h, w), bool) if m is None else cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) > 127
rep = {}
for n in names:
    M = [ld(n, f) for f in range(N)]; viol = []; stats = dict(area=[], iou=[], jit=[])
    for t in range(1, N):
        a0, a1 = M[t-1], M[t]
        if a0.sum() < 40 or a1.sum() < 40: continue
        edge = lambda m: m[:, :3].any() or m[:, -3:].any() or m[:3].any() or m[-3:].any()
        da = abs(int(a1.sum()) - int(a0.sum())) / a0.sum() * 100
        fl = flows[t-1]; pw = cv2.remap(a0.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR) > .5   # forward-warp approx via backward flow
        iou = np.logical_and(pw, a1).sum() / max(1, np.logical_or(pw, a1).sum())
        # centroid residual vs the object's own image motion: phase-correlation shift of the (dilated-mask-weighted) image patch t-1 -> t
        ys, xs = np.nonzero(a1); c0 = np.array(np.nonzero(a0)[::-1]).mean(1); c1 = np.array([xs.mean(), ys.mean()])
        un = cv2.dilate((a0 | a1).astype(np.uint8), np.ones((9, 9), np.uint8)); bx, by, bw, bh = cv2.boundingRect(un)
        pad = 12; x0, y0 = max(0, bx - pad), max(0, by - pad); x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
        if x1 - x0 < 16 or y1 - y0 < 16: continue
        wt = cv2.GaussianBlur(un[y0:y1, x0:x1].astype(np.float32), (0, 0), 3)
        p0 = gray[t-1][y0:y1, x0:x1].astype(np.float32) * wt; p1 = gray[t][y0:y1, x0:x1].astype(np.float32) * wt
        sh, _ = cv2.phaseCorrelate(p0 - p0.sum() / max(wt.sum(), 1) * wt, p1 - p1.sum() / max(wt.sum(), 1) * wt, cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F))
        jit = float(np.linalg.norm(c1 - (c0 + np.array(sh))) * 2)
        e = edge(a0) or edge(a1); stats["area"].append(da); stats["iou"].append(iou); stats["jit"].append(jit)
        bad = [k for k, v, th, op in (("area", da, 15, ">"), ("iou", iou, .9, "<"), ("jit", jit, 2, ">")) if (v > th if op == ">" else v < th)]
        if bad: viol.append(dict(f=t, bad=bad, area=round(da, 1), iou=round(float(iou), 3), jit=round(jit, 2), border=bool(e), areaPx=int(a1.sum() * 4)))
    pres = [int(m.sum() * 4) for m in M]
    rep[n] = dict(frames_present=int(sum(1 for p in pres if p > 150)), n_viol=len(viol), n_viol_nonborder=sum(1 for v in viol if not v["border"]),
                  worst=dict(area=float(max(stats["area"], default=0)), iou=float(min(stats["iou"], default=1)), jit=float(max(stats["jit"], default=0))),
                  p95=dict(area=float(np.percentile(stats["area"], 95)), iou=float(np.percentile(stats["iou"], 5)), jit=float(np.percentile(stats["jit"], 95))), viol=viol)
    print(n, {k: v for k, v in rep[n].items() if k != "viol"}, flush=True)
json.dump(rep, open(outp, "w"), indent=1)

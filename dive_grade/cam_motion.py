"""Global camera motion from background features (diver region excluded).
Writes work/cam_motion.npz : per-pair similarity (dx,dy,rot,scale), inlier counts, cumulative path."""
import sys; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2, json
from pathlib import Path
W = Path("/home/user/base_app/work")
N = 115; S = 0.25          # analysis scale
def load_gray(i):
    im = cv2.imread(str(W / f"frames_src/{i+1:04d}.png"), cv2.IMREAD_UNCHANGED)
    im = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_AREA).astype(np.float32) / 257.
    g = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)   # bring out faint column / particles
    return cv2.GaussianBlur(g, (0, 0), 1.0)
grays = [load_gray(i) for i in range(N)]
H, Wd = grays[0].shape
# rough diver exclusion: dark blob search is unreliable, use a fixed central ellipse for the first pass
excl = np.zeros((H, Wd), np.uint8)
if (W / "diver_box_src.json").exists():                      # refined pass: per-frame boxes from SAM
    boxes = json.load(open(W / "diver_box_src.json"))
else:
    boxes = None
res = []
for i in range(N - 1):
    m = np.full((H, Wd), 255, np.uint8)
    for j in (i, i + 1):
        if boxes:
            x0, y0, x1, y1 = [int(v * S) for v in boxes[j]]
            pad = int(25 * S * 4)
            cv2.rectangle(m, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), 0, -1)
        else:
            cv2.ellipse(m, (int(Wd * .5), int(H * .55)), (int(Wd * .12), int(H * .22)), 0, 0, 360, 0, -1)
    p0 = cv2.goodFeaturesToTrack(grays[i], 600, 0.005, 8, mask=m, blockSize=7)
    if p0 is None or len(p0) < 8:
        res.append((0, 0, 0, 1, 0, 0)); continue
    p1, st, err = cv2.calcOpticalFlowPyrLK(grays[i], grays[i + 1], p0, None, winSize=(21, 21), maxLevel=4,
                                           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    p1b, st2, _ = cv2.calcOpticalFlowPyrLK(grays[i + 1], grays[i], p1, None, winSize=(21, 21), maxLevel=4)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p1b - p0, axis=2)[:, 0] < 0.5)
    a, b = p0[ok][:, 0], p1[ok][:, 0]
    if len(a) < 8:
        res.append((0, 0, 0, 1, len(a), 0)); continue
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=3000, confidence=0.995)
    if M is None:
        res.append((0, 0, 0, 1, len(a), 0)); continue
    s = np.hypot(M[0, 0], M[1, 0]); rot = np.arctan2(M[1, 0], M[0, 0])
    # translation measured about the image centre
    c = np.array([Wd / 2, H / 2]); t = (M[:, :2] @ c + M[:, 2]) - c
    res.append((t[0] / S, t[1] / S, rot, s, int(len(a)), int(inl.sum())))
res = np.array(res, np.float64)
np.save(W / "cam_pairs.npy", res)
print("pairs", len(res))
print("inliers: min %d  median %d  p10 %d" % (res[:, 5].min(), np.median(res[:, 5]), np.percentile(res[:, 5], 10)))
print("frame->frame dx,dy (src px) std: %.1f %.1f ; max abs %.1f %.1f" % (res[:, 0].std(), res[:, 1].std(), abs(res[:, 0]).max(), abs(res[:, 1]).max()))
print("rot deg std %.3f max %.3f ; scale std %.5f" % (np.degrees(res[:, 2]).std(), np.degrees(abs(res[:, 2])).max(), res[:, 3].std()))
low = np.where(res[:, 5] < 12)[0]; print("low-inlier pairs:", low.tolist())
cum = np.cumsum(res[:, :2], 0); print("cum path dx range %.0f..%.0f, dy range %.0f..%.0f" % (cum[:, 0].min(), cum[:, 0].max(), cum[:, 1].min(), cum[:, 1].max()))

"""Track the standing column's own displacement (W domain) by chained template matching on local-contrast luminance.
Shapes come from the good SAM keyframes (0..40); output work/col_track.json {D: per source frame (dx,dy) rel. to frame 0, scores}"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
W = Path("/home/user/base_app/work"); N = 115; OW, OH = 1080, 1920
def feat(k):
    im = cv2.imread(str(W / f"frames_D/{k:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.
    y = im @ np.array([.2126, .7152, .0722], np.float32); f = cv2.GaussianBlur(y, (0, 0), 1.5) - cv2.GaussianBlur(y, (0, 0), 40)
    return f / (f.std() + 1e-6)
KF_OK = [0, 10, 20, 30, 40]
kf = {k: cv2.imread(str(W / f"maskCol_kf/{k:04d}.png"), 0) > 127 for k in KF_OK}
def shift(m, d): return cv2.warpAffine(m.astype(np.float32), np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (OW, OH)) > 0.5
D = {0: np.zeros(2)}; score = {0: 1.0}
anchors = list(range(0, 110, 5)) + [114]
vel = np.zeros(2)
for a, b in zip(anchors[:-1], anchors[1:]):
    kref = max(k for k in KF_OK if k <= a) if a <= 40 else 40
    shape = shift(kf[kref], D[a] - D.get(kref, D[a] if kref == a else np.zeros(2)))        # column mask at anchor a (W coords)
    ys, xs = np.nonzero(shape)
    if shape.sum() < 3000: D[b] = D[a] + vel * (b - a); score[b] = -1; continue
    x0, x1, y0, y1 = max(0, xs.min() - 30), min(OW, xs.max() + 31), max(0, ys.min() - 30), min(OH, ys.max() + 31)
    Fa, Fb = feat(a), feat(b); T = Fa[y0:y1, x0:x1]
    pad = 90; Fp = cv2.copyMakeBorder(Fb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    pred = vel * (b - a); R = 70
    sx0, sy0 = int(x0 + pad + pred[0] - R), int(y0 + pad + pred[1] - R); sx1, sy1 = int(x1 + pad + pred[0] + R), int(y1 + pad + pred[1] + R)
    sx0, sy0 = max(0, sx0), max(0, sy0); sx1, sy1 = min(Fp.shape[1], sx1), min(Fp.shape[0], sy1)
    S = Fp[sy0:sy1, sx0:sx1]
    if S.shape[0] <= T.shape[0] or S.shape[1] <= T.shape[1]: D[b] = D[a] + vel * (b - a); score[b] = -2; continue
    res = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(res)
    d = np.array([sx0 + loc[0] - pad - x0, sy0 + loc[1] - pad - y0], float)
    if mx < 0.25: d = pred; mx = -mx                                                       # lost -> constant velocity
    D[b] = D[a] + d; score[b] = float(mx); vel = 0.5 * vel + 0.5 * d / (b - a)
    print(f"[track] {a}->{b}: d=({d[0]:.0f},{d[1]:.0f}) ncc={mx:.2f}  cum=({D[b][0]:.0f},{D[b][1]:.0f})", flush=True)
ks = sorted(D); arr = np.array([D[k] for k in ks]); full = np.stack([np.interp(np.arange(N), ks, arr[:, c]) for c in range(2)], 1)
json.dump({"D": full.tolist(), "anchors": ks, "scores": [score[k] for k in ks]}, open(W / "col_track.json", "w")); print("[track] done")

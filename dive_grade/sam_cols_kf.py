"""Column masks at SOURCE keyframes (W domain, 1080x1920) via SAM 3.1 point prompts (2-frame sessions), chained with
world-locked displacement so each keyframe is seeded from the previous one. -> work/maskCol_kf/{k:04d}.png"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
from scipy import ndimage as ndi
W = REPO / "work"; O = W / "maskCol_kf"; O.mkdir(exist_ok=True)
P = json.load(open(W / "plan.json")); cx, cy = map(np.array, P["centre"]); cp = np.load(W / "cam_pairs.npy"); u = np.vstack([[0, 0], np.cumsum(cp[:, :2], 0)])
K = 3840 / 1008; OW, OH = 1080, 1920
def delta(a, b):    # displacement in W of a world point from keyframe a to frame b (scale 1.0)
    return np.array([(cx[a] - cx[b]) + (u[b, 0] - u[a, 0]), (cy[a] - cy[b]) + (u[b, 1] - u[a, 1])])
def shift(m, d):
    M = np.float32([[1, 0, d[0]], [0, 1, d[1]]]); return cv2.warpAffine(m.astype(np.float32), M, (OW, OH), flags=cv2.INTER_LINEAR) > 0.5
def pick_points(m, diver):
    ys, xs = np.nonzero(m); c = np.array([xs.mean(), ys.mean()])
    pts = np.stack([xs, ys], 1) - c; w, v = np.linalg.eigh(np.cov(pts.T)); ax = v[:, 1]
    proj = pts @ ax; dist = ndi.distance_transform_edt(m)
    pos = []
    for q in (0.2, 0.5, 0.8):
        s = np.abs(proj - np.quantile(proj, q)) < 12; idx = np.nonzero(s)[0]
        best = idx[np.argmax(dist[ys[idx], xs[idx]])]; pos.append((float(xs[best]), float(ys[best])))
    far = ndi.binary_dilation(m, iterations=70); neg = []
    r = np.sqrt(m.sum() / np.pi) * 2.2
    for ang in (0.3, 1.6, 2.9, 4.2, 5.5):
        for rr in (r * 1.3, r * 2.0):
            p = c + rr * np.array([np.cos(ang), np.sin(ang)])
            if 5 < p[0] < OW - 5 and 5 < p[1] < OH - 5 and not far[int(p[1]), int(p[0])] is None and not m[int(p[1]), int(p[0])]:
                neg.append((float(p[0]), float(p[1]))); break
    if diver is not None and diver.any():
        dy, dx = np.nonzero(diver); neg.append((float(dx.mean()), float(dy.mean())))
    return pos, neg
# starting mask: stage A column at src frame 0, mapped into W
m0 = np.unpackbits(np.load(W / "maskA/col_7_0000.npy"))[:882 * 1008].reshape(882, 1008).astype(np.uint8)
m0 = cv2.resize(m0, (3840, 3360), interpolation=cv2.INTER_NEAREST) > 0
prev = shift(m0, np.array([540 - cx[0], 960 - cy[0]])); prev_k = 0
KF = list(range(0, 115, 10)) + [114]
pred = load_predictor(); log = []
def diver_mask_for(k):                       # stage-A diver mask at nearest sampled frame, mapped to W
    i = int(round(k / 3) * 3); fs = list(W.glob(f"maskA/diver_*_{i:04d}.npy"))
    if not fs: return None
    m = np.unpackbits(np.load(fs[0]))[:882 * 1008].reshape(882, 1008).astype(np.uint8); m = cv2.resize(m, (3840, 3360), interpolation=cv2.INTER_NEAREST) > 0
    return shift(m, np.array([540 - cx[i], 960 - cy[i]]))
for k in KF:
    img = cv2.imread(str(W / f"frames_D/{k:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1]; im8 = np.clip(img / 257., 0, 255).astype(np.uint8)[..., ::-1]
    seed = shift(prev, delta(prev_k, k)) if k else prev
    if seed.sum() < 300: print(f"[col] kf {k}: seed lost", flush=True); log.append({"k": k, "area": 0}); continue
    pos, neg = pick_points(seed, diver_mask_for(k))
    d = W / "sam_tmp_col"; write_jpegs([im8, im8], d)
    pts = pos + neg; lab = [1] * len(pos) + [0] * len(neg)
    out = run_session(pred, d, [{"frame_index": 0, "text": "person"},
                                {"frame_index": 0, "points": torch.tensor([[x / OW, y / OH] for x, y in pts], dtype=torch.float32),
                                 "point_labels": torch.tensor(lab, dtype=torch.int32), "obj_id": 7}], direction="forward")
    r = out.get(0, {}); m = r[7][0] if 7 in r else None
    iou = float((m & seed).sum() / max((m | seed).sum(), 1)) if m is not None else 0
    ok = m is not None and m.sum() > 0.4 * seed.sum() and m.sum() < 2.5 * seed.sum() and iou > 0.35
    final = m if ok else seed
    cv2.imwrite(str(O / f"{k:04d}.png"), final.astype(np.uint8) * 255)
    log.append({"k": k, "area": int(final.sum()), "sam": bool(ok), "iou_vs_seed": round(iou, 2)}); print("[col]", log[-1], flush=True)
    prev, prev_k = final, k
json.dump(log, open(O / "log.json", "w")); print("[col] done", flush=True)

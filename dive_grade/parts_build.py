"""Raw SAM 3.1 part masks (115 source frames) -> part alphas on the 400 output frames + QA logs.
 per output frame j: DIS flow frames_I[j] -> frames_D[i0], frames_D[i1]; each neighbour's part masks are warped and blended by the
 interpolation fraction; parts are resolved per pixel by confidence (SAM object prob x prior), constrained to the diver mask, leftover diver pixels -> skin,
 guided-filter refined against the frame, normalised to a partition of unity inside the diver mask.
 out: work/parts/{j:04d}.npz (uint8 alphas, order PART_ORDER, crop box), work/parts_log.json
usage: parts_build.py build [j0 j1] | stats | fin_flags"""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
from scipy import ndimage as ndi
cv2.setNumThreads(4)
W = Path("/home/user/base_app/work"); RAW = W / "parts_raw"; OUT = W / os.environ.get("PB_OUT", "parts"); OUT.mkdir(exist_ok=True)
# pass 4: the pipeline stages can be pointed at the restored / re-interpolated frames and the refined diver alpha (defaults = pass 3)
FR_I = os.environ.get("PB_I", "frames_I"); FR_D = os.environ.get("PB_D", "frames_D"); MASK_D = os.environ.get("PB_MASK", "masks_final2"); SOFT = float(os.environ.get("PB_SOFT", "0"))
PART_ORDER = ["skin", "hair", "mask", "shorts", "fins", "watch"]
RAWNAME = {"skin": "skin", "hair": "hair", "mask": "mask", "shorts": "shorts", "fins": "fin", "watch": "watch"}
PRIOR = {"skin": 0.75, "hair": 1.0, "mask": 1.0, "shorts": 1.0, "fins": 1.0, "watch": 1.0}
GF_R = {"skin": 5, "hair": 3, "mask": 3, "shorts": 4, "fins": 3, "watch": 2}
meta = json.load(open(W / os.environ.get("PB_META", "interp_meta.json")))
_cache = {}

def raw(name, i):
    """-> (list of full-frame bool masks, list of probs, box)"""
    key = (name, i)
    if key in _cache: return _cache[key]
    z = np.load(RAW / f"{name}_{i:03d}.npz"); x0, y0, x1, y1 = z["box"]; M = z["m"]; P = z["p"]
    ms = []
    for k in range(M.shape[0]):
        f = np.zeros((1920, 1080), bool); f[y0:y1, x0:x1] = M[k][:y1 - y0, :x1 - x0] > 0; ms.append(f)
    if len(_cache) > 40: _cache.pop(next(iter(_cache)))
    _cache[key] = (ms, [float(p) for p in P], (int(x0), int(y0), int(x1), int(y1)))
    return _cache[key]

FLOOR = {"hair": 0.95, "mask": 0.75, "watch": 0.8}
MINA = {"hair": 300, "mask": 300, "watch": 40}
def union_raw(name, i):
    ms, ps, box = raw(name, i)
    if not ms: return np.zeros((1920, 1080), bool), 0.0
    u = np.any(ms, 0); pr = [p for p in ps if p >= 0]
    return u, (float(np.max(pr)) if pr else 0.7)
_fill = {}
def union(name, i):
    """raw union mask; for the small parts (hair, dive mask, watch) frames where SAM lost the object are filled from the nearest detected frames (DIS flow, distance-weighted)"""
    u, p = union_raw(name, i)
    if name not in MINA or u.sum() >= MINA[name]: return u, p
    if (name, i) in _fill: return _fill[(name, i)]
    valid = [k for k in range(115) if (RAW / f"{name}_{k:03d}.npz").exists() and union_raw(name, k)[0].sum() >= MINA[name]]
    ia = max([k for k in valid if k < i and i - k <= 14], default=None); ib = min([k for k in valid if k > i and k - i <= 14], default=None)
    if ia is None and ib is None: _fill[(name, i)] = (u, 0.0); return _fill[(name, i)]
    gi = gray8(load_img(W / f"{FR_D}/{i:04d}.png")); acc = np.zeros((1920, 1080), np.float32); wsum = 0.0; pp = 0.0
    for k in (ia, ib):
        if k is None: continue
        mk, pk = union_raw(name, k); box = bbox_of(mk, 150); gk = gray8(load_img(W / f"{FR_D}/{k:04d}.png"))
        wm, _ = warp_to(gi, gk, [mk.astype(np.float32)], box)
        w = 1.0 / abs(k - i); acc += w * wm[0]; wsum += w; pp += w * pk * max(1 - abs(k - i) / 16.0, 0.3)
    r = acc / max(wsum, 1e-6) > 0.5; _fill[(name, i)] = (r, pp / max(wsum, 1e-6)); return _fill[(name, i)]

_imD = {}
def load_img(path):
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

def gray8(im): return np.clip(im / 257. + .5, 0, 255).astype(np.uint8)[..., 1] if im.ndim == 3 else im

def bbox_of(m, pad):
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return 0, 0, 1080, 1920
    return max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, 1080), min(ys.max() + pad + 1, 1920)

def warp_to(frameI_g, frameD_g, masks_f32, box):
    """flow I->D inside box; masks (list of float32 full-frame) -> warped list (full-frame)"""
    x0, y0, x1, y1 = box
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = dis.calc(frameI_g[y0:y1, x0:x1], frameD_g[y0:y1, x0:x1], None)
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    mx, my = gx + fl[..., 0], gy + fl[..., 1]
    out = []
    for m in masks_f32:
        w = np.zeros_like(m); w[y0:y1, x0:x1] = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); out.append(w)
    return out, float(np.abs(fl).mean())

def build_one(j):
    jj, i0, i1, fr, _ = meta[j]
    d = cv2.imread(str(W / f"{MASK_D}/{j:04d}_d.png"), 0).astype(np.float32) / 255.
    box0 = bbox_of(d > 0.05, 70)
    imI = load_img(W / f"{FR_I}/{j:04d}.png"); gI = gray8(imI)
    rgb = np.clip(imI[..., ::-1] / 65535., 0, 1).astype(np.float32); guide = np.ascontiguousarray(rgb)
    P = {k: np.zeros((1920, 1080), np.float32) for k in PART_ORDER}; conf = {k: 0.0 for k in PART_ORDER}; flowmag = []
    for i, w in ((i0, 1 - fr), (i1, fr)):
        if w < 1e-3: continue
        gD = gray8(load_img(W / f"{FR_D}/{i:04d}.png"))
        ms = []; pr = []
        for k in PART_ORDER:
            u, p = union(RAWNAME[k], i); ms.append(u.astype(np.float32)); pr.append(p)
        wm, fm = warp_to(gI, gD, ms, box0); flowmag.append(fm)
        for k, m, p in zip(PART_ORDER, wm, pr): P[k] += w * m; conf[k] += w * p
    for k, fl_ in FLOOR.items():     # flow-filled / partly detected small parts must still beat the whole-body 'skin' object where they are present
        if P[k].max() > 0.5: conf[k] = max(conf[k], fl_)
    # --- coverage of the diver mask by the raw (warped) part union, before any fill
    dm = d > 0.5; cover = np.any([P[k] > 0.5 for k in PART_ORDER], 0)
    cov = float((cover & dm).sum() / max(dm.sum(), 1))
    # --- resolve overlaps by confidence; leftover -> skin
    S = np.stack([P[k] * max(conf[k], 0.3) * PRIOR[k] for k in PART_ORDER], 0)
    S = S * (d > 0.02)[None]
    lab = np.argmax(S, 0); mx = S.max(0); lab[mx < 0.12] = 0     # PART_ORDER[0] == skin: leftover pixels inherit the skin / global diver grade
    # --- soft alphas: guided-filter refine each hard part map against the frame, constrain to diver mask, partition of unity
    x0, y0, x1, y1 = box0; A = {}
    for ki, k in enumerate(PART_ORDER):
        h = ((lab == ki) & (d > 0.02)).astype(np.float32)
        if SOFT > 0: h = cv2.GaussianBlur(h, (0, 0), SOFT)                # soft part seams (2-4 px transitions) before the edge-aware refinement
        if h[y0:y1, x0:x1].sum() < 3: A[k] = np.zeros_like(h); continue
        g = cv2.ximgproc.guidedFilter(guide[y0:y1, x0:x1], h[y0:y1, x0:x1], GF_R[k], 2e-3)
        a = np.zeros_like(h); a[y0:y1, x0:x1] = np.clip(g, 0, 1); A[k] = a
    Sa = sum(A[k] for k in PART_ORDER); dd = d
    scale = np.where(Sa > dd, dd / np.maximum(Sa, 1e-6), 1.0)
    for k in PART_ORDER: A[k] = A[k] * scale
    A["skin"] = A["skin"] + np.clip(dd - sum(A[k] for k in PART_ORDER), 0, 1)
    st = np.stack([np.clip(A[k] * 255 + 0.5, 0, 255).astype(np.uint8) for k in PART_ORDER], 0)
    x0, y0, x1, y1 = box0
    np.savez_compressed(OUT / f"{j:04d}.npz", a=st[:, y0:y1, x0:x1], box=np.array(box0, np.int32))
    hl = np.argmax(st, 0); hl = np.where(st.sum(0) > 127, hl, 255)
    areas = {k: int(((hl == ki)).sum()) for ki, k in enumerate(PART_ORDER)}
    return {"j": j, "cov": cov, "areas": areas, "conf": {k: round(v, 2) for k, v in conf.items()}, "flow": float(np.mean(flowmag)) if flowmag else 0.0}

def build(j0=0, j1=400):
    log = []; t0 = time.time()
    for j in range(j0, j1):
        log.append(build_one(j))
        if j % 25 == 0: print(f"[pb] {j} {time.time()-t0:.0f}s cov {log[-1]['cov']:.3f}", flush=True)
    json.dump(log, open(W / (f"parts_log_{j0}_{j1}.json"), "w"))

def load_alphas(j):
    z = np.load(OUT / f"{j:04d}.npz"); x0, y0, x1, y1 = z["box"]; a = np.zeros((6, 1920, 1080), np.float32); a[:, y0:y1, x0:x1] = z["a"].astype(np.float32) / 255.
    return a

def stats():
    iou = {k: [] for k in PART_ORDER}; prev = None; cov = []
    for j in range(400):
        a = load_alphas(j); h = np.argmax(a, 0); h[a.sum(0) < 0.5] = 255; h = h[::2, ::2]
        if prev is not None:
            for ki, k in enumerate(PART_ORDER):
                p, c = prev == ki, h == ki
                if p.sum() > 50 and c.sum() > 50: iou[k].append((p & c).sum() / (p | c).sum())
        prev = h
    for k in PART_ORDER:
        v = np.array(iou[k]); print(f"[parts IoU] {k:7s} n={len(v)} median {np.median(v):.3f} p5 {np.percentile(v,5):.3f} min {v.min():.3f}")
    return iou

def fin_flags(thr=0.15):
    """per fin (2 largest components, ordered by x) area at every SAM source frame; flag |area/median(neighbours) - 1| > thr or wrong count"""
    A = np.zeros((115, 2)); cnt = np.zeros(115, int)
    for i in range(115):
        u, _ = union("fin", i); lab, n = ndi.label(u)
        sz = ndi.sum(u, lab, range(1, n + 1)) if n else np.array([])
        keep = [k + 1 for k in np.argsort(-sz)[:2] if sz[k] > 400]; cnt[i] = len(keep)
        cx = sorted([(ndi.center_of_mass(u, lab, k)[1], sz[k - 1]) for k in keep])
        for q, (_, s) in enumerate(cx[:2]): A[i, q] = s
    flags = []
    for i in range(115):
        nb = [x for x in range(max(i - 2, 0), min(i + 3, 115)) if x != i]
        for q in range(2):
            med = np.median(A[nb, q]);
            if med > 0 and (A[i, q] == 0 or abs(A[i, q] / med - 1) > thr): flags.append((i, q, float(A[i, q]), float(med)))
    fl = sorted(set(f[0] for f in flags)); json.dump({"flags": flags, "frames": fl, "areas": A.tolist(), "count": cnt.tolist()}, open(W / "parts_fin_flags.json", "w"))
    print(f"[fin] {len(fl)} source frames flagged (>{int(thr*100)}% area change vs neighbours / missing): {fl}")

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "build": build(int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 400)
    elif c == "stats": stats()
    elif c == "fin_flags": fin_flags()

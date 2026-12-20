"""Soft final masks for every output frame + numeric QA.
  refine : SAM raw diver masks -> dark-part completion -> guided filter -> tighten -> temporal median(3) -> feather
  cols   : world-locked column keyframe masks -> per-frame soft column alpha
  qa     : IoU/area/centroid continuity table + flagged list
  sheets : contact sheets (diver crop overlays) """
import sys, json, os; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
cv2.setNumThreads(os.cpu_count())
W = Path("/home/user/base_app/work"); OW, OH = 1080, 1920
O = W / "masks_final"; O.mkdir(exist_ok=True)
meta_i = json.load(open(W / "interp_meta.json")); n = len(meta_i)
fj = np.array([m[1] + m[3] for m in meta_i])                        # fractional source position per output frame
def frame(j): return cv2.imread(str(W / f"frames_I/{j:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.
def raw(j):
    fw = W / f"maskW_raw/{j:04d}.png"
    if fw.exists(): return cv2.imread(str(fw), 0) > 127                  # raw masks warped onto the re-synthesised frames (person track + fin concept union)
    f = W / f"maskC_raw/{j:04d}.png"; ff = W / f"maskF/{j:04d}.png"
    if not f.exists(): return None
    M = cv2.imread(str(f), 0) > 127
    if ff.exists(): M = M | (cv2.imread(str(ff), 0) > 127)          # + SAM 'fin' concept masks where the person track dropped a fin
    return M
E = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
def ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def refine_one(j, M):
    im = frame(j); Y = im @ np.array([.2126, .7152, .0722], np.float32)
    ring = (cv2.dilate(M.astype(np.uint8), ell(70)) > 0) & ~(cv2.dilate(M.astype(np.uint8), ell(25)) > 0)
    yw = float(np.median(Y[ring])) if ring.sum() > 500 else float(np.median(Y))
    cand = (Y < 0.6 * yw) & (cv2.dilate(M.astype(np.uint8), ell(30)) > 0)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    grow = cv2.dilate(M.astype(np.uint8), ell(5)) > 0; keep = np.zeros_like(M)
    for c in range(1, n_):
        if st[c, 4] > 40 and grow[lab == c].any(): keep |= (lab == c)
    M2 = M | keep; M2 = cv2.morphologyEx(M2.astype(np.uint8), cv2.MORPH_CLOSE, ell(3)) > 0
    from scipy.ndimage import binary_fill_holes
    holes = binary_fill_holes(M2) & ~M2; nh, lh, sh, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    for c in range(1, nh):                                              # only fill SMALL holes (specks); real water gaps between the legs stay water
        if sh[c, 4] < 1500: M2 |= (lh == c)
    src = cv2.GaussianBlur(M2.astype(np.float32), (0, 0), 1.0)
    gf = cv2.ximgproc.guidedFilter(np.ascontiguousarray(im), src, 7, 1e-3)
    a = np.clip((gf - 0.35) / 0.30, 0, 1)
    a[cv2.dilate(M2.astype(np.uint8), ell(9)) == 0] = 0                 # never grow further than 9 px beyond the (completed) mask
    return a.astype(np.float32), M2, int(keep.sum())
def refine():
    A = []; added = []; miss = []
    for j in range(n):
        M = raw(j)
        if M is None: miss.append(j); A.append(None); added.append(0); continue
        a, M2, k = refine_one(j, M); A.append(a); added.append(k)
        if j % 50 == 0: print("[ref]", j, flush=True)
    for j in miss:                                                     # fill missing frames from neighbours
        lo = max([k for k in range(j) if A[k] is not None], default=None); hi = min([k for k in range(j + 1, n) if A[k] is not None], default=None)
        A[j] = A[lo] if hi is None else A[hi] if lo is None else (A[lo] * (hi - j) + A[hi] * (j - lo)) / (hi - lo)
    for j in range(n):
        st = np.stack([A[max(0, j - 1)], A[j], A[min(n - 1, j + 1)]]); a = np.median(st, 0)        # temporal median, alpha only
        a = cv2.GaussianBlur(a, (0, 0), 1.2)                                                       # 2-3 px feather
        cv2.imwrite(str(O / f"{j:04d}_d.png"), np.clip(a * 255 + .5, 0, 255).astype(np.uint8))
    print(f"[ref] done; missing raw masks {len(miss)} {miss[:10]}; avg px added by dark-part completion {np.mean(added):.0f}", flush=True)
def cols(js=None):
    T = json.load(open(W / "col_track.json")); D = np.array(T["D"]); KF_OK = [0, 10, 20, 30, 40]; idx = np.arange(len(D))
    kf = {k: cv2.imread(str(W / f"maskCol_kf/{k:04d}.png"), 0).astype(np.float32) / 255 for k in KF_OK}; tot = []
    for k in KF_OK:                                                      # the real column dissolves into the haze at depth: fade the lower 45 % of its length
        ys = np.nonzero(kf[k].max(1) > 0.5)[0]; y0, y1 = ys.min(), ys.max(); t = np.clip((np.arange(OH) - (y0 + 0.55 * (y1 - y0))) / (0.45 * (y1 - y0) + 1e-3), 0, 1)
        kf[k] = kf[k] * (1 - t * t * (3 - 2 * t))[:, None].astype(np.float32)
    for j in (js if js is not None else range(n)):
        f = fj[j]; Df = np.array([np.interp(f, idx, D[:, 0]), np.interp(f, idx, D[:, 1])])
        ka = max([k for k in KF_OK if k <= f + 1e-6], default=KF_OK[0]); kb = min([k for k in KF_OK if k >= f - 1e-6], default=KF_OK[-1])
        def wp(k):
            d = Df - D[k]; return cv2.warpAffine(kf[k], np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (OW, OH), flags=cv2.INTER_LINEAR)
        lam = 0 if kb == ka else (f - ka) / (kb - ka); a = ((1 - lam) * wp(ka) + lam * wp(kb)).astype(np.float32)
        if a.max() > 0.05:
            im = frame(j); gf = cv2.ximgproc.guidedFilter(np.ascontiguousarray(im), cv2.GaussianBlur(a, (0, 0), 1.5), 9, 4e-3)
            a = np.clip((gf - 0.3) / 0.4, 0, 1); a = cv2.GaussianBlur(a, (0, 0), 4.5)
        d = cv2.imread(str(O / f"{j:04d}_d.png"), 0).astype(np.float32) / 255 if (O / f"{j:04d}_d.png").exists() else 0
        a = a * (1 - d); tot.append(float(a.sum()))
        cv2.imwrite(str(O / f"{j:04d}_c.png"), np.clip(a * 255 + .5, 0, 255).astype(np.uint8))
        if j % 100 == 0: print("[cols]", j, flush=True)
    print(f"[cols] done; column alpha area min/median/max {min(tot):.0f}/{np.median(tot):.0f}/{max(tot):.0f}", flush=True)
def qa():
    rows = []; prev = None
    for j in range(n):
        M = raw(j)
        if M is None: rows.append((j, 0, 0, 0, 0, 0, 0)); prev = None; continue
        ys, xs = np.nonzero(M); iou = float((M & prev).sum() / max((M | prev).sum(), 1)) if prev is not None else 1.0
        rows.append((j, int(M.sum()), xs.mean(), ys.mean(), xs.min(), ys.min(), xs.max(), ys.max(), iou)); prev = M
    r = np.array([x + (0,) * (9 - len(x)) for x in rows], float)
    area = r[:, 1]; jump = np.abs(np.diff(area)) / np.maximum(area[:-1], 1)
    flagged = sorted(set([int(j) for j in np.nonzero(r[:, 8] < 0.85)[0]] + [int(j) + 1 for j in np.nonzero(jump > 0.10)[0]] + [int(j) for j in np.nonzero(area == 0)[0]]))
    # also check the diver stays inside the frame (bbox from raw masks)
    inside = bool((r[:, 4] > 2).all() and (r[:, 5] > 2).all() and (r[:, 6] < OW - 3).all() and (r[:, 7] < OH - 3).all())
    print(f"[qa] frames {n}; IoU(prev) min {r[1:,8].min():.3f} median {np.median(r[1:,8]):.3f}; max area jump {jump.max()*100:.1f}%; diver bbox inside frame (raw masks): {inside}; flagged {len(flagged)}: {flagged[:40]}")
    json.dump({"flagged": flagged, "table": r.tolist()}, open(W / "mask_qa.json", "w"))
def qa_final(tag="final"):
    """QA on the refined (final) alpha masks: IoU with prev/next, area jump, bbox, inside-frame."""
    rows = []; prev = None
    for j in range(n):
        M = cv2.imread(str(O / f"{j:04d}_d.png"), 0) > 127; ys, xs = np.nonzero(M)
        iou = float((M & prev).sum() / max((M | prev).sum(), 1)) if prev is not None else 1.0
        rows.append((j, int(M.sum()), xs.mean(), ys.mean(), xs.min(), ys.min(), xs.max(), ys.max(), iou)); prev = M
    r = np.array(rows, float); area = r[:, 1]; jump = np.abs(np.diff(area)) / np.maximum(area[:-1], 1)
    flagged = sorted(set([int(j) for j in np.nonzero(r[:, 8] < 0.85)[0]] + [int(j) + 1 for j in np.nonzero(jump > 0.10)[0]]))
    inside = bool((r[:, 4] > 2).all() and (r[:, 5] > 2).all() and (r[:, 6] < OW - 3).all() and (r[:, 7] < OH - 3).all())
    print(f"[qa-{tag}] IoU(prev) min {r[1:,8].min():.3f} median {np.median(r[1:,8]):.3f}; max area jump {jump.max()*100:.1f}%; inside frame {inside}; flagged {len(flagged)}: {flagged}")
    json.dump({"flagged": flagged, "table": r.tolist()}, open(W / f"mask_qa_{tag}.json", "w"))
def sheets():
    r = np.array(json.load(open(W / "mask_qa.json"))["table"]); fl = json.load(open(W / "mask_qa.json"))["flagged"]
    sel = sorted(set(list(range(0, n, 10)) + fl[:30])); tiles = []
    for j in sel:
        im = (frame(j) * 255).astype(np.uint8)[..., ::-1].copy()
        a = cv2.imread(str(O / f"{j:04d}_d.png"), 0) if (O / f"{j:04d}_d.png").exists() else np.zeros((OH, OW), np.uint8)
        c = cv2.imread(str(O / f"{j:04d}_c.png"), 0) if (O / f"{j:04d}_c.png").exists() else np.zeros((OH, OW), np.uint8)
        # contour overlays
        for m, col in ((a, (0, 0, 255)), (c, (0, 255, 0))):
            cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, col, 1)
        cx_, cy_ = int(r[j, 2]) or OW // 2, int(r[j, 3]) or OH // 2
        x0 = int(np.clip(cx_ - 260, 0, OW - 520)); y0 = int(np.clip(cy_ - 480, 0, OH - 960))
        t = cv2.resize(im[y0:y0 + 960, x0:x0 + 520], (208, 384), interpolation=cv2.INTER_AREA)
        cv2.putText(t, str(j) + ("*" if j in fl else ""), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); tiles.append(t)
    per = 30; k = 0
    for s0 in range(0, len(tiles), per):
        part = tiles[s0:s0 + per]; part += [np.zeros_like(tiles[0])] * (per - len(part))
        rows = [np.hstack(part[i * 10:(i + 1) * 10]) for i in range(3)]; cv2.imwrite(str(W / f"mask_sheet_{k}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); k += 1
    print("[sheets]", k, "sheets,", len(sel), "frames")
if __name__ == "__main__": {"refine": refine, "cols": cols, "qa": qa, "qa_final": qa_final, "sheets": sheets}[sys.argv[1]]()

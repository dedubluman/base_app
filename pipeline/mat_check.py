"""Checks for the MatAnyone alpha: flow-warped IoU against both neighbours (drift detector), runs of low frames,
mask presence, and the ONE QC image (2x3 grid, raw frame + 1 px cyan alpha=0.5 outline).
    python -m pipeline.mat_check --iou [--src masks_mat]      python -m pipeline.mat_check --grid f0,f8,f16,f93,f112,f130"""
import argparse, json
import numpy as np, cv2
from .common import *

LR = 4
CW, CH = FULL_W // LR, FULL_H // LR


def gray_lr():
    p = WORK / "seg" / "gray_lr.npy"
    if p.exists():
        return np.load(p)
    G = np.zeros((N_FRAMES, CH, CW), np.uint8)
    for i in range(N_FRAMES):
        g = cv2.resize(luma(load16(DEN16 / f"{i:04d}.png")).astype(np.float32), (CW, CH), interpolation=cv2.INTER_AREA)
        G[i] = np.clip(g * 255 + 0.5, 0, 255).astype(np.uint8)
    p.parent.mkdir(exist_ok=True); np.save(p, G)
    return G


def lr_alpha(src, i):
    a = cv2.imread(str(WORK / src / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(a, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def warp_to(Aj, fl):
    h, w = Aj.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(Aj, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def iou_report(src="masks_mat", frames=None, guided=False):
    G = gray_lr()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0); dis.setPatchSize(12); dis.setPatchStride(4); dis.setVariationalRefinementIterations(10)
    frames = list(range(N_FRAMES)) if frames is None else frames
    A = {i: lr_alpha(src, i) for i in range(N_FRAMES)}
    if guided:   # flow estimated on 0.5 luma + 0.5 blurred matte (shape-aligned), isolates mask consistency from flow noise
        G = np.stack([np.clip(0.5 * G[i] + 0.5 * 255 * cv2.GaussianBlur(A[i], (0, 0), 3), 0, 255).astype(np.uint8) for i in range(N_FRAMES)])
    res = {}
    for i in frames:
        v = []
        for j in (i - 1, i + 1):
            if 0 <= j < N_FRAMES:
                v.append(iou(A[i] > 0.5, warp_to(A[j], dis.calc(G[i], G[j], None)) > 0.5))
        res[i] = float(np.mean(v)); res[(i, "min")] = float(np.min(v))
    return res, {i: float(A[i].sum() * LR * LR) for i in A}


def low_runs(iou_by_frame, thr=0.9, run=3):
    fr = sorted(k for k in iou_by_frame if isinstance(k, int))
    runs, cur = [], []
    for i in fr:
        if iou_by_frame[i] < thr:
            cur.append(i)
        else:
            if len(cur) >= run: runs.append((cur[0], cur[-1]))
            cur = []
    if len(cur) >= run: runs.append((cur[0], cur[-1]))
    return runs


def grid(frames, src="masks_mat", out=WORK / "mat_qc_grid.jpg", tile=640):
    tiles = []
    for f in frames:
        a = cv2.imread(str(WORK / src / f"{f:05d}.png"), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(a > 127)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        s = int(1.12 * max(x1 - x0, y1 - y0)); s = min(s, FULL_H)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        X0 = int(min(max(cx - s // 2, 0), FULL_W - s)); Y0 = int(min(max(cy - s // 2, 0), FULL_H - s))
        rgb = load16(SRC16 / f"{f:04d}.png")[Y0:Y0 + s, X0:X0 + s]
        im = cv2.resize(np.clip(rgb * 1.15, 0, 1), (tile, tile), interpolation=cv2.INTER_AREA if s > tile else cv2.INTER_CUBIC)
        al = cv2.resize(a[Y0:Y0 + s, X0:X0 + s].astype(np.float32) / 255, (tile, tile), interpolation=cv2.INTER_CUBIC)
        m = (al > 0.5).astype(np.uint8)
        edge = (m > 0) & ~(cv2.erode(m, np.ones((3, 3), np.uint8)) > 0)
        u8 = (im * 255 + 0.5).astype(np.uint8).copy(); u8[edge] = (0, 255, 255)
        cv2.putText(u8, f"f{f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(u8)
    cols = 3
    sheet = np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)
    cv2.imwrite(str(out), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", out, sheet.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou", action="store_true")
    ap.add_argument("--src", default="masks_mat")
    ap.add_argument("--guided", action="store_true")
    ap.add_argument("--grid", default=None)
    a = ap.parse_args()
    if a.iou:
        r, area = iou_report(a.src, guided=a.guided)
        fr = sorted(k for k in r if isinstance(k, int))
        v = np.array([r[i] for i in fr])
        print(f"[{'matte-guided' if a.guided else 'pure-luma'}] flow-warped IoU: mean {v.mean():.3f} min {v.min():.3f} (f{fr[int(v.argmin())]}) | <0.9: {[i for i in fr if r[i] < 0.9]} | runs>=3 below 0.9: {low_runs(r)}")
        (WORK / "mat" / ("iou_guided.json" if a.guided else "iou.json")).write_text(json.dumps({str(i): r[i] for i in fr}))
    if a.grid:
        grid([int(x.lstrip("f")) for x in a.grid.split(",")], a.src)


if __name__ == "__main__":
    main()

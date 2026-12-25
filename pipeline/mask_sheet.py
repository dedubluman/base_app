"""Contact sheet of diver close-ups: 1 px outlines (cyan = detector text+box, magenta = interactive with negative points) beside the part map; prints numbers.
   python -m pipeline.mask_sheet f0,f1,... out.jpg [--alpha]   (--alpha: outline of the final alpha instead)"""
import sys
import numpy as np, cv2
from .common import *
from . import plan as PL
from .sam_frames import PARTS, stretch, bbox_src
COL = np.array([(255, 170, 120), (60, 90, 255), (255, 230, 0), (255, 0, 255), (0, 255, 120), (140, 70, 20), (255, 0, 0)], np.float32)
TW, TH = 400, 430


def up(p, w, h): return cv2.resize(p.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_CUBIC)


def tile(im, txt):
    s = min(TW / im.shape[1], TH / im.shape[0]); t = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); o = np.zeros((TH, TW, 3), np.uint8); o[:t.shape[0], (TW - t.shape[1]) // 2:(TW - t.shape[1]) // 2 + t.shape[1]] = t
    cv2.putText(o, txt, (6, TH - 8), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA); return o


def outline(im, m, c, s):
    big = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA); M = (cv2.resize(m, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR) > .5).astype(np.uint8); cs, _ = cv2.findContours(M, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(big, cs, -1, c, 1); return big


if __name__ == "__main__":
    fr = [int(x) for x in sys.argv[1].split(",")]; tiles = []; alpha = "--alpha" in sys.argv
    for i in fr:
        z = np.load(WORK / "sam" / f"{i:04d}.npz"); cb = z["cb"]; r = PL.roi(i); c = load16(WORK / "roi" / f"{i:04d}.png")[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]; im = stretch(c); h, w = im.shape[:2]; s = min(TW / w, TH / h)
        if "det" not in z: tiles += [tile(im, f"t{i / PL.FPS:.1f} EMPTY {float(z['score']):.2f}")] * 2; print(i, "empty, score", float(z["score"])); continue
        d, q = up(z["det"], w, h), up(z["ref"], w, h); iou = ((d > .5) & (q > .5)).sum() / max(((d > .5) | (q > .5)).sum(), 1); b = PL.box_at(i); bb = bbox_src(z["det"] / 255., cb); b2 = bbox_src(z["ref"] / 255., cb) if (z["ref"] > 127).any() else bb * 0
        if alpha:
            a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0)[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]].astype(np.float32) / 255; o = outline(im, a, (0, 255, 255), s)
        else: o = outline(im, d, (0, 255, 255), s); o2 = outline(im, q, (255, 0, 255), s); k = (o2 == (255, 0, 255)).all(-1); o[k] = (255, 0, 255)
        for x, y in z["neg"]: cv2.drawMarker(o, (int(x * o.shape[1]), int(y * o.shape[0])), (255, 40, 40), cv2.MARKER_TILTED_CROSS, 10, 2)
        pm = np.stack([up(z[f"p{k}"], w, h) for k in range(7)], 0); lab = pm.argmax(0); v = pm.max(0) > .5; ov = im.astype(np.float32); ov[v] = .45 * ov[v] + .55 * COL[lab[v]]
        tiles += [tile(o, f"t{i / PL.FPS:.1f} f{i} s{float(z['score']):.2f} IoU{iou:.2f}"), tile(ov.astype(np.uint8), " ".join(f"{n[:4]}{(z[f's{k}'].max() if len(z[f's{k}']) else 0):.1f}" for k, n in enumerate(PARTS)))]
        print(f"f{i} t{i / PL.FPS:.1f} score {float(z['score']):.2f} n {int(z['n'])} det/ref IoU {iou:.3f} | area det {int((d > .5).sum())} ref {int((q > .5).sum())} | bbox-user box {np.round(bb - b).astype(int).tolist()} ref {np.round(b2 - b).astype(int).tolist()} | parts " + " ".join(f"{n[:5]}:{int((pm[k] > .5).sum())}" for k, n in enumerate(PARTS)))
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    sh = np.concatenate([np.concatenate(tiles[j:j + 4], 1) for j in range(0, len(tiles), 4)], 0); cv2.imwrite(sys.argv[2], sh[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(sh.shape)

#!/usr/bin/env python3
"""Diagnostic overlays: raw SAM parts and/or final skin alpha on selected frames."""
import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa

COL = {"person": (255, 220, 0), "hair": (0, 255, 0), "snorkel": (255, 0, 0), "flipper": (255, 0, 255), "watch": (0, 120, 255), "shorts": (255, 255, 255)}  # RGB


def soft(sub, i, shape, root):
    m = cv2.imread(str(root / sub / f"{i:05d}.png"), 0)
    return np.zeros(shape, np.float32) if m is None else m.astype(np.float32) / 255


def panel(i, mode, width=360):
    img = cv2.cvtColor(cv2.imread(str(frame_path(i))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    H, W = img.shape[:2]
    ov = img.copy()
    if mode == "raw":
        for n, c in COL.items():
            m = soft(n, i, (H, W), WORK / "raw")
            ov = ov * (1 - 0.45 * m[..., None]) + 0.45 * m[..., None] * (np.array(c, np.float32) / 255)
            cs, _ = cv2.findContours((m >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            o8 = (ov * 255).astype(np.uint8); cv2.drawContours(o8, cs, -1, c, 1); ov = o8.astype(np.float32) / 255
    else:
        a = soft("skin_alpha", i, (H, W), WORK / "masks")
        ov = ov * (1 - 0.55 * a[..., None]) + 0.55 * a[..., None] * np.array([1, 0.15, 0.55], np.float32)
        cs, _ = cv2.findContours((a >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        o8 = (ov * 255).astype(np.uint8); cv2.drawContours(o8, cs, -1, (255, 255, 0), 1); ov = o8.astype(np.float32) / 255
    # crop around the person
    pm = soft("person", i, (H, W), WORK / ("raw" if mode == "raw" else "masks")) >= 0.5
    ys, xs = np.nonzero(pm)
    if len(ys) > 50:
        pad = 40
        y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad), max(0, xs.min() - pad), min(W, xs.max() + pad)
    else:
        y0, y1, x0, x1 = 0, H, 0, W
    c = cv2.cvtColor((np.clip(ov[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    sc = width / max(c.shape[:2])
    c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    cv2.putText(c, str(i), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    out = np.zeros((width, width, 3), np.uint8); out[:c.shape[0], :c.shape[1]] = c
    return out


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    frames = [int(v) for v in sys.argv[3].split(",")]
    cols = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    ps = [panel(i, mode) for i in frames]
    while len(ps) % cols: ps.append(np.zeros_like(ps[0]))
    rows = [np.concatenate(ps[r * cols:(r + 1) * cols], 1) for r in range(len(ps) // cols)]
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])

#!/usr/bin/env python3
"""The two review images: (1) contact sheet of 8 evenly spaced output frames with the alpha outline,
(2) reference vs result for both matched frames.   python -m fishgrade.s8_sheets {contact|compare}"""
import sys

import cv2
import numpy as np

from fishgrade import grade, look
from fishgrade.common import *  # noqa

RW, RH = 1060, 927


def contact(out=WORK / "sheet_contact.jpg", tw=360):
    d = np.load(WORK / "sheet_frames.npz")
    th = int(tw * 16 / 9)
    tiles = []
    for k, rgb, al in zip(d["k"], d["rgb"], d["alpha"]):
        cs, _ = cv2.findContours((al > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        big = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        cv2.drawContours(big, cs, -1, (0, 255, 80), 2, cv2.LINE_AA)
        t = cv2.resize(big, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"out {k} ({k / 30:.1f}s)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("contact sheet", out, sheet.shape)


def compare(out=WORK / "sheet_compare.jpg", w=700):
    lk = look.Look.load(WORK / "look.npz")
    ctx = np.load(WORK / "dehaze_ctx.npz")
    rows = []
    for name, f in (("rocks", 134), ("sand", 12)):
        ref = cv2.imread(str(REFS[name]))
        img = load_frame_f32(f)
        a = cv2.imread(str(MASK_DIR / "alpha" / f"{f:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
        base = grade.base_correct(img, ctx["A"][f], ctx["T"][f], (0, 0, W, H))
        res = lk.apply(base, a, (0, 0, W, H))
        res = cv2.cvtColor(cv2.resize(res, (RW, RH), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        res8 = np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8)
        h = int(w * RH / RW)
        tiles = [cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(res8, (w, h), interpolation=cv2.INTER_AREA)]
        for t, lab in zip(tiles, (f"ref_{name} (yours)", f"result, frame {f}")):
            cv2.putText(t, lab, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("compare sheet", out)


if __name__ == "__main__":
    {"contact": contact, "compare": compare}[sys.argv[1]]()

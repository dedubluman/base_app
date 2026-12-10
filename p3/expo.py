"""per-frame water mean luma of the ORIGINAL (measurement only, 270 px wide) -> p3/exposure.json"""
import sys, json; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from pathlib import Path
from shades.io import probe, iter_frames
from p3.rd import mask
SRC = Path("/home/user/base_app/inputs/column.mov"); info = probe(SRC); K = np.array([.2126, .7152, .0722], np.float32)
m = []
for i, fr in enumerate(iter_frames(SRC, info, scale_w=270)):
    h, w = fr.shape[:2]; al = np.zeros((h, w), bool)
    for n in ("column", "sculpt_r", "sculpt_ul", "amph_l", "pile"):
        a = mask(n, i, size=(w, h)); al |= (a > .5) if a is not None else False
    wt = ~(cv2.dilate(al.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0)
    m.append(float((fr @ K)[wt].mean()))
m = np.array(m); json.dump(dict(m=m.tolist(), M=float(m.mean())), open("/home/user/base_app/p3/exposure.json", "w")); print(m.mean(), m.std() / m.mean())

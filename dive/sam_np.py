"""numpy-only helpers shared by the SAM stage, the merge and the QA"""
import numpy as np, cv2
from pipeline.common import *
FPS = 15.
PARTS = ["skin", "white shorts", "flipper", "swim fin", "snorkel mask", "snorkel", "hair", "watch", "strap", "black pole", "hand"]
CLOSE = ["person", "skin", "swim shorts", "flipper", "diving mask", "snorkel", "hair", "wristwatch", "selfie stick"]


BOX = np.array([[float(v) for v in l.replace(",", " ").split()] for l in """.8 1332,112,2824,1972|1. 1376,220,2896,1932|1.4 1436,356,2984,1976|1.73 1468,400,3008,1940|2. 1284,448,2948,1936|2.53 1212,556,2800,2204|3. 1392,560,2756,2096|3.47 1408,520,2884,2080|4. 1468,540,3036,2024|4.53 1464,564,2984,2192|5. 1376,584,2880,2140|5.47 1376,588,2792,2188|6. 1516,548,2880,2100|6.53 1648,560,2932,2148|7. 1696,608,2908,2128|8. 1536,664,2652,2304|8.53 1484,652,2652,2376|9.07 1444,700,2616,2484|9.6 1344,744,2560,2760|10.13 1296,720,2760,2568|10.67 1312,780,2412,2552|11.2 1308,816,2412,2836|11.73 1384,856,2636,2792|12.27 1284,904,2508,3008|12.8 1272,952,2448,2744|13.33 1288,916,2412,2812|13.87 1300,916,2400,2908|14.4 1308,976,2404,2808|14.93 1036,968,2448,2964|15.47 932,904,2476,2904|16. 1088,836,2344,2948|16.53 1028,772,2400,2968|17.07 812,632,2400,2732|17.2 680,524,2392,2716""".split("|")])
def box_at(i): return np.array([np.interp(i / FPS, BOX[:, 0], BOX[:, k]) for k in (1, 2, 3, 4)])


JOIN = dict(zip(PARTS, (.45, .35, .45, .45, .4, .36, .4, .25, .27, .35, .5)))


def water(lab, un, grow=7):
    """local water Lab diffused from outside the mask -> distance of every pixel to it"""
    o = (cv2.dilate(un.astype(np.uint8), np.ones((grow, grow), np.uint8)) == 0).astype(np.float32); P = np.zeros_like(lab); done = np.zeros(o.shape, bool)
    for s in (4, 10, 24, 60, 140): n = cv2.GaussianBlur(o, (0, 0), s); q = ~done & (n > .08); P[q] = (cv2.GaussianBlur(lab * o[..., None], (0, 0), s) / np.maximum(n, 1e-4)[..., None])[q]; done |= q
    return P, np.linalg.norm(lab - P, axis=2)


def src(i, den=True):
    f = WORK / "den" / f"{i:04d}.png"
    return load16(f if den and f.exists() else WORK / "raw" / f"{i:04d}.png")



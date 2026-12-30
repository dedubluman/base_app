"""pale-line test. ring(): median L 0-2 px outside the shell minus the higher of the two sides (4-6 px inside, 8-14 px outside), the limit is 1; also with the outline moved by -2..+3 px, because another mask will not sit on the same pixel. ridge(): share of the outline where L within 3 px is more than 5 above both sides locally"""
from shell.base import *
from shell.masks import lab, sdf
def ring(L, d):
    md = lambda a, b: (lambda v: float(np.median(v)) if v.size > 20 else np.nan)(L[(d > a) & (d <= b)])
    return [round(md(-2.3 - o, -.5 - o) - np.nanmax([md(3.5 - o, 6 - o), md(-14 - o, -7.5 - o)]), 1) for o in (0, -2, -1, 1, 2, 3)]
def ridge(L, d):
    L = blur(L, .7); nb = lambda a, b: (lambda m: (blur(L * m, 5) / np.maximum(blur(m, 5), 1e-3), blur(m, 5) > .01))(((d > a) & (d <= b)).astype(np.float32)); (i, a), (o, b), (e, c) = nb(4, 9), nb(-14, -7), nb(-3.2, 1.2); q = (np.abs(d) <= 1.1) & a & b & c; v = (e - np.maximum(i, o))[q]; return round(float((v > 5).mean()), 3), round(float(np.percentile(v, 95)), 1)
def contour(L, d):
    """mean step of L across the outline (3 px each side): a hard contour line shows as a dip or step"""
    md = lambda a, b: float(np.median(L[(d > a) & (d <= b)])); return [round(md(a, b), 1) for a, b in ((10, 20), (6, 10), (3, 6), (0, 3), (-3, 0), (-6, -3), (-10, -6), (-20, -10))]

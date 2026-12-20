"""Flow-warp-error artifact check for the interpolated (slow-motion) frames.
For every RIFE frame I_t between graded frames I_0, I_1: estimate DIS flow I_t->I_0 and I_t->I_1 (independent of RIFE), warp both into
I_t and take the per-pixel min of the two residuals (occlusions only fail one side).  An artifact = a local patch where BOTH fail.
Baseline = the same measure on real consecutive frame pairs (I_{i+1} predicted from I_i).  Usage: python pipeline/s8_check.py"""
import sys
sys.path.insert(0, '/home/user/base_app/pipeline')
import numpy as np, cv2
from common import WORK, load_json, save_json
GR = WORK/'graded'; SL = WORK/'slow'
S = 0.5
def g(a):
    y = (a[..., 0]*0.2126 + a[..., 1]*0.7152 + a[..., 2]*0.0722).astype(np.float32)
    return cv2.resize(y, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
def ld(p): return np.load(p).astype(np.float32)/65535.0
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def warp(img, fl):
    h, w = img.shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx+fl[..., 0], yy+fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def u8(y): return np.clip(y*255*3.0, 0, 255).astype(np.uint8)       # contrast-stretch the dark grade for flow estimation
def metric(It, I0, I1):
    a, b, c = g(It), g(I0), g(I1)
    f0 = dis.calc(u8(a), u8(b), None); f1 = dis.calc(u8(a), u8(c), None)
    r = np.minimum(np.abs(a-warp(b, f0)), np.abs(a-warp(c, f1)))
    r = cv2.GaussianBlur(r, (0, 0), 3.0)
    return float(np.percentile(r, 99.5)), float((r > 0.02).mean()), r
def metric_pair(Ia, Ib):
    a, b = g(Ib), g(Ia)
    f = dis.calc(u8(a), u8(b), None); r = cv2.GaussianBlur(np.abs(a-warp(b, f)), (0, 0), 3.0)
    return float(np.percentile(r, 99.5)), float((r > 0.02).mean())

def roi_p99(r, w):
    w = cv2.resize(w, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA) > 0.05
    return float(np.percentile(r[w], 99)) if w.sum() > 50 else 0.0

if __name__ == '__main__':
    meta = load_json(WORK/'slow_meta.json')
    base = []                                          # real frames predicted from BOTH neighbours (same estimator, same min rule)
    for i in range(1, 74, 2):
        _, _, r = metric(ld(GR/f'{i:03d}.npy'), ld(GR/f'{i-1:03d}.npy'), ld(GR/f'{i+1:03d}.npy'))
        w = np.load(GR/f'w_{i:03d}.npy').astype(np.float32)/255.0
        base.append((float(np.percentile(r, 99.5)), roi_p99(r, w)))
    base = np.array(base); print('baseline real triplets: global p99.5 median %.4f max %.4f | subject-ROI p99 median %.4f max %.4f' % (np.median(base[:, 0]), base[:, 0].max(), np.median(base[:, 1]), base[:, 1].max()))
    rows = []
    for m in meta:
        if not m['kind'].startswith('rife') and m['kind'] != 'xfade': continue
        k = m['k']; i0 = m['i']
        p995, fr, r = metric(ld(SL/f'{k:03d}.npy'), ld(GR/f'{i0:03d}.npy'), ld(GR/f'{i0+1:03d}.npy'))
        w = np.load(SL/f'w_{k:03d}.npy').astype(np.float32)/255.0
        rows.append((k, p995, roi_p99(r, w)))
    a = np.array([r[1] for r in rows]); b = np.array([r[2] for r in rows])
    thr_p, thr_r = base[:, 0].max(), base[:, 1].max()
    flagged = [r[0] for r in rows if r[1] > thr_p or r[2] > thr_r]
    print(f'interpolated frames checked {len(rows)}: global p99.5 median {np.median(a):.4f} max {a.max():.4f} (thr {thr_p:.4f}) | subject-ROI p99 median {np.median(b):.4f} max {b.max():.4f} (thr {thr_r:.4f})')
    print('flagged:', flagged)
    save_json(WORK/'slow_flags.json', dict(flagged=flagged, thr_ratio=1e9, thr_loc=1e9, rows=rows, base=base.tolist()))

"""Motion-compensated temporal denoise at output size: the neighbours, seen through the camera of the middle picture, are laid on it along the optical flow and averaged
where they agree. Bubbles, particles and edges that disagree keep only the middle picture, so nothing smears. Then compression blotches in the chroma are smoothed along the luma."""
import numpy as np, cv2
K = np.array([.2126, .7152, .0722], np.float32)
luma = lambda x: (x @ K).astype(np.float32)
box = lambda a, r: cv2.boxFilter(a, -1, (2*r+1,)*2, borderType=cv2.BORDER_REFLECT)

def small(x, s): y = cv2.resize(cv2.GaussianBlur(luma(x), (0, 0), 1.2), (x.shape[1]//s, x.shape[0]//s), interpolation=cv2.INTER_AREA); return np.clip(y*255+.5, 0, 255).astype(np.uint8)

def temporal(c, near, s=2, tau=None):
    """c: middle picture, near: [(distance in frames, picture)] -> cleaned picture, robust scale used"""
    h, w = c.shape[:2]; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); d0 = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); cs, cb = small(c, s), cv2.GaussianBlur(c, (0, 0), 1.); acc, n = c.copy(), np.ones((h, w, 1), np.float32); T = []
    for k, z in near:
        f = cv2.resize(d0.calc(cs, small(z, s), None), (w, h), interpolation=cv2.INTER_LINEAR)*float(s); z = cv2.remap(z, X+f[..., 0], Y+f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); d = np.abs(cv2.GaussianBlur(z, (0, 0), 1.)-cb).max(2)
        t = tau or float(np.clip(4*np.median(d[::4, ::4]), .008, .03)); T.append(t); v = ((1., .85, .7)[abs(k)-1]*np.exp(-(cv2.dilate(d, np.ones((5, 5), np.uint8))/t)**2))[..., None].astype(np.float32); acc += v*z; n += v
    return acc/n, float(np.mean(T)) if T else 0.

def chroma(x, r=9, e=.02):
    """colour differences smoothed along the luma: takes out 4:2:0 and macroblock blotches, which the red lift of the skin would magnify"""
    y = luma(x); m = box(y, r); v = box(y*y, r)-m*m; o = np.empty_like(x)
    for j in (0, 2): p = x[..., j]-y; q = box(p, r); a = (box(y*p, r)-m*q)/(v+e*e); o[..., j] = y+box(a, r)*y+box(q-a*m, r)
    o[..., 1] = (y-.2126*o[..., 0]-.0722*o[..., 2])/.7152; return np.clip(o, 0, 1)

def clean(c, near): x, t = temporal(c, near); return chroma(x), t

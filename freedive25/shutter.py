"""Motion blur for the fast parts: the graded centre picture is smeared along the optical flow to its two neighbours. No neighbour has to be masked or
graded, the diver's edge stays clean, and there are no double edges (a plain mean of three frames leaves samples up to 23 px apart)."""
import numpy as np, cv2
lin = lambda v: np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4).astype(np.float32)
enc = lambda v: np.where(v <= .0031308, v*12.92, 1.055*np.maximum(v, 1e-9)**(1/2.4)-.055).astype(np.float32)

def flow(a, b, size):
    """dense motion a -> b (small gray uint8 pictures), scaled to the output size (w, h); smoothed, it is only a blur direction"""
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None); f = cv2.GaussianBlur(cv2.medianBlur(f, 5), (0, 0), 2); return cv2.resize(f, size, interpolation=cv2.INTER_LINEAR)*np.float32(size[0]/a.shape[1])

def shutter(graded, now, before, after, step, angle=.4, gap=1.5, most=48):
    """graded: finished RGB picture i of the virtual camera; now, before, after: gray uint8 of the raw frames i, i-1, i+1 at a quarter of that size, each seen through the camera
    of its own moment; step: source frames per output frame; angle .5 would be a 180 degree shutter"""
    h, w = graded.shape[:2]; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); L = lin(graded); F = [flow(now, z, (w, h)) for z in (before, after)]; r = step*angle/2; o = L.copy()
    n = int(np.clip(np.ceil(2*r*max(np.percentile(np.linalg.norm(f[::4, ::4], axis=2), 98) for f in F)/2/gap), 1, most//2))
    for f in F:
        for k in range(1, n+1): d = f*np.float32(r*k/n); o += cv2.remap(L, X+d[..., 0], Y+d[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return enc(o/(2*n+1))

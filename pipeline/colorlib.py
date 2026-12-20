"""Colour tools: dehaze, clarity, polynomial-in-Lab -> 3D LUT, LUT apply (numba), dE2000, vignette/glow model."""
import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
import numba as nb
from skimage.color import deltaE_ciede2000

# ---------- base corrections ----------
def estimate_airlight(frames_water):
    """frames_water: list of (HxWx3 float32 small image, water bool mask). Background light = colour of the haziest
    (brightest dark-channel) open water, one global value."""
    vals=[]
    for img, wm in frames_water:
        dc = img[...,1:].min(-1); sel = wm & (dc >= np.quantile(dc[wm], 0.9))
        vals.append(np.median(img[sel], axis=0))
    return np.median(np.array(vals), axis=0).astype(np.float32)

def dehaze(img, A, scale, omega=0.55, tmin=0.45, patch=15, gf_r=60, gf_eps=1e-3):
    """Underwater-aware dark-channel prior: haze estimate from G/B (red carries no haze signal underwater),
    guided-filter-refined transmission, clamped. img float32 RGB [0,1] at working scale."""
    n = img/np.maximum(A,1e-3)
    dark = np.minimum(n[...,1], n[...,2])
    k = max(3, int(round(patch*scale)) | 1)
    dark = cv2.erode(dark, np.ones((k,k),np.uint8))
    t = 1 - omega*np.clip(dark,0,1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    r = max(4, int(round(gf_r*scale)))
    t = cv2.ximgproc.guidedFilter(gray, t.astype(np.float32), r, gf_eps)
    t = np.clip(t, tmin, 1.0)[...,None]
    J = (img - A)/t + A
    return np.clip(J, 0, 1.2)

def clarity(img, scale, w_map, radius4k=60, amount=0.9, eps=2e-3):
    """Local contrast on L* with a large-radius guided-filter base, midtone-weighted, spatially weighted by w_map (0..1)."""
    lab = srgb_to_lab(np.clip(img,0,1)); L = lab[...,0]/100.0
    r = max(4, int(round(radius4k*scale)))
    base = cv2.ximgproc.guidedFilter(L.astype(np.float32), L.astype(np.float32), r, eps)
    detail = L - base
    mid = np.exp(-((base-0.45)/0.30)**2)           # weight towards midtones
    L2 = L + amount*w_map*mid*detail
    lab[...,0] = np.clip(L2,0,1)*100.0
    return np.clip(lab_to_srgb(lab),0,1)

def gentle_s(img, k=0.20):
    x = np.clip(img,0,1); return x + k*(x*x*(3-2*x) - x)

# ---------- polynomial Lab fit -> LUT ----------
def poly_terms(lab, deg=3):
    L=lab[:,0]/100.0; a=lab[:,1]/100.0; b=lab[:,2]/100.0
    cols=[np.ones_like(L)]
    for d in range(1,deg+1):
        for i in range(d+1):
            for j in range(d+1-i):
                k=d-i-j
                cols.append(L**i * a**j * b**k)
    return np.stack(cols,1)

def fit_poly(src_lab, dst_lab, deg=3, lam=1e-3, w=None):
    X = poly_terms(src_lab,deg); Y = dst_lab.copy()
    if w is not None: X = X*w[:,None]**0.5; Y = Y*w[:,None]**0.5
    A = X.T@X + lam*np.eye(X.shape[1])*len(X)/1000.0
    return np.linalg.solve(A, X.T@Y)

def grid_rgb(n=33):
    g = np.linspace(0,1,n,dtype=np.float32); r,gg,b = np.meshgrid(g,g,g,indexing='ij')
    return np.stack([r,gg,b],-1)            # [R,G,B,3]

def bake_lut(coef, deg, n=33, sample_hull=None, tau=14.0, global_coef=None):
    """Evaluate polynomial on an RGB grid -> LUT[R,G,B,3] (output RGB, float32).
    Outside the colours seen when fitting, blend towards the global polynomial (stability)."""
    grid = grid_rgb(n).reshape(-1,3)
    lab = srgb_to_lab(grid.reshape(-1,1,3)).reshape(-1,3)
    out = poly_terms(lab,deg)@coef
    if sample_hull is not None and global_coef is not None:
        from scipy.spatial import cKDTree
        d,_ = cKDTree(sample_hull).query(lab); w = np.exp(-(d/tau)**2)[:,None]
        out = w*out + (1-w)*(poly_terms(lab,deg)@global_coef)
    out[:,0]=np.clip(out[:,0],0,100)
    rgb = lab_to_srgb(out.reshape(-1,1,3).astype(np.float32)).reshape(n,n,n,3)
    return np.clip(rgb,0,1).astype(np.float32)

@nb.njit(parallel=True, fastmath=True, cache=True)
def _apply(img, lut, out):
    n = lut.shape[0]-1; H,W,_ = img.shape
    for y in nb.prange(H):
        for x in range(W):
            r = min(max(img[y,x,0],0.0),1.0)*n; g = min(max(img[y,x,1],0.0),1.0)*n; b = min(max(img[y,x,2],0.0),1.0)*n
            r0=min(int(r),n-1); g0=min(int(g),n-1); b0=min(int(b),n-1); fr=r-r0; fg=g-g0; fb=b-b0
            for c in range(3):
                c00=lut[r0,g0,b0,c]*(1-fb)+lut[r0,g0,b0+1,c]*fb
                c01=lut[r0,g0+1,b0,c]*(1-fb)+lut[r0,g0+1,b0+1,c]*fb
                c10=lut[r0+1,g0,b0,c]*(1-fb)+lut[r0+1,g0,b0+1,c]*fb
                c11=lut[r0+1,g0+1,b0,c]*(1-fb)+lut[r0+1,g0+1,b0+1,c]*fb
                out[y,x,c]=(c00*(1-fg)+c01*fg)*(1-fr)+(c10*(1-fg)+c11*fg)*fr

def apply_lut(img, lut):
    out = np.empty(img.shape, np.float32); _apply(np.ascontiguousarray(img,np.float32), np.ascontiguousarray(lut,np.float32), out); return out

def de2000(rgb_a, rgb_b):
    return deltaE_ciede2000(srgb_to_lab(rgb_a), srgb_to_lab(rgb_b))


def flatten(img, w_water, sigma_frac=0.2):
    """Remove the low-frequency spatial gradient of the open water (source lighting falloff) about its own mean: a smooth multiplicative
    field estimated by normalised convolution over water pixels only (objects excluded).  Preserves the frame's mean level (no
    exposure normalisation); the reference's vignette/light-pool is then imposed in output coordinates by the gain model."""
    h, w = img.shape[:2]; s = 8
    sm = cv2.resize(img, (max(2, w//s), max(2, h//s)), interpolation=cv2.INTER_AREA)
    Y = sm @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    m = cv2.resize(w_water.astype(np.float32), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA)
    sig = sigma_frac*max(sm.shape)
    num = cv2.GaussianBlur(Y*m, (0, 0), sig); den = cv2.GaussianBlur(m, (0, 0), sig)
    gm = float((Y*m).sum()/max(float(m.sum()), 1e-6))
    a = np.clip(den/0.15, 0, 1)
    LF = a*(num/np.maximum(den, 1e-6)) + (1-a)*gm
    shape = LF/max(float((LF*m).sum()/max(float(m.sum()), 1e-6)), 1e-6)
    shape = cv2.resize(shape.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return img/np.clip(shape, 0.25, 4.0)[..., None]

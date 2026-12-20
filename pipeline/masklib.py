"""Mask logits -> full-res refined masks, label map, soft alphas."""
import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
from scipy import ndimage as ndi
MASKS = WORK/'masks'
OBJ = {0:'diver', 101:'col_right', 102:'col_near', 103:'col_mid', 104:'amph_single', 105:'amph_pile', 106:'amph_small'}
CLS = {'diver':'diver','col_right':'columns','col_near':'columns','col_mid':'columns','amph_single':'amphorae','amph_pile':'amphorae','amph_small':'amphorae'}
LAB = {'water':0,'diver':1,'col_near':2,'col_mid':3,'col_right':4,'amph_single':5,'amph_pile':6,'amph_small':7}

def kf_logits(k, oid, scale=1920/288, path=None):
    """binary mask (1920x1680) of a point object -> 288x288 logit-like map (signed distance, in 288-cells)."""
    z = np.load(path or MASKS/'A'/f'kf{k:03d}.npz'); shp = z['shape']; ids = list(z['ids'])
    if oid not in ids: return None
    m = np.unpackbits(z['masks'], axis=-1)[..., :shp[-1]][ids.index(oid)].astype(np.uint8)
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, 5); d_out = cv2.distanceTransform(1-m, cv2.DIST_L2, 5)
    sd = (d_in - d_out*1.0) / scale          # >0 inside, in 288-cells
    return cv2.resize(sd.astype(np.float32), (288,288), interpolation=cv2.INTER_AREA) * 2.0   # ~logit units

def load_A(f, kfs=(13,37,61)):
    """-> {obj_id: 288x288 float32 logits} for diver (vg) and static objects (pt / keyframe binary)."""
    out = {}
    p = MASKS/'A'/f'vg{f:03d}.npz'
    if p.exists():
        z = np.load(p); ids = list(z['all_ids'])
        if 0 in ids: out[0] = z['logits'][ids.index(0)].astype(np.float32)
    p = MASKS/'A'/f'pt{f:03d}.npz'
    if p.exists():
        z = np.load(p); ids = list(z['all_ids'])
        for o in ids:
            if o in OBJ and o != 0: out[o] = z['logits'][ids.index(o)].astype(np.float32)
    sp = MASKS/'S'/f'st{f:03d}.npz'
    if sp.exists():                                # per-frame re-prompted static objects (s2_static.py) take precedence
        for o in OBJ:
            if o != 0:
                l = kf_logits(f, o, path=sp)
                if l is not None: out[o] = l
        return out
    if f in kfs:
        for o in OBJ:
            if o != 0 and o not in out:
                l = kf_logits(f, o)
                if l is not None: out[o] = l
    return out

def up(L288, w=W, h=H):
    return cv2.resize(L288, (w,h), interpolation=cv2.INTER_CUBIC)

def roi_from_logits(L288, thr=-2.0, pad=96):
    ys, xs = np.nonzero(L288 > thr)
    if len(xs)==0: return None
    sx, sy = W/288.0, H/288.0
    x0 = max(0, int(xs.min()*sx)-pad); x1 = min(W, int((xs.max()+1)*sx)+pad)
    y0 = max(0, int(ys.min()*sy)-pad); y1 = min(H, int((ys.max()+1)*sy)+pad)
    return x0,y0,x1,y1

def gf(guide, src, r, eps):
    return cv2.ximgproc.guidedFilter(np.ascontiguousarray(guide, np.float32), np.ascontiguousarray(src, np.float32), r, eps)

def refine_roi(prob_roi, guide_roi, r, eps, gain=1.0):
    q = gf(guide_roi, prob_roi, r, eps)
    return np.clip(q, 0, 1)

def keep_components(hard, min_keep_frac=0.02, merge_gap=40):
    """Return (cleaned mask with single connected instance, n_raw_components(>40px), stray_area)."""
    lab, n = ndi.label(hard)
    if n == 0: return hard, 0, 0
    areas = ndi.sum(hard, lab, range(1,n+1)); big = int((areas>40).sum())
    main = 1+int(np.argmax(areas))
    near = cv2.dilate((lab==main).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*merge_gap+1,2*merge_gap+1)))>0
    keep = (lab==main)
    for j in range(1,n+1):
        if j!=main and areas[j-1] >= min_keep_frac*areas[main-1] and (near & (lab==j)).any(): keep |= (lab==j)
    stray = float(areas.sum() - areas[keep[lab>0].astype(bool)[:0].size:0].sum()) if False else float(sum(areas[j-1] for j in range(1,n+1) if not (keep & (lab==j)).any()))
    if keep.sum() and (lab[keep]!=main).any():   # merged parts: close tiny gaps
        keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))>0
    return keep, big, stray

def fill_small_holes(m, max_area):
    inv = ~m; lab, n = ndi.label(inv)
    if n==0: return m, 0
    areas = ndi.sum(inv, lab, range(1,n+1))
    # background = component touching border
    border = set(np.unique(np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])))-{0}
    out = m.copy(); nbig=0
    for j in range(1,n+1):
        if j in border: continue
        if areas[j-1] <= max_area: out[lab==j] = True
        else: nbig += 1
    return out, nbig

def feather_alpha(hard, feather=3.0):
    h8 = hard.astype(np.uint8)
    d_in = cv2.distanceTransform(h8, cv2.DIST_L2, 5); d_out = cv2.distanceTransform(1-h8, cv2.DIST_L2, 5)
    sd = d_in - d_out + 0.0
    return np.clip(0.5 + sd/feather, 0, 1).astype(np.float32)


def classify_fill(D, g, small=700, s=0.25):
    """Enclosed background regions inside the diver mask. Tiny ones (<small px @4K) are filled. Larger ones are classified by
    image evidence at 1/4 res: a legitimate gap (between limbs) looks like the surrounding water, a spurious hole looks like the
    diver next to it.  Spurious holes are filled and counted.  Returns (mask, n_legit_gaps, n_spurious, spurious_area_px)."""
    inv = ~D; lab, n = ndi.label(inv)
    if n == 0: return D, 0, 0, 0
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))-{0}
    out = D.copy(); legit = spur = 0; sp_area = 0
    areas = ndi.sum(inv, lab, range(1, n+1))
    cand = [j for j in range(1, n+1) if j not in border]
    if not cand: return out, 0, 0, 0
    gs = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); L = cv2.cvtColor(np.ascontiguousarray(gs, np.float32), cv2.COLOR_RGB2Lab)
    Ds = cv2.resize(D.astype(np.uint8), (gs.shape[1], gs.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ring = cv2.dilate(Ds.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    ring &= ~(cv2.dilate(Ds.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    wcol = np.median(L[ring], axis=0) if ring.sum() > 50 else None
    for j in cand:
        a = areas[j-1]
        if a <= small: out[lab == j] = True; continue
        hs = cv2.resize((lab == j).astype(np.uint8), (gs.shape[1], gs.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        hs_in = cv2.erode(hs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if hs_in.sum() < 4: hs_in = hs
        if hs.sum() == 0 or wcol is None: out[lab == j] = True; spur += 1; sp_area += int(a); continue
        hcol = np.median(L[hs_in], axis=0)
        band = (cv2.dilate(hs.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & Ds & ~hs
        dcol = np.median(L[band], axis=0) if band.sum() > 10 else np.median(L[Ds], axis=0)
        dW = np.linalg.norm(hcol-wcol); dD = np.linalg.norm(hcol-dcol)
        smooth = float(L[hs_in][:, 0].std()) < 6.0                     # open water is featureless; diver texture is not
        flat = float(L[hs_in][:, 0].std()) < 1.0
        if dW < dD or (dW < 6.0 and smooth) or (dW < 9.0 and flat): legit += 1
        else: out[lab == j] = True; spur += 1; sp_area += int(a)
    return out, legit, spur, sp_area

"""Step 5: register references, fit per-region colour transforms (poly-in-Lab -> 33^3 LUT) + vignette/glow, validate dE2000."""
import sys, time
sys.path.insert(0,'/home/user/base_app/pipeline')
from colorlib import *
from s5_register import *
from scipy.optimize import least_squares
RS = RW/3840.0
FIT = WORK/'fit'; FIT.mkdir(exist_ok=True)
CLASSES = ['diver','columns','amphseabed','water']
DEG = 3

# ---------- registration ----------
def register(k, t):
    """ref k -> frame t. Feature homography on background, then ECC refine. Returns H (ref->frame grid, 3x3), aligned ref, stats."""
    rimg, rg = ref_gray(k); fimg, fg = frame_small(t)
    R = struct(cv2.GaussianBlur(rg,(0,0),1.2)); F_ = struct(fg)
    # ECC affine (global init), then homography refine
    cc0, W0 = ecc(R, F_, cv2.MOTION_AFFINE, iters=300, eps=1e-7)
    H0 = np.vstack([W0,[0,0,1]]).astype(np.float32)
    cc1, H1 = ecc(R, F_, cv2.MOTION_HOMOGRAPHY, init=H0, iters=500, eps=1e-8)
    if cc1 < cc0: H1 = H0; cc1 = cc0
    al = cv2.warpPerspective(rimg, H1, (RW,RH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return H1, al, dict(ecc_affine=cc0, ecc_homography=cc1)

def align_error(al, t, lab_small):
    """Residual displacement (px at ref scale) between aligned ref and frame structure maps (DIS flow) on background."""
    fimg, fg = frame_small(t); a = struct(cv2.cvtColor(al,cv2.COLOR_RGB2GRAY)); b = struct(fg)
    a8 = np.clip(a*40+128,0,255).astype(np.uint8); b8 = np.clip(b*40+128,0,255).astype(np.uint8)
    fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a8,b8,None)
    mag = np.linalg.norm(fl,axis=2)
    bg = (lab_small==0)
    ed = cv2.Canny(np.clip(b8,0,255),40,120)>0
    sel = ed & bg
    return dict(median_all=float(np.median(mag)), median_edges_bg=float(np.median(mag[sel])), p90_edges_bg=float(np.percentile(mag[sel],90)))

# ---------- regions ----------
def region_masks(l, er=4, halo=32):
    """l: label map on the ref/frame grid (0 water, 1 diver, 2-4 columns, 5-7 amphorae, 255 = classes disagree -> excluded)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*er+1,2*er+1))
    dv = cv2.erode((l==1).astype(np.uint8),k)>0
    co = cv2.erode(((l>=2)&(l<=4)).astype(np.uint8),k)>0
    am = cv2.erode(((l>=5)&(l<=7)).astype(np.uint8),k)>0
    allobj = (l>0).astype(np.uint8)
    near_am = cv2.dilate(((l>=5)&(l<=7)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*halo+1,2*halo+1)))>0
    seab = cv2.erode(((l==0)&near_am).astype(np.uint8),k)>0
    objd = cv2.dilate(allobj, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*halo+1,2*halo+1)))>0
    far = cv2.erode(((l==0)&(~objd)&(~near_am)).astype(np.uint8),k)>0
    return dict(diver=dv, columns=co, amphseabed=(am|seab), water=far)

# ---------- spatial gain ----------
def rad(shape):
    h,w = shape[:2]; yy,xx = np.mgrid[0:h,0:w].astype(np.float32); return np.sqrt(((xx-(w-1)/2)/(w/2))**2+((yy-(h-1)/2)/(h/2))**2)

def gain_field(p, shape, cxy, hd=None):
    """Vignette (even polynomial in the frame-normalised elliptical radius) x light pool (Gaussian, in frame-normalised units,
    centred on the subject + offset).  Everything is expressed in fractions of the frame, so the same look transfers from the
    4:3 reference framing to the 9:16 output framing."""
    c,v1,v2,a,sx,sy,ox,oy = p
    r = rad(shape); h,w = shape[:2]; yy,xx = np.mgrid[0:h,0:w].astype(np.float32)
    gx = cxy[0]+ox*w; gy = cxy[1]+oy*h
    g = c + v1*r**2 + v2*r**4 + a*np.exp(-(((xx-gx)/(sx*w))**2 + ((yy-gy)/(sy*h))**2))
    return np.exp(g)

def fit_gain(items, p0=None):
    """items: list of dict(ratio (HxW float, ref Y / lut-mapped Y), valid (bool), cxy, hd). Pooled non-linear LS."""
    ds = 4
    data = []
    for it in items:
        lr = np.log(np.clip(it['ratio'],1e-3,1e3)); lr = cv2.GaussianBlur(lr,(0,0),8)
        data.append((lr[::ds,::ds], it['valid'][::ds,::ds], it['cxy'], it['hd']))
    def resid(p):
        out=[]
        for lr,vm,cxy,hd in data:
            sh = (lr.shape[0]*ds, lr.shape[1]*ds)
            gf = np.log(gain_field(p, sh, cxy, hd))[::ds,::ds][:lr.shape[0],:lr.shape[1]]
            out.append(((lr-gf)[vm])*1.0)
        return np.concatenate(out)
    p0 = np.array([0,-0.5,-0.3,0.3,0.3,0.3,0,-0.05]) if p0 is None else p0
    lb = [-1.5,-4,-4,0.0,0.10,0.10,-0.4,-0.4]; ub = [1.5,0,0,1.5,0.7,0.7,0.4,0.4]
    sol = least_squares(resid, p0, bounds=(lb,ub), max_nfev=60)
    return sol.x, float(np.sqrt(np.mean(sol.fun**2)))

# ---------- base corrections wrapper ----------
def base_correct(img, scale, alpha_dc, A):
    x = dehaze(img, A, scale)
    wmap = (0.15 + 0.85*alpha_dc).astype(np.float32)
    x = clarity(x, scale, wmap)
    return np.clip(gentle_s(x, 0.15),0,1)

def estimate_A(frames=(0,37,74)):
    fw=[]
    for t in frames:
        f = cv2.resize(load_dn(t),(960,840),interpolation=cv2.INTER_AREA)
        lab = cv2.imread(str(WORK/f'masks/final/lab_{t:03d}.png'),cv2.IMREAD_GRAYSCALE)
        l = cv2.resize(lab,(960,840),interpolation=cv2.INTER_NEAREST)
        wm = cv2.erode(((l==0)).astype(np.uint8), np.ones((41,41),np.uint8))>0
        fw.append((f,wm))
    return estimate_airlight(fw)

def sample(regs_mask, S, D, nmax=60000, rng=np.random.default_rng(0)):
    idx = np.flatnonzero(regs_mask.ravel())
    if len(idx)>nmax: idx = rng.choice(idx, nmax, replace=False)
    return S.reshape(-1,3)[idx], D.reshape(-1,3)[idx]

def lut_for_region(Ss, Ds, Sg, Dg, deg=DEG):
    sl, dl = srgb_to_lab(Ss.reshape(-1,1,3)).reshape(-1,3), srgb_to_lab(Ds.reshape(-1,1,3)).reshape(-1,3)
    gl, gd = srgb_to_lab(Sg.reshape(-1,1,3)).reshape(-1,3), srgb_to_lab(Dg.reshape(-1,1,3)).reshape(-1,3)
    coef = fit_poly(sl, dl, deg); gcoef = fit_poly(gl, gd, deg)
    return bake_lut(coef, deg, 33, sample_hull=sl[::max(1,len(sl)//4000)], global_coef=gcoef)

def blend_regions(S, luts, alphas):
    out = np.zeros_like(S)
    for c in CLASSES: out += alphas[c][...,None]*apply_lut(S, luts[c])
    return out

def soft_alphas(l, sig=2.0):
    a = dict(diver=(l==1), columns=((l>=2)&(l<=4)), amphseabed=(l>=5))
    out = {k: cv2.GaussianBlur(v.astype(np.float32),(0,0),sig) for k,v in a.items()}
    near = cv2.dilate((l>=5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(65,65)))>0
    out['amphseabed'] = np.maximum(out['amphseabed'], cv2.GaussianBlur((near&(l==0)).astype(np.float32),(0,0),12))
    tot = out['diver']+out['columns']+out['amphseabed']
    sc = np.where(tot>1, 1/np.maximum(tot,1e-6), 1.0)
    for k in out: out[k] = out[k]*sc
    out['water'] = np.clip(1-(out['diver']+out['columns']+out['amphseabed']),0,1)
    return out

def Y(img): return img@np.array([0.2126,0.7152,0.0722],np.float32)

def main_fit(t1, t2, niter=4):
    A = estimate_A(); print('airlight', A.round(3))
    P = {}
    for k,t in ((1,t1),(2,t2)):
        H, al, st = register(k,t)
        l = cv2.resize(cv2.imread(str(WORK/f'masks/final/lab_{t:03d}.png'), cv2.IMREAD_GRAYSCALE),(RW,RH),interpolation=cv2.INTER_NEAREST)
        # SAM image-mode mask of the reference itself (warped to the frame grid): training pixels = where both agree on the class
        lr = cv2.imread(str(WORK/f'masks/ref/lab_ref{k}.png'), cv2.IMREAD_GRAYSCALE)
        lrw = cv2.warpPerspective(lr, H, (RW,RH), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        cls = lambda x: np.select([x==0, x==1, (x>=2)&(x<=4), (x>=5)&(x<=7)],[0,1,2,3],255)
        agree = cls(l)==cls(lrw)
        regs = region_masks(np.where(agree, l, 255).astype(np.uint8))
        fimg, _ = frame_small(t)
        alpha = soft_alphas(l)
        src = flatten(base_correct(fimg, RS, np.clip(alpha['diver']+alpha['columns'],0,1), A), alpha['water'])
        ae = align_error(al, t, l)
        # diver bbox/centre on ref grid
        ys,xs = np.nonzero(l==1); cxy = (float(xs.mean()), float(ys.mean())); hd = float(ys.max()-ys.min())
        P[k] = dict(t=t, src=src, ref=al, regs=regs, l=l, agree=float(agree.mean()), alpha=alpha, cxy=cxy, hd=hd, st=st, ae=ae)
        print(f'ref{k}->frame{t}: ECC affine {st["ecc_affine"]:.3f} homography {st["ecc_homography"]:.3f} | residual displacement (px @ref scale) median-all {ae["median_all"]:.2f}, bg-edges median {ae["median_edges_bg"]:.2f} p90 {ae["p90_edges_bg"]:.2f}')
    p = None; gain = {k: np.ones((RH,RW),np.float32) for k in P}
    for it in range(niter):
        luts={}
        Sg = np.concatenate([sample(np.ones((RH,RW),bool)&(P[k]['l']>=0), P[k]['src'], P[k]['ref']/gain[k][...,None], 40000)[0] for k in P])
        Dg = np.concatenate([sample(np.ones((RH,RW),bool)&(P[k]['l']>=0), P[k]['src'], P[k]['ref']/gain[k][...,None], 40000)[1] for k in P])
        for c in CLASSES:
            ss=[];dd=[]
            for k in P:
                s_,d_ = sample(P[k]['regs'][c], P[k]['src'], np.clip(P[k]['ref']/gain[k][...,None],0,1)); ss.append(s_); dd.append(d_)
            luts[c] = lut_for_region(np.concatenate(ss), np.concatenate(dd), Sg, np.clip(Dg,0,1))
        items=[]
        for k in P:
            mapped = blend_regions(P[k]['src'], luts, P[k]['alpha'])
            ratio = (Y(P[k]['ref'])+1e-3)/(Y(mapped)+1e-3)
            valid = np.ones((RH,RW),bool); valid[:6]=valid[-6:]=False; valid[:,:6]=valid[:,-6:]=False
            valid &= (Y(mapped)>0.01)
            items.append(dict(ratio=ratio, valid=valid, cxy=P[k]['cxy'], hd=P[k]['hd'])); P[k]['mapped']=mapped
        p, rms = fit_gain(items, p)
        for k in P: gain[k] = gain_field(p, (RH,RW), P[k]['cxy'], P[k]['hd']).astype(np.float32)
        tot=[]
        for k in P:
            out = np.clip(P[k]['mapped']*gain[k][...,None],0,1); tot.append(de2000(cv2.GaussianBlur(out,(0,0),1.0), cv2.GaussianBlur(P[k]['ref'],(0,0),1.0)).mean())
        print(f'iter {it}: gain-fit rms(log) {rms:.3f}  global dE2000 mean per ref {np.round(tot,2)}  gain params {np.round(p,3).tolist()}', flush=True)
    # final validation
    rep = {}
    for k in P:
        out = np.clip(P[k]['mapped']*gain[k][...,None],0,1); a_ = cv2.GaussianBlur(out,(0,0),1.0); b_ = cv2.GaussianBlur(P[k]['ref'],(0,0),1.0)
        de = de2000(a_, b_); P[k]['out']=out; P[k]['de']=de
        r = dict(global_=float(de.mean()))
        la, lb = srgb_to_lab(out), srgb_to_lab(P[k]['ref'])
        for c in CLASSES:
            m = P[k]['regs'][c]
            r[c] = dict(dE=float(de[m].mean()), dL=float((la[...,0]-lb[...,0])[m].mean()), da=float((la[...,1]-lb[...,1])[m].mean()), db=float((la[...,2]-lb[...,2])[m].mean()), n=int(m.sum()))
        rep[k]=r
    return dict(A=A, luts=luts, gain_p=p, P=P, rep=rep)

if __name__=='__main__':
    t1,t2 = int(sys.argv[1]), int(sys.argv[2])
    R = main_fit(t1,t2)
    for k,r in R['rep'].items():
        print(f'ref{k}: global dE2000 {r["global_"]:.2f} |', ' | '.join(f'{c} {r[c]["dE"]:.2f} (dL {r[c]["dL"]:+.1f} da {r[c]["da"]:+.1f} db {r[c]["db"]:+.1f})' for c in CLASSES))
    qs = [2,10,25,50,75,90,98]
    for k,P_ in R['P'].items():
        la, lb = srgb_to_lab(P_['out'])[...,0], srgb_to_lab(P_['ref'])[...,0]
        valid = np.ones((RH,RW),bool); valid[:6]=valid[-6:]=False; valid[:,:6]=valid[:,-6:]=False
        rows = [('global', valid)] + [(c, P_['regs'][c]) for c in CLASSES]
        for nm,m in rows:
            qa_, qb_ = np.percentile(la[m],qs), np.percentile(lb[m],qs)
            print(f'  ref{k} L* percentiles {nm:10s} ours {np.round(qa_,1).tolist()} ref {np.round(qb_,1).tolist()} max|d| {np.abs(qa_-qb_).max():.1f}')
    np.savez_compressed(FIT/'model.npz', A=R['A'], gain_p=R['gain_p'], **{f'lut_{c}':R['luts'][c] for c in CLASSES})

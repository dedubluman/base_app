"""Step 2b: SAM logits -> full-res (3840x3360) guide-filtered masks, hard label map, soft alphas, per-frame stats."""
import sys, time, multiprocessing as mp
sys.path.insert(0,'/home/user/base_app/pipeline')
from masklib import *
OUT = WORK/'masks'/'final'; OUT.mkdir(parents=True, exist_ok=True)
GF = dict(diver=(8,3e-4), col=(14,5e-4), amph=(12,1e-3))
SIG = 1.4   # logit sharpening before guided filter

def sig(L): return 1.0/(1.0+np.exp(-SIG*np.clip(L,-12,12)))

def refine_A(L288, guide, r, eps, pad=96):
    roi = roi_from_logits(L288, thr=-2.5, pad=pad)
    if roi is None: return None
    x0,y0,x1,y1 = roi
    Lf = up(L288); p = sig(Lf[y0:y1, x0:x1]); del Lf
    q = refine_roi(p, guide[y0:y1,x0:x1], r, eps)
    return (x0,y0,x1,y1), q

def refine_B(L288, win, guide, r, eps, pad=48):
    x0w,y0w,S = win
    Lw = cv2.resize(L288,(S,S),interpolation=cv2.INTER_CUBIC)
    ys,xs = np.nonzero(Lw>-2.5)
    if len(xs)==0: return None
    x0=max(0,xs.min()-pad); x1=min(S,xs.max()+1+pad); y0=max(0,ys.min()-pad); y1=min(S,ys.max()+1+pad)
    p = sig(Lw[y0:y1,x0:x1]); gx0,gy0=x0w+x0,y0w+y0
    q = refine_roi(p, guide[gy0:gy0+(y1-y0), gx0:gx0+(x1-x0)], r, eps)
    return (gx0,gy0,gx0+(x1-x0),gy0+(y1-y0)), q

def paste(canvas, roi, q):
    x0,y0,x1,y1 = roi; canvas[y0:y1,x0:x1] = np.maximum(canvas[y0:y1,x0:x1], q)

def process(args):
    i, use_B = args
    t0=time.time(); cv2.setNumThreads(1)
    g = load_dn(i); A = load_A(i)
    stats = dict(frame=i)
    # ---- diver
    qd = np.zeros((H,W),np.float32); src='A'
    bp = MASKS/'B'/f'vg{i:03d}.npz'
    if use_B and bp.exists():
        z = np.load(bp); ids=list(z['all_ids'])
        win = load_json(WORK/'winB.json'); w=(win['x0'][i], win['y0'][i], win['S'])
        # which SAM object is the diver? (ids are not stable between sessions: pick by overlap with the independent full-frame pass-A diver)
        bid = None
        if 0 in A and len(ids):
            sx, sy = 288.0/W, 288.0/H
            ax0, ay0, ax1, ay1 = [int(round(v)) for v in (w[0]*sx, w[1]*sy, (w[0]+w[2])*sx, (w[1]+w[2])*sy)]
            ref = cv2.resize((A[0][max(0,ay0):ay1, max(0,ax0):ax1] > 0).astype(np.uint8), (288,288), interpolation=cv2.INTER_NEAREST) > 0
            best = (0.0, None)
            for j,o in enumerate(ids):
                m = z['logits'][j].astype(np.float32) > 0; u = (m|ref).sum(); q = (m&ref).sum()/u if u else 0.0
                if q > best[0]: best = (q, j)
            if best[1] is not None and best[0] > 0.3: bid = best[1]; stats['diver_B_id'] = int(ids[bid]); stats['diver_B_iouA'] = round(float(best[0]),3)
        if bid is not None:
            r = refine_B(z['logits'][bid].astype(np.float32), w, g, *GF['diver'])
            if r is not None: paste(qd, *r); src='B'
    if src=='A' and 0 in A:
        r = refine_A(A[0], g, *GF['diver']); 
        if r is not None: paste(qd, *r)
    stats['diver_src']=src
    Draw = qd>0.5
    # raw component stats (before cleaning)
    from scipy import ndimage as ndi
    D, ncomp, stray = keep_components(Draw, 0.03, 60)
    D, n_legit, nholes, sp_area = classify_fill(D, g)
    stats.update(diver_ncomp_raw=int(ncomp), diver_stray_px=float(stray), diver_holes_big=int(nholes), diver_gaps=int(n_legit), diver_hole_area=int(sp_area), diver_area=int(D.sum()))
    # ---- columns / amphorae
    hard = {}
    for oid,name in OBJ.items():
        if oid==0: continue
        q = np.zeros((H,W),np.float32)
        if oid in A:
            r = refine_A(A[oid], g, *(GF['col'] if CLS[name]=='columns' else GF['amph']))
            if r is not None: paste(q, *r)
        m = q>0.5
        if name.startswith('col'):
            m,_,_ = keep_components(m, 0.0, 10); m,_ = fill_small_holes(m, 6000)
        else:
            lab,n = ndi.label(m)
            if n:
                ar = ndi.sum(m,lab,range(1,n+1)); keep = np.isin(lab, 1+np.where(ar>=300)[0]); m = keep
        hard[name]=m
    # ---- label map (priority diver > columns > amphorae > water)
    lab = np.zeros((H,W),np.uint8)
    for name in ('amph_pile','amph_small','amph_single'): lab[hard[name]] = LAB[name]
    for name in ('col_right','col_mid','col_near'): lab[hard[name]] = LAB[name]
    lab[D] = LAB['diver']
    cols = (lab>=2)&(lab<=4); amph = lab>=5
    a_d = feather_alpha(D); a_c = np.minimum(feather_alpha(cols), 1-a_d); a_a = np.minimum(feather_alpha(amph), np.clip(1-a_d-a_c,0,1))
    cv2.imwrite(str(OUT/f'lab_{i:03d}.png'), lab)
    cv2.imwrite(str(OUT/f'alpha_{i:03d}.png'), np.stack([a_d,a_c,a_a],-1).__mul__(255).round().astype(np.uint8))
    ys,xs = np.nonzero(D)
    if len(xs):
        hull = cv2.convexHull(np.stack([xs[::7],ys[::7]],1).astype(np.int32)); stats.update(bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())], hull_area=float(cv2.contourArea(hull)), centroid=[float(xs.mean()),float(ys.mean())])
    for name,m in hard.items():
        stats[name+'_area']=int(m.sum())
        yy,xx=np.nonzero(m)
        if len(xx): stats[name+'_bbox']=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
    stats['t']=round(time.time()-t0,1)
    return stats

if __name__=='__main__':
    use_B = (sys.argv[1]=='B') if len(sys.argv)>1 else False
    frames = [int(a) for a in sys.argv[2:]] or list(range(N))
    res=[]
    with mp.Pool(3) as p:
        for s in p.imap(process, [(i,use_B) for i in frames]):
            res.append(s); print(s['frame'], s['diver_src'], 'diver', s['diver_area'], 'ncomp', s['diver_ncomp_raw'], 'holes', s['diver_holes_big'], s['t'],'s', flush=True)
    save_json(MASKS/f'stats_{"B" if use_B else "A"}.json', res)

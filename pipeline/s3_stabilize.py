"""Step 3: camera-motion estimation from background features only (diver excluded), smoothed
similarity path, per-frame warp matrices (full-res) and per-frame valid rectangles."""
import sys, glob
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
from scipy.ndimage import gaussian_filter1d
HS = 0.5   # tracking scale (1920x1680)

def diver_rough_mask(i):
    """pass-A diver logits -> boolean mask at tracking scale (dilated). Uses chunk with kf-nearest data."""
    z = np.load(WORK/f'masks/A/vg{i:03d}.npz')
    lg = z['logits'][list(z['all_ids']).index(0)].astype(np.float32) if 0 in list(z['all_ids']) else np.zeros((288,288),np.float32)
    m = cv2.resize((lg>-1.0).astype(np.uint8), (int(W*HS),int(H*HS)), interpolation=cv2.INTER_LINEAR)
    return cv2.dilate(m, np.ones((41,41),np.uint8))>0

def gray_small(i):
    f = load_dn(i); g = cv2.cvtColor(cv2.resize(f,None,fx=HS,fy=HS,interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return g

def main():
    n = N; G = [gray_small(i) for i in range(n)]
    masks = [diver_rough_mask(i) for i in range(n)]
    # local contrast boost so features exist in the murky background
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    G8 = [clahe.apply(np.clip(g*255+.5,0,255).astype(np.uint8)) for g in G]
    pair = []; nfeat=[]
    for i in range(n-1):
        bg = (~masks[i] & ~masks[i+1]).astype(np.uint8)*255
        bg[:40]=0; bg[-40:]=0; bg[:,:40]=0; bg[:,-40:]=0
        p0 = cv2.goodFeaturesToTrack(G8[i], 1500, 0.003, 12, mask=bg, blockSize=7)
        if p0 is None or len(p0)<20: pair.append(np.eye(3)); nfeat.append(0); continue
        p1,st,_ = cv2.calcOpticalFlowPyrLK(G8[i], G8[i+1], p0, None, winSize=(31,31), maxLevel=4)
        p0b,st2,_ = cv2.calcOpticalFlowPyrLK(G8[i+1], G8[i], p1, None, winSize=(31,31), maxLevel=4)
        ok = (st[:,0]==1)&(st2[:,0]==1)&(np.linalg.norm(p0b-p0,axis=2)[:,0]<0.6)
        a,b = p0[ok][:,0], p1[ok][:,0]
        if len(a)<12: pair.append(np.eye(3)); nfeat.append(int(len(a))); continue
        M,inl = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=4000,confidence=0.999)
        T = np.vstack([M,[0,0,1]]); pair.append(T); nfeat.append(int(inl.sum()))
    # cumulative path: maps frame-i coords -> frame-0 coords?  P_i = P_{i-1} @ inv(pair_{i-1})
    P = [np.eye(3)]
    for i in range(1,n): P.append(P[-1] @ np.linalg.inv(pair[i-1]))
    # decompose similarity: x' = s R x + t   (tracking scale)
    def dec(T):
        s = np.hypot(T[0,0],T[1,0]); th = np.arctan2(T[1,0],T[0,0]); return np.array([T[0,2],T[1,2],th,np.log(s)])
    D = np.array([dec(T) for T in P])
    sig = 9.0
    Ds = np.stack([gaussian_filter1d(D[:,k], sig, mode='nearest') for k in range(4)],1)
    def comp(v):
        s=np.exp(v[3]); c,sn=np.cos(v[2])*s, np.sin(v[2])*s; return np.array([[c,-sn,v[0]],[sn,c,v[1]],[0,0,1]])
    Ps = [comp(v) for v in Ds]
    # correction maps raw frame i -> stabilised frame: x_stab = Ps_i^-1 ... we want content aligned to smooth path:
    # raw frame i sees world through P_i (frame0 coords = P_i x_i). Smooth camera sees world through Ps_i.
    # x_stab = Ps_i^-1 P_i x_i
    Cm = [np.linalg.inv(Ps[i]) @ P[i] for i in range(n)]
    # to full-res: scale translation by 1/HS (linear part unchanged)
    full = []
    S = np.diag([1/HS,1/HS,1]); Si = np.diag([HS,HS,1])
    for T in Cm: full.append(S @ T @ Si)
    # valid rects
    valid=[]
    sm = 8
    for T in full:
        ones = np.ones((H//sm,W//sm),np.uint8)*255
        Ts = np.diag([1/sm,1/sm,1]) @ T @ np.diag([sm,sm,1])
        wm = cv2.warpAffine(ones, Ts[:2], (W//sm,H//sm), flags=cv2.INTER_NEAREST, borderValue=0)>0
        x0,y0,x1,y1 = 0,0,wm.shape[1],wm.shape[0]
        for _ in range(4000):
            ch=False
            if not wm[y0, x0:x1].all(): y0+=1; ch=True
            if not wm[y1-1, x0:x1].all(): y1-=1; ch=True
            if not wm[y0:y1, x0].all(): x0+=1; ch=True
            if not wm[y0:y1, x1-1].all(): x1-=1; ch=True
            if not ch: break
        xl,yt,xr,yb = x0-1,y0-1,x1+1,y1+1
        valid.append([int((xl+1)*sm), int((yt+1)*sm), int((xr-1)*sm), int((yb-1)*sm)])
    raw_motion = D.copy(); raw_motion[:,0:2] /= HS
    out = dict(M=[T[:2].tolist() for T in full], valid=valid, nfeat=nfeat,
               raw_path_px=[[float(a) for a in v] for v in (D[:,0:2]/HS)], smooth_path_px=[[float(a) for a in v] for v in (Ds[:,0:2]/HS)])
    save_json(WORK/'stab.json', out)
    res = (D-Ds); res[:,0:2]/=HS
    print('inliers min/median', min(nfeat), int(np.median(nfeat)))
    print('shake removed (std of raw-smooth): tx %.1f ty %.1f px (4K), rot %.3f deg, scale %.4f' % (res[:,0].std(), res[:,1].std(), np.degrees(res[:,2].std()), res[:,3].std()))
    print('total drift (px 4K): dx %.0f dy %.0f' % ((D[-1,0]-D[0,0])/HS, (D[-1,1]-D[0,1])/HS))
    print('common valid rect (4K): x[%d,%d] y[%d,%d]' % (max(v[0] for v in valid), min(v[2] for v in valid), max(v[1] for v in valid), min(v[3] for v in valid)))
if __name__=='__main__': main()

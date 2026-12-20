"""Find the clip frame matching each reference pose and register reference -> frame precisely
(coarse ECC similarity over all frames, then homography-from-features + ECC refinement at ref resolution)."""
import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
RW, RH = 1060, 928

def struct(g, s=6):
    g = g.astype(np.float32); b = cv2.GaussianBlur(g,(0,0),s); d = g-b
    sd = np.sqrt(cv2.GaussianBlur(d*d,(0,0),s*2))+0.02
    return d/sd

def ref_gray(k):
    im = cv2.imread(str(ROOT/f'reference/ref{k}.jpg'))[...,::-1].astype(np.float32)/255
    return im, cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)

def frame_small(i):
    f = load_dn(i); s = cv2.resize(f,(RW,RH),interpolation=cv2.INTER_AREA)
    return s, cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)

def ecc(a, b, mode, init=None, iters=200, eps=1e-6, mask=None):
    wm = np.eye(2,3,dtype=np.float32) if init is None else init.astype(np.float32).copy()
    if mode==cv2.MOTION_HOMOGRAPHY: wm = np.eye(3,dtype=np.float32) if init is None else init.astype(np.float32).copy()
    try:
        cc, wm = cv2.findTransformECC(a, b, wm, mode, (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, iters, eps), mask, 5)
    except cv2.error:
        return -1.0, wm
    return float(cc), wm

if __name__ == '__main__' and len(sys.argv)==1:
    res = {}
    for k in (1,2):
        rimg, rg = ref_gray(k); R = struct(cv2.GaussianBlur(rg,(0,0),1.2))
        Rs = cv2.resize(R,(RW//4,RH//4),interpolation=cv2.INTER_AREA)
        scores = []
        for i in range(N):
            _,g = frame_small(i); F = struct(g); Fs = cv2.resize(F,(RW//4,RH//4),interpolation=cv2.INTER_AREA)
            cc,_ = ecc(Rs, Fs, cv2.MOTION_AFFINE, iters=100, eps=1e-5)   # template=ref, input=frame
            scores.append(cc)
        sc = np.array(scores); order = np.argsort(-sc)[:5]
        print(f'ref{k}: top frames', order.tolist(), 'ecc', sc[order].round(3).tolist())
        res[k] = dict(top=order.tolist(), scores=sc.tolist())
    save_json(WORK/'ref_match_coarse.json', res)

def diver_bbox_ref_grid(i):
    z = np.load(WORK/f'masks/A/vg{i:03d}.npz'); ids=list(z['all_ids']); lg=z['logits'][ids.index(0)].astype(np.float32)
    ys,xs = np.nonzero(lg>0); return xs.min()*RW/288, ys.min()*RH/288, (xs.max()+1)*RW/288, (ys.max()+1)*RH/288

def pose_match(k):
    """pose-specific search: ECC restricted to a window around the diver (free affine inside), all frames."""
    rimg, rg = ref_gray(k); R = struct(cv2.GaussianBlur(rg,(0,0),1.2))
    Rs = cv2.resize(R,(RW//4,RH//4),interpolation=cv2.INTER_AREA)
    out = []
    for i in range(N):
        _,g = frame_small(i); F = struct(g); Fs = cv2.resize(F,(RW//4,RH//4),interpolation=cv2.INTER_AREA)
        cc0, W4 = ecc(Rs, Fs, cv2.MOTION_AFFINE, iters=100, eps=1e-5)
        Wf = W4.copy(); Wf[:,2] *= 4.0                       # ref(1060 grid) -> frame(1060 grid)
        x0,y0,x1,y1 = diver_bbox_ref_grid(i)                 # in frame grid
        A = np.vstack([Wf,[0,0,1]]); Ai = np.linalg.inv(A)
        pts = np.array([[x0,y0,1],[x1,y0,1],[x1,y1,1],[x0,y1,1]],np.float32).T
        rp = (Ai@pts)[:2]; rx0,ry0,rx1,ry1 = rp[0].min(),rp[1].min(),rp[0].max(),rp[1].max()
        pw,ph = (rx1-rx0)*0.35, (ry1-ry0)*0.2
        m = np.zeros((RH,RW),np.uint8); m[int(max(0,ry0-ph)):int(min(RH,ry1+ph)), int(max(0,rx0-pw)):int(min(RW,rx1+pw))] = 1
        cc,_ = ecc(R, F, cv2.MOTION_AFFINE, init=Wf, iters=150, eps=1e-6, mask=m)
        out.append((cc0, cc))
    return np.array(out)

if __name__ == '__main__' and len(sys.argv)>1 and sys.argv[1]=='pose':
    res = {}
    for k in (1,2):
        s = pose_match(k); o = np.argsort(-s[:,1])[:6]
        print(f'ref{k} pose-window ECC top frames', o.tolist(), s[o,1].round(3).tolist(), '| global ecc there', s[o,0].round(3).tolist())
        res[k] = dict(top=o.tolist(), scores=s.tolist())
    save_json(WORK/'ref_match_pose.json', res)

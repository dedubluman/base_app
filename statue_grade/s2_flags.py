"""Step 2.5 flag check on per-frame label masks (dir arg). Writes flags json: per frame/object reasons."""
import sys, json, numpy as np, cv2
W="/tmp/claude-0/s/596377166730/scratchpad/work"
MD=sys.argv[1] if len(sys.argv)>1 else f"{W}/masks_raw"; OUTJ=sys.argv[2] if len(sys.argv)>2 else f"{W}/flags.json"
N=324; H,Wd=1078,1232
def lab(f): return cv2.imread(f"{MD}/{f:05d}.png",0)
def gray(f): return cv2.cvtColor(cv2.imread(f"{W}/frames_png/{f:05d}.png"),cv2.COLOR_BGR2GRAY)
def iou(a,b): u=(a|b).sum(); return (a&b).sum()/u if u else 1.0
flags={}  # frame -> {obj: [reasons]}
def add(f,o,r): flags.setdefault(f,{}).setdefault(o,[]).append(r)
g0=gray(0); l0=lab(0); small=lambda x:cv2.resize(x,(Wd//2,H//2),interpolation=cv2.INTER_AREA)
ids=[int(x) for x in json.load(open(f"{W}/prompts_kf148.json"))]
stats={"missing":0}
for t in range(1,N):
    g1=gray(t); l1=lab(t)
    flow=cv2.calcOpticalFlowFarneback(small(g0),small(g1),None,0.5,4,21,3,5,1.1,0)*2   # t -> t+1 (full-res px)
    h2,w2=flow.shape[:2]; gx,gy=np.meshgrid(np.arange(w2),np.arange(h2))
    # global seabed motion (homography from flow) -> residual motion = candidates for fish / divers
    pts=np.stack([gx[::8,::8].ravel(),gy[::8,::8].ravel()],1).astype(np.float32); d=flow[::8,::8].reshape(-1,2)
    Hm,_=cv2.findHomography(pts*2,pts*2+d,cv2.RANSAC,3.0)
    gp=np.stack([gx,gy],-1).astype(np.float32)*2; pr=cv2.perspectiveTransform(gp.reshape(-1,1,2),Hm).reshape(h2,w2,2)-gp
    resid=np.linalg.norm(flow-pr,axis=2); resid=cv2.GaussianBlur(resid,(0,0),3)
    for o in ids:
        a,b=(l0==o),(l1==o)
        if not b.any():
            if a.any(): add(t,o,"missing"); stats["missing"]+=1
            continue
        if a.any():
            if iou(a,b)<0.85: add(t,o,"iou<0.85")
            if abs(int(b.sum())-int(a.sum()))>0.10*a.sum(): add(t,o,"area>10%")
            ca=np.array(np.nonzero(a)[::-1]).mean(1); cb=np.array(np.nonzero(b)[::-1]).mean(1)
            if np.linalg.norm(ca-cb)>0.015*Wd: add(t,o,"centroid>1.5%W")
            # flow-warp mask t -> t+1
            fl=cv2.resize(flow,(Wd,H),interpolation=cv2.INTER_LINEAR)
            mx,my=np.meshgrid(np.arange(Wd,dtype=np.float32),np.arange(H,dtype=np.float32))
            warped=cv2.remap(a.astype(np.uint8),mx-fl[...,0],my-fl[...,1],cv2.INTER_NEAREST)>0   # backward-sample approx
            if iou(warped,b)<0.80: add(t,o,"flow-warp-iou<0.80")
        mm=cv2.resize(b.astype(np.uint8),(w2,h2),interpolation=cv2.INTER_NEAREST)>0
        if mm.sum()>50 and (resid[mm]>3.0).mean()>0.15: add(t,o,"moving-object-overlap(proxy)")
    g0,l0=g1,l1
fr=sorted(flags); runs=[]
for f in fr:
    if runs and f-runs[-1][1]<=1: runs[-1][1]=f
    else: runs.append([f,f])
summ=dict(flagged_frames=len(fr),flag_events=sum(len(v) for x in flags.values() for v in x.values()),runs=runs,
          by_reason={r:sum(1 for x in flags.values() for v in x.values() if r in v) for r in ["missing","iou<0.85","area>10%","centroid>1.5%W","flow-warp-iou<0.80","moving-object-overlap(proxy)"]})
json.dump(dict(summary=summ,flags={str(k):{str(o):v for o,v in x.items()} for k,x in flags.items()}),open(OUTJ,"w"),indent=1)
print(json.dumps(summ))

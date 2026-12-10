"""Step 3: per-frame statue mask (union of object labels) -> cleaned -> guided filter (source frame as guide, r=4)
-> flow-compensated +-2 frame smoothing (mask only) -> 1px feather -> gray PNG frames at full res."""
import sys, numpy as np, cv2, os
W="/tmp/claude-0/s/596377166730/scratchpad/work"; MD=sys.argv[1] if len(sys.argv)>1 else f"{W}/masks_raw"; OUT=sys.argv[2] if len(sys.argv)>2 else f"{W}/mask_final"
os.makedirs(OUT,exist_ok=True); N=324; H,Wd=1078,1232
def clean(m):
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    keep=np.zeros_like(m)
    for i in range(1,n):
        if st[i,cv2.CC_STAT_AREA]>=150: keep[lab==i]=1
    return keep
def guided(t,m):
    img=cv2.imread(f"{W}/frames_png/{t:05d}.png")
    return np.clip(cv2.ximgproc.guidedFilter(img,m.astype(np.float32),4,200.0),0,1)
g=lambda t:cv2.cvtColor(cv2.imread(f"{W}/frames_png/{t:05d}.png"),cv2.COLOR_BGR2GRAY)
sm=lambda x:cv2.resize(x,(Wd//2,H//2),interpolation=cv2.INTER_AREA)
mx,my=np.meshgrid(np.arange(Wd,dtype=np.float32),np.arange(H,dtype=np.float32))
soft={}
def get(t):
    if t not in soft: soft[t]=guided(t,clean(cv2.imread(f"{MD}/{t:05d}.png",0)>0))
    return soft[t]
wts={0:3.0,1:2.0,2:1.0}
for t in range(N):
    acc=wts[0]*get(t); tot=wts[0]; gt=sm(g(t))
    for d in (-2,-1,1,2):
        u=t+d
        if u<0 or u>=N: continue
        flow=cv2.calcOpticalFlowFarneback(gt,sm(g(u)),None,0.5,4,21,3,5,1.1,0)*2   # t -> u
        fl=cv2.resize(flow,(Wd,H),interpolation=cv2.INTER_LINEAR)
        w=cv2.remap(get(u),mx+fl[...,0],my+fl[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)  # sample u at t's pixel + flow
        acc+=wts[abs(d)]*w; tot+=wts[abs(d)]
    m=cv2.GaussianBlur(acc/tot,(0,0),1.0)
    cv2.imwrite(f"{OUT}/{t:05d}.png",(np.clip(m,0,1)*255+0.5).astype(np.uint8))
    for k in [t-3]: soft.pop(k,None)
print("done",N)

"""slip metric for the shaft QUALIFIER matte (edge from image data).  python p3/slip2.py [shaft_lo shaft_hi]"""
import sys; sys.path.insert(0,'/home/user/base_app')
import numpy as np, json
from p3.rd import *; from p3.slip import *; from p3 import secondary as SC
def run2(p, step=3):
    rows=[]
    for i,f in reader(SRC,step=step):
        x=f.astype(np.float32)/255; ctx=SC.context(i); m=SC.mattes(x,ctx,p)['shaft']
        ac=ctx['column']; y=cv2.GaussianBlur(x@LUMA,(0,0),1.6)
        cb=capital_bottom(x@LUMA,ac)
        if cb is None: continue
        r=frame_slip_matte(f,m,ac,cb)
        if r: r['f']=i; rows.append(r)
    return rows
def frame_slip_matte(rgb, m, ac, cb, outer=False):
    y=cv2.GaussianBlur(rgb.astype(np.float32)@LUMA/255,(0,0),1.6); gx=cv2.Sobel(y,cv2.CV_32F,1,0,ksize=3); res=[]
    for r in range(cb+90,cb+301,6):
        if r>=H: break
        # restrict to the column neighbourhood: matte>0.5 run that overlaps the coarse column mask
        row=(m[r]>0.5)&(cv2.dilate((ac[r:r+1]>.5).astype(np.uint8),np.ones((1,61),np.uint8))[0]>0)
        xs=np.nonzero(row)[0]
        if len(xs)<20: continue
        mL,mR=xs.min(),xs.max()+1.0
        def pk(c, side):
            lo=int(max(2,c-14)); hi=int(min(W-3,c+14)); g=np.abs(gx[r,lo:hi+1])
            if not outer: return lo+int(np.argmax(g))+.5
            lm=np.nonzero((g>=0.45*g.max())&(g>=np.r_[g[0],g[:-1]])&(g>=np.r_[g[1:],g[-1]]))[0]     # significant local maxima; take the outermost
            return lo+int(lm.min() if side<0 else lm.max())+.5
        res.append((mL,mR,pk(mL,-1),pk(mR,1)))
    if not res: return None
    a=np.array(res); dL=a[:,0]-a[:,2]; dR=a[:,1]-a[:,3]
    return dict(centre=float(np.median((dL+dR)/2)),dL=float(np.median(dL)),dR=float(np.median(dR)),bleed_l=float(np.median(np.maximum(0,-dL))),bleed_r=float(np.median(np.maximum(0,dR))),n=len(a))

def run_sam(outer, step=3, d="col/refined"):
    rows=[]
    for i,f in reader(SRC,step=step):
        ac=mask("column",i,d); x=f.astype(np.float32)/255; cb=capital_bottom(x@LUMA,ac)
        if cb is None: continue
        r=frame_slip_matte(f,ac,ac,cb,outer)
        if r: r["f"]=i; rows.append(r)
    return rows
def run_q(p, outer, step=3):
    rows=[]
    for i,f in reader(SRC,step=step):
        x=f.astype(np.float32)/255; ctx=SC.context(i); m=SC.mattes(x,ctx,p)["shaft"]; cb=capital_bottom(x@LUMA,ctx["column"])
        if cb is None: continue
        r=frame_slip_matte(f,m,ctx["column"],cb,outer)
        if r: r["f"]=i; rows.append(r)
    return rows

if __name__=="__main__":
    p=dict(SC.SEC)
    for a in sys.argv[1:]: k,v=a.split('=');p[k]=float(v)
    for outer in (False,True):
        print("SAM mask  outer=%s"%outer, json.dumps(summarize(run_sam(outer),b_tol=3)))
        print("qualifier outer=%s"%outer, json.dumps(summarize(run_q(p,outer),b_tol=3)))

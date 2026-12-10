import sys; sys.path.insert(0,'/home/user/base_app')
from p3.t1 import *
def waterstats(o, gs=1.0, frames=range(4)):
    th=dict(TH)
    for c in "rgb": th['gain_'+c]=TH['gain_'+c]*gs
    lut2=bake_lut(th); out=[]
    for k in frames:
        i=FR[k]; x=F[k].astype(np.float32)/255; M=classes(i,(x@W709)*255); y=render(x,lut2,o=o); w=M['water']
        v=y.max(2)[w]*255; lf=cv2.GaussianBlur(y.max(2)*255,(0,0),40)[w]
        out.append([*(y[w].mean(0)*255), *np.percentile(v,[5,50,95]), np.percentile(lf,95)-np.percentile(lf,5)])
    return np.mean(out,0).round(1)
if __name__=="__main__":
    base=dict(OPT); base.update(detail=1.5,detail_hi=0.4,luma_eps=8e-4)
    for gs,vig,r0,vert in [(1.06,0.12,0.5,0),(1.08,0.30,0.35,0.0),(1.08,0.35,0.3,0.08),(1.1,0.45,0.3,0.1),(1.1,0.5,0.25,0.12)]:
        o=dict(base); o.update(vig=vig,vig_r0=r0,vert=vert)
        print(gs,vig,r0,vert,'R G B | V p5 p50 p95 | lowfreq',waterstats(o,gs))

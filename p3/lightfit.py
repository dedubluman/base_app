import sys; sys.path.insert(0,'/home/user/base_app')
from p3.t1 import *
from scipy.optimize import minimize
H2,W2=960,540
X2=[];Wm=[]
for k,i in enumerate(FR):
    x=F[k].astype(np.float32)/255; M=classes(i,(x@W709)*255)
    X2.append(cv2.resize(x,(W2,H2),interpolation=cv2.INTER_AREA)); Wm.append(cv2.resize(M['water'].astype(np.uint8),(W2,H2),interpolation=cv2.INTER_NEAREST)>0)
def lightmap(o): return vignette(H2,W2,o)
def stats(v):
    gs,vig,r0,r1,vert=v; o=dict(OPT); o.update(vig=vig,vig_r0=r0,vig_r1=r1,vert=vert); L=lightmap(o); out=[]
    for x,w in zip(X2,Wm):
        y=np.clip(primary(x*gs,TH)*L,0,1)  # gs scales input == gain scale
        V=y.max(2)[w]*255; lf=cv2.GaussianBlur(y.max(2)*255,(0,0),20)[w]
        out.append([*(y[w].mean(0)*255),*np.percentile(V,[5,50,95]),np.percentile(lf,95)-np.percentile(lf,5)])
    return np.mean(out,0)
T=np.array([28,125,120,62,130,172,90])
def loss(v):
    s=stats(v); e=(s-T)/np.array([4,6,6,6,6,8,10]); gmax=v[1]*1.5/max(v[3]-v[2],0.05); return float((e**2).sum())+40*max(0,gmax-0.45)**2
if __name__=="__main__":
    r=minimize(loss,[1.1,0.4,0.2,1.3,0.06],method="Nelder-Mead",bounds=[(.9,1.4),(0,.7),(0,.6),(.9,1.6),(0,.2)],options=dict(maxiter=120,xatol=1e-3,fatol=1e-3))
    print(r.x.round(3),r.fun,stats(r.x).round(1))

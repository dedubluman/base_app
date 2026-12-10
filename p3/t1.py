import sys; sys.path.insert(0,'/home/user/base_app')
from p3.pipeline import *; from p3.m3 import *
import pickle, os
FR=[30,150,270,435]
cache='/tmp/claude-0/s/984077962206/scratchpad/p3_frames2.npy'
if os.path.exists(cache): F=np.load(cache)
else:
    F=np.stack([f.copy() for i,f in reader(SRC) if i in FR]); np.save(cache,F)
lut=bake_lut(TH)
from p3 import secondary as SC
def evalf(o,sec=True,**kw):
    res=[]
    for k,i in enumerate(FR):
        x=F[k].astype(np.float32)/255; y=render(x,lut,o=o,sec=(lambda P,x_,c: SC.apply(P,x_,c)) if sec else None,ctx=SC.context(i),**kw); g=np.round(y*255).astype(np.uint8)
        res.append(frame(i,F[k],g))
    return res
if __name__=="__main__":
    ov={}
    for a in sys.argv[1:]:
        k,v=a.split('=');ov[k]=float(v)
    sec_on=ov.pop('sec',1.0)>0; o=dict(OPT);o.update(ov); rs=evalf(o,sec=sec_on); s=summary(rs)
    print('clip/L35/nb',{k:round(v,2) for k,v in s.items() if k in('capital_clip','capital_L35','shaft_nearblack')});print('HF',{k:round(v,2) for k,v in s['hf_median'].items()})
    print('water rgb',np.round(s['water_rgb'],1),'hue',s['water_hue'])
    for r in rs: print(r['f'],'V?', {n:np.round(v[:3],1).tolist() for n,v in r['lab'].items() if n in('water','capital','shaft','base','frag','amph')})
    print('ring',{k:{a:round(b,1) for a,b in v.items()} for k,v in s['ring_mean'].items()})

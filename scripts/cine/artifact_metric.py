import sys; sys.path.insert(0,'.')
import numpy as np, cv2
from pathlib import Path
import cine_grade as G, cine_fit_all as FA
def frac(img, m):
    hsv=cv2.cvtColor(np.clip(img,0,1).astype(np.float32),cv2.COLOR_RGB2HSV)
    h,s,v=hsv[...,0],hsv[...,1],hsv[...,2]
    mag=(h>285)&(h<355)&(s>0.22)&(v>0.15)
    grn=(h>75)&(h<165)&(s>0.30)&(v>0.15)
    return 100*mag[m].mean(), 100*grn[m].mean()
def run(model):
    gr=G.Grade.load(Path(model))
    gr.glow={}
    out={}
    for k in 'AB':
        x,ref,al=FA.pair_data(k)
        y=gr(x,al,None)
        bx=(np.clip(al['body']-al['shorts'],0,1)>0.5)
        out[k]=(frac(y,bx),frac(ref,bx),frac(x,bx))
    return out
if __name__=='__main__':
    for m in sys.argv[1:]:
        r=run(m)
        print(m,' | '.join(f"pair {k}: mine magenta {v[0][0]:.2f}% green {v[0][1]:.2f}%  (ref {v[1][0]:.2f}/{v[1][1]:.2f}, orig {v[2][0]:.2f}/{v[2][1]:.2f})" for k,v in r.items()))

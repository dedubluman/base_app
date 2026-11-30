import sys; sys.path.insert(0,'.')
import numpy as np, cv2
from pathlib import Path
import cine_grade as G, cine_fit as CF
from cine_util import frame
from cine_final import finalize_frame
def run(model, frames=(133,237,60,330,400)):
    gr=G.Grade.load(Path(model)); gr.glow={}
    out=[]
    for t in frames:
        raw=frame(t).astype(np.float32)/255
        xc=G.chroma_clean(raw); y0=gr.global_look(xc)
        Lo=raw@G.LUMA; Lb=y0@G.LUMA
        bright=Lo>0.75
        # collapse: bright source whose grade is far darker than the smooth expectation, or hue-flipped (warm -> R<<G)
        warm=(raw[...,0]>raw[...,2]+0.15)&bright
        flip=warm&(y0[...,0]<y0[...,1]-0.15)
        dip=cv2.dilate(Lb,np.ones((9,9),np.uint8))-Lb
        dipo=cv2.dilate(Lo,np.ones((9,9),np.uint8))-Lo
        coll=bright&(dip>0.25)&(dip>2*dipo)
        out.append((t,100*flip.sum()/max(warm.sum(),1),100*coll.sum()/max(bright.sum(),1),int(bright.sum())))
    return out
if __name__=='__main__':
    for r in run(sys.argv[1]): print(' frame %d: warm-bright hue flips %.1f%% | collapsed highlights %.1f%% (of %d bright px)'%r)

import sys; sys.path.insert(0,'.')
import numpy as np, cv2
from pathlib import Path
import cine_grade as G, cine_render as R
from cine_util import frame, save_rgb, sheet
model=sys.argv[1]; out=sys.argv[2]; ts=[int(x) for x in sys.argv[3].split(',')]; ncols=int(sys.argv[4]) if len(sys.argv)>4 else 2
scale=float(sys.argv[5]) if len(sys.argv)>5 else 0.3
gr=G.Grade.load(Path(model)); head=R.head_track()
tiles=[]
for t in ts:
    x=frame(t).astype(np.float32)/255; h,w=x.shape[:2]
    al=R.load_alphas(t,h,w); cx,top=head[t]
    y=gr(x,al,(float(cx),float(top)-0.22*h))
    a=(x*255).astype(np.uint8); b=(np.clip(y,0,1)*255).astype(np.uint8)
    pair=np.hstack([a,b]); cv2.putText(pair,str(t),(8,28),cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,0),2)
    tiles.append(pair)
save_rgb(out,sheet(tiles,ncols,scale))

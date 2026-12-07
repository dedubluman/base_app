import sys, os; sys.path.insert(0,"/home/user/base_app")
import cv2, numpy as np
from col.grade import grade
outp=sys.argv[1]; idx=[int(a) for a in sys.argv[2:]]
ref=cv2.imread("/root/.claude/uploads/3082a556-c737-5329-9031-99a12c29985e/25fcf70b-image.jpg")
tiles=[cv2.resize(ref,(360,640))]
def A(n,i,sz):
    p=f"col/masks/{n}/{i:05d}.png"
    return cv2.resize(cv2.imread(p,0),sz,interpolation=cv2.INTER_AREA).astype(np.float32)/255 if os.path.exists(p) else None
for i in idx:
    im=cv2.imread(f".cache/sam_frames_column/{i:05d}.jpg")[:,:,::-1].astype(np.float32)/255
    sz=(540,960); im=cv2.resize(im,sz,interpolation=cv2.INTER_AREA)
    al={}; c=A("column",i,sz)
    if c is not None: al["column"]=c
    ts=[A(n,i,sz) for n in ("sculpt_r","sculpt_ul","amph_l","pile")]; ts=[t for t in ts if t is not None]
    if ts: al["terra"]=np.clip(np.max(ts,0),0,1)
    g=grade(im,al)
    tiles+=[cv2.resize((im*255).astype(np.uint8)[:,:,::-1],(360,640)),cv2.resize((g*255).astype(np.uint8)[:,:,::-1],(360,640))]
cv2.imwrite(outp,np.hstack(tiles))

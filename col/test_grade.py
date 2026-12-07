import sys; sys.path.insert(0,"/home/user/base_app")
import cv2, numpy as np
from col.grade import grade, P
idx=[int(a) for a in sys.argv[2:]]; outp=sys.argv[1]
ref=cv2.imread("/root/.claude/uploads/3082a556-c737-5329-9031-99a12c29985e/1e831b13-image.png")
tiles=[cv2.resize(ref,(360,640))]
for i in idx:
    im=cv2.imread(f".cache/sam_frames_column/{i:05d}.jpg")[:,:,::-1].astype(np.float32)/255
    im=cv2.resize(im,(540,960),interpolation=cv2.INTER_AREA)
    a=None; d=None
    mp=f"col/masks/{i:05d}.png"
    import os
    if os.path.exists(mp):
        a=cv2.resize(cv2.imread(mp,0),(540,960),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        d=np.exp(-cv2.GaussianBlur(a,(0,0),60)*0+0) ; d=np.clip(cv2.GaussianBlur(a,(0,0),70)*6,0,1)  # halo extent
    g=grade(im,a,P,d)
    for nm,x in (("src",im),("grd",g)): pass
    tiles+= [cv2.resize((im*255).astype(np.uint8)[:,:,::-1],(360,640)), cv2.resize((g*255).astype(np.uint8)[:,:,::-1],(360,640))]
cv2.imwrite(outp,np.hstack(tiles))
g=(g*255)[:,:,::-1] if False else None

import sys; sys.path.insert(0,"/home/user/base_app")
import cv2, numpy as np
from col.grade import grade; from col.common import load_alphas
outp=sys.argv[1]; sc=float(sys.argv[2]); idx=[int(a) for a in sys.argv[3:]]
ref=cv2.imread("/root/.claude/uploads/3082a556-c737-5329-9031-99a12c29985e/25fcf70b-image.jpg"); tiles=[cv2.resize(ref,(int(1080*sc),int(1920*sc)))]
for i in idx:
    im=cv2.imread(f".cache/sam_frames_column/{i:05d}.jpg")[:,:,::-1].astype(np.float32)/255
    sz=(int(1080*sc),int(1920*sc)); im=cv2.resize(im,sz,interpolation=cv2.INTER_AREA)
    g=grade(im,load_alphas(i,sz)); tiles.append((g*255+.5).astype(np.uint8)[:,:,::-1])
cv2.imwrite(outp,np.hstack(tiles))

import sys; sys.path.insert(0,'/home/user/base_app')
from p3.t1 import *
from p3 import secondary as SC
o=dict(OPT); k=1; i=FR[k]; x=F[k].astype(np.float32)/255
y=render(x,lut,o=o,sec=lambda P,x_,c: SC.apply(P,x_,c),ctx=SC.context(i)); new=np.round(y*255).astype(np.uint8)
ref=cv2.imread('/root/.claude/uploads/3082a556-c737-5329-9031-99a12c29985e/25fcf70b-image.jpg')[:,:,::-1]
def bb(names):
    m=np.zeros((H,W),bool)
    for n in names: a=mask(n,i); m|=a>.5
    ys,xs=np.nonzero(m); return (ys.min()+ys.max())//2,(xs.min()+xs.max())//2
S=300
def crop(im,cy,cx):
    h,w=im.shape[:2]; cy=int(np.clip(cy,S//2,h-S//2)); cx=int(np.clip(cx,S//2,w-S//2)); return im[cy-S//2:cy+S//2,cx-S//2:cx+S//2]
pile=bb(["pile"]); frg=bb(["sculpt_r"]); print(pile,frg)
rows=[("capital",(745,572),(450,380)),("foot/base",(1370,572),(880,410)),("amphora",pile,(1220,660)),("fragment",frg,(540,610)),("water",(450,200),(600,160))]
img=[]
for n,(cy,cx),(ry,rx) in rows:
    img.append(np.concatenate([crop(F[k],cy,cx),crop(ref,ry,rx),crop(new,cy,cx)],1))
sh=np.concatenate(img,0); cv2.imwrite(sys.argv[1],sh[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,88]); print(sh.shape)

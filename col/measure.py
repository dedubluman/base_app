import sys; sys.path.insert(0,"/home/user/base_app")
import cv2, numpy as np, os
from col.grade import grade
f=int(sys.argv[1]); sz=(540,960)
im=cv2.resize(cv2.imread(f".cache/sam_frames_column/{f:05d}.jpg")[:,:,::-1].astype(np.float32)/255,sz,interpolation=cv2.INTER_AREA)
A=lambda n: cv2.resize(cv2.imread(f"col/masks/{n}/{f:05d}.png",0),sz,interpolation=cv2.INTER_AREA).astype(np.float32)/255
c=A("column"); ts=np.clip(np.max([A(n) for n in ("sculpt_r","sculpt_ul","amph_l","pile")],0),0,1)
from col.common import load_alphas; g=grade(im,load_alphas(f,sz)); ts=np.clip(np.max(load_alphas(f,sz)["terra"],0),0,1)
yy,xx=np.nonzero(c>.9); y0,y1=yy.min(),yy.max(); 
def reg(name,mask,img=g):
    m=mask>.9; px=img[m]*255; print(f"{name:12s} n={m.sum():6d} RGB {px.mean(0).round(0)}  Y {np.percentile(px@[.2126,.7152,.0722],[5,50,95]).round(0)}")
rows=np.arange(sz[1])[:,None]*np.ones((1,sz[0]))
yr=(rows-y0)/(y1-y0)
reg("capital",c*(yr<0.22)); reg("shaft",c*((yr>0.30)&(yr<0.65))); reg("base",c*(yr>0.80)); reg("terracotta",ts)
reg("water top",np.where(rows<150,1,0)*(1-c)*(1-ts)); reg("seabed",np.where((rows>500)&(rows<650),1,0)*(1-c)*(1-ts)*(np.arange(sz[0])[None,:]<150))
print("source capital",(im[(c*(yr<0.22))>.9]*255).mean(0).round(0),"shaft",(im[(c*((yr>0.30)&(yr<0.65)))>.9]*255).mean(0).round(0),"base",(im[(c*(yr>0.8))>.9]*255).mean(0).round(0),"terra",(im[ts>.9]*255).mean(0).round(0))

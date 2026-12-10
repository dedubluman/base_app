import sys, cv2, numpy as np, os
d=sys.argv[1]; out=sys.argv[2]; fr=[int(a) for a in sys.argv[3:]]
C={"far_shaft":(0,0,255),"far_plate":(0,255,0),"block":(0,255,255),"far_frag":(255,0,255),"slab":(255,128,0),"bowl":(255,255,0)}
ims=[]
for f in fr:
    im=cv2.imread(f".cache/sam_frames_column/{f:05d}.jpg"); lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB); lab[...,0]=cv2.createCLAHE(3,(8,8)).apply(lab[...,0]); im=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    for n,c in C.items():
        m=cv2.imread(f"{d}/{n}/{f:05d}.png",0)
        if m is None: continue
        cs,_=cv2.findContours((m>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im,cs,-1,c,4)
    im=cv2.resize(im,(405,720)); cv2.putText(im,str(f),(6,24),0,.8,(255,255,255),2); ims.append(im)
cv2.imwrite(out,np.hstack(ims))

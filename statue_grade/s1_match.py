import cv2, numpy as np, json, sys
from skimage.metrics import structural_similarity as ssim
W="/tmp/claude-0/s/596377166730/scratchpad/work"
ref=cv2.imread(f"{W}/refs/ref_original.jpg")
n=324
def g(im,s): return cv2.cvtColor(cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
rs=g(ref,0.25)
sc=[]
for i in range(n):
    f=cv2.imread(f"{W}/frames_png/{i:05d}.png")
    sc.append(ssim(rs,g(f,0.25),data_range=255))
sc=np.array(sc); top=np.argsort(-sc)[:5]
print("coarse top5",[(int(i),round(float(sc[i]),4)) for i in top])
rg=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
full={}
for i in top:
    f=cv2.imread(f"{W}/frames_png/{i:05d}.png")
    full[int(i)]=float(ssim(rg,cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),data_range=255))
print("full-res",full)
best=max(full,key=full.get)
json.dump({"frame":best,"ssim_full":full[best],"coarse_top5":{int(i):float(sc[i]) for i in top},"full":full,
 "ssim_min_over_clip":float(sc.min()),"ssim_median_over_clip":float(np.median(sc))},open(f"{W}/match.json","w"),indent=1)
print("BEST",best,full[best], "median over clip",np.median(sc))

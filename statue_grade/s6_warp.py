"""Carriage (obj 13) repair: warp the good SAM mask of reference frame R forward with chained local homographies
(SIFT restricted to a ROI around the carriage; the carriage is static on the seabed)."""
import cv2, numpy as np, json, sys
W="/tmp/claude-0/s/596377166730/scratchpad/work"; OBJ=int(sys.argv[1]); R=int(sys.argv[2]); DIR=int(sys.argv[3]); SRC=sys.argv[4] if len(sys.argv)>4 else "masks_raw"
g=lambda t:cv2.cvtColor(cv2.imread(f"{W}/frames_png/{t:05d}.png"),cv2.COLOR_BGR2GRAY)
sift=cv2.SIFT_create(3000); bf=cv2.BFMatcher()
ref=(cv2.imread(f"{W}/{SRC}/{R:05d}.png",0)==OBJ).astype(np.uint8)
Ht=np.eye(3); out={R:ref.copy()}; info={}
def warp(m,H): return (cv2.warpPerspective(m.astype(np.float32),H,(1232,1078),flags=cv2.INTER_LINEAR)>0.5).astype(np.uint8)
prev=g(R)
for t in (range(R+1,324) if DIR>0 else range(R-1,-1,-1)):
    cur=g(t); roi=cv2.dilate(warp(ref,Ht),np.ones((201,201),np.uint8))*255
    k1,d1=sift.detectAndCompute(prev,roi); k2,d2=sift.detectAndCompute(cur,None)
    ok=False
    if d1 is not None and d2 is not None and len(k1)>8:
        mm=[a for a,b in bf.knnMatch(d1,d2,k=2) if a.distance<0.75*b.distance]
        if len(mm)>=8:
            s=np.float32([k1[m.queryIdx].pt for m in mm]); d=np.float32([k2[m.trainIdx].pt for m in mm])
            H,inl=cv2.findHomography(s,d,cv2.RANSAC,2.5)
            if H is not None and inl.sum()>=8: Ht=H@Ht; ok=True; info[t]=int(inl.sum())
    if not ok: info[t]=0
    out[t]=warp(ref,Ht); prev=cur
np.savez_compressed(f"{W}/warp_o{OBJ}_R{R}_{DIR}.npz",**{str(k):v for k,v in out.items()}); json.dump(info,open(f"{W}/warp_o{OBJ}_R{R}_{DIR}_inl.json","w"))
iou=lambda a,b:(a&b).sum()/max(1,(a|b).sum())
print("min inliers",min(info.values()),"frames with failure",[t for t,v in info.items() if v==0])
for t in (range(R+2,324,8) if DIR>0 else range(R-2,-1,-8)):
    sm=cv2.imread(f"{W}/{SRC}/{t:05d}.png",0)==OBJ
    print(t,"IoU warp vs SAM",round(float(iou(out[t].astype(bool),sm)),3),"area warp",int(out[t].sum()),"SAM",int(sm.sum()),"inl",info[t])

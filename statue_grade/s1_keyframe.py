import sys, json
import numpy as np, cv2, torch
from scipy import ndimage as ndi
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
H,Wd=1078,1232
cand=np.load(W/"cand148.npz"); cm={int(i):m for i,m in zip(cand["ids"],cand["masks"])}
# stable object ids -> (name, source candidate id or None, manual positives)
OBJ={1:("top_left_statue",8),2:("small_piece",7),3:("chariot_front",2),4:("upper_horse",3),5:("left_horse",4),
     6:("center_right_horse",5),7:("right_horse",6),8:("top_right_pieces",10),9:("center_horse",9),
     10:("bottom_left_horse",1),11:("bottom_left_bits",0),12:("plank",None),13:("carriage",None)}
MANUAL={12:[[470,100],[520,200],[590,300]], 13:[[300,850],[360,870],[482,930],[340,930]]}
EXTRA_POS={5:[[300,590]],9:[[740,845],[430,590]],6:[[1040,538]]}
MANUAL_NEG={13:[[330,1040]]}
def interior_points(m,k=3):
    d=ndi.distance_transform_edt(m); pts=[]; dd=d.copy()
    for _ in range(k):
        y,x=np.unravel_index(dd.argmax(),dd.shape)
        if dd[y,x]<4: break
        pts.append([int(x),int(y)]); yy,xx=np.ogrid[:H,:Wd]; dd[(yy-y)**2+(xx-x)**2<(0.45*d[y,x]+25)**2]=0
    return pts
allc=np.zeros((H,Wd),bool)
for m in cm.values(): allc|=m
far=ndi.distance_transform_edt(~allc)>70
far[:60]=far[-60:]=False; far[:,:60]=far[:,-60:]=False
ys,xs=np.nonzero(far); rng=np.random.RandomState(0); sel=[]
cands=np.stack([xs,ys],1)
sel.append(cands[rng.randint(len(cands))])
for _ in range(5):  # farthest-point sampling
    dist=np.min(np.linalg.norm(cands[:,None,:]-np.array(sel)[None],axis=2),axis=1); sel.append(cands[dist.argmax()])
NEG=[[1000,650],[900,850],[1100,1000],[650,980],[330,300],[800,60]]
for x,y in NEG: assert not allc[y,x], ("negative inside a candidate mask",x,y)
prompts={}
cent={o:np.array(np.nonzero(cm[s])[::-1]).mean(1) if s is not None else np.array(MANUAL[o]).mean(0) for o,(n,s) in OBJ.items()}
for o,(name,src) in OBJ.items():
    pos=interior_points(cm[src],3) if src is not None else MANUAL[o]
    others=sorted([q for q in OBJ if q!=o],key=lambda q:np.linalg.norm(cent[q]-cent[o]))[:2]
    nb=[]
    for q in others:
        p=interior_points(cm[OBJ[q][1]],1) if OBJ[q][1] is not None else [MANUAL[q][0]]
        nb+=p
    pos=pos+EXTRA_POS.get(o,[])
    prompts[o]=dict(name=name,pos=pos,neg=NEG+nb+MANUAL_NEG.get(o,[]))
json.dump(prompts,open(W/"prompts_kf148.json","w"),indent=1)
pred=build_predictor(max_objects=16); m=pred.model
m.score_threshold_detection=0.05; m.new_det_thresh=0.05; m.masklet_confirmation_enable=False; m.hotstart_delay=0
sid=start(pred,W/"one_148"); out={}
for o,p in prompts.items():
    pts=torch.tensor([[x/Wd,y/H] for x,y in p["pos"]+p["neg"]],dtype=torch.float32)
    lab=torch.tensor([1]*len(p["pos"])+[0]*len(p["neg"]),dtype=torch.int32)
    r=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":pts,"point_labels":lab,"obj_id":o})["outputs"]
    ids=[int(i) for i in r["out_obj_ids"]]; ms=np.asarray(r["out_binary_masks"])
    print("after obj",o,p["name"],"-> returned ids",ids,"area of this obj",int(ms[ids.index(o)].sum()) if o in ids else None,flush=True)
fin={int(i):np.asarray(m_) for i,m_ in zip(r["out_obj_ids"],r["out_binary_masks"])}
np.savez_compressed(W/"kf148_masks.npz",ids=list(fin.keys()),masks=np.stack(list(fin.values())))
img=cv2.imread(str(W/"frames_png/00148.png")); ov=img.copy(); rng=np.random.RandomState(5)
cols={o:rng.randint(70,255,3).tolist() for o in fin}
for o,mk in fin.items():
    ov[mk]=(0.5*ov[mk]+0.5*np.array(cols[o])).astype(np.uint8)
for o,mk in fin.items():
    cs,_=cv2.findContours(mk.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov,cs,-1,cols[o],2)
    ys,xs=np.nonzero(mk); t=str(o); p=(int(xs.mean())-12,int(ys.mean())+10)
    cv2.putText(ov,t,p,cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),5); cv2.putText(ov,t,p,cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,255,255),2)
for o,p in prompts.items():
    for x,y in p["neg"]: cv2.circle(ov,(x,y),5,(0,0,255),-1)
    for x,y in p["pos"]: cv2.circle(ov,(x,y),5,(0,255,0),-1)
cv2.imwrite(str(W/"kf148_overlay.jpg"),cv2.resize(ov,None,fx=0.75,fy=0.75,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,85])

import sys, json, shutil
import numpy as np, cv2
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
P=json.load(open(W/"prompts_kf148.json")); pred=build_predictor(); relax_gates(pred)
def iou(a,b): u=(a|b).sum(); return float((a&b).sum()/u) if u else 1.0
masks={}
for short in (540,720,1078):
    d=W/f"res_{short}"; shutil.rmtree(d,ignore_errors=True); d.mkdir()
    im=cv2.imread(str(W/"frames_jpg/00148.jpg"))
    if short!=1078: im=cv2.resize(im,None,fx=short/1078,fy=short/1078,interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(d/"00000.jpg"),im,[cv2.IMWRITE_JPEG_QUALITY,95])
    sid=start(pred,d); r=seed_frame(pred,sid,0,P,0,0)["outputs"]
    masks[short]={int(i):cv2.resize(np.asarray(m).astype(np.uint8),(1232,1078),interpolation=cv2.INTER_NEAREST).astype(bool) for i,m in zip(r["out_obj_ids"],r["out_binary_masks"])}
    pred.handle_request({"type":"close_session","session_id":sid}); print(short,"objects",sorted(masks[short]),flush=True)
ref=masks[1078]; out={}
for s in (540,720):
    sc={o:iou(ref[o],masks[s].get(o,np.zeros_like(ref[o]))) for o in ref}
    # boundary agreement: fraction of native boundary pixels within 2 px of the low-res boundary
    bd=[]
    for o in ref:
        a=cv2.morphologyEx(ref[o].astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
        b=masks[s].get(o,np.zeros_like(ref[o])); b=cv2.morphologyEx(b.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
        dt=cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,3); bd.append(float((dt[a]<=2).mean()))
    out[s]=dict(mean_iou=float(np.mean(list(sc.values()))),min_iou=float(np.min(list(sc.values()))),per_obj={k:round(v,3) for k,v in sc.items()},boundary_within_2px=float(np.mean(bd)))
print(json.dumps(out)); json.dump(out,open(W/"res_quality.json","w"),indent=1)

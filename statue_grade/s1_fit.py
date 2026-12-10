"""Step 1.3-1.6: fit background + statue colour transforms from the aligned (orig, graded) pair; export .cube + JSON; validate with ffmpeg lut3d."""
import cv2, numpy as np, json, subprocess, sys, os
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import color
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import clean_mask
W="/tmp/claude-0/s/596377166730/scratchpad/work"; OUT="/home/user/base_app/statue_grade/out"; os.makedirs(OUT,exist_ok=True)
SIGMA=8.0; BOUNDARY_PX=3; HUBER=0.03; N=33
orig=cv2.cvtColor(cv2.imread(f"{W}/pair_orig.png"),cv2.COLOR_BGR2RGB).astype(np.float32)/255
gr=cv2.cvtColor(cv2.imread(f"{W}/pair_graded_aligned.png"),cv2.COLOR_BGR2RGB).astype(np.float32)/255
valid=cv2.imread(f"{W}/pair_valid.png",0)>0
H,Wd=orig.shape[:2]
# ---- statue masks (SAM 3.1, keyframe 148) at reference scale, per object
kf=np.load(f"{W}/kf148_masks.npz"); objm={}
for i,m in zip(kf["ids"],kf["masks"]):
    mc=clean_mask(m); objm[int(i)]=cv2.resize(mc.astype(np.float32),(Wd,H),interpolation=cv2.INTER_AREA)>0.5
names={k:v["name"] for k,v in json.load(open(f"{W}/prompts_kf148.json")).items()}
def lab(x): return color.rgb2lab(np.clip(x,0,1))
def mblur(img,m,s):  # masked-normalised Gaussian: only same-region pixels contribute
    mf=m.astype(np.float32); num=cv2.GaussianBlur(img*mf[...,None],(0,0),s); den=cv2.GaussianBlur(mf,(0,0),s)[...,None]
    return num/np.maximum(den,1e-4)
def inner(m,px): return ndi.binary_erosion(m,iterations=px) if px>0 else m
# ---- which statues did the reference actually convert? (data-driven, per object)
Lo,Lg=lab(cv2.GaussianBlur(orig,(0,0),SIGMA)),lab(cv2.GaussianBlur(gr,(0,0),SIGMA))
bgall=valid&~np.any(list(objm.values()),axis=0)
dE=color.deltaE_ciede2000(Lo,Lg)
rows={}
for i,m in objm.items():
    e=inner(m,12)&valid
    if e.sum()<200: rows[i]=dict(name=names.get(str(i)),px=int(e.sum()),note="too small"); continue
    rows[i]=dict(name=names.get(str(i)),px=int(e.sum()),dE_orig_vs_graded=float(np.median(dE[e])),
                 graded_b_star=float(np.median(Lg[...,2][e])),graded_a_star=float(np.median(Lg[...,1][e])),orig_b_star=float(np.median(Lo[...,2][e])))
bg_dE=float(np.median(dE[ndi.binary_erosion(bgall,iterations=12)]))
print("background median dE(orig->graded, blurred)",round(bg_dE,2))
for i,r in rows.items(): print(i,{k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()})
# rule: converted = graded is warm (b* clearly above the original's) AND changed more than the background did
conv={i for i,r in rows.items() if "dE_orig_vs_graded" in r and r["graded_b_star"]>-8.0 and r["dE_orig_vs_graded"]>1.5*bg_dE}  # converted = ended up warm/neutral (b*>-8) and changed clearly more than the background did
excluded={i:rows[i] for i in rows if i not in conv}
print("statue objects used for the statue fit:",sorted(conv),"| not converted by the reference (excluded from fit):",sorted(excluded))
S=np.any([objm[i] for i in conv],axis=0)&valid
Sfull=np.any(list(objm.values()),axis=0)
B=valid&~ndi.binary_dilation(Sfull,iterations=BOUNDARY_PX)
Sfit=inner(S,BOUNDARY_PX)&valid
# ---- fit pairs: masked-normalised Gaussian blur of both images
def pairs(region,stride=3):
    a=mblur(orig,region,SIGMA); b=mblur(gr,region,SIGMA)
    ys,xs=np.nonzero(region); sel=(ys%stride==0)&(xs%stride==0); ys,xs=ys[sel],xs[sel]
    return a[ys,xs],b[ys,xs],ys,xs
def feats(X,deg):
    r,g,b=X[:,0],X[:,1],X[:,2]; cols=[np.ones_like(r)]
    if deg>=1: cols+=[r,g,b]
    if deg>=2: cols+=[r*r,g*g,b*b,r*g,r*b,g*b]
    if deg>=3: cols+=[r**3,g**3,b**3,r*r*g,r*r*b,g*g*r,g*g*b,b*b*r,b*b*g,r*g*b]
    return np.stack(cols,1)
def huber_fit(X,Y,deg,lam=1e-4,it=25):
    F=feats(X,deg); w=np.ones(len(F)); 
    for _ in range(it):
        A=F.T@(F*w[:,None])+lam*np.eye(F.shape[1]); beta=np.linalg.solve(A,F.T@(Y*w[:,None]))
        r=np.linalg.norm(Y-F@beta,axis=1); w=np.where(r<=HUBER,1.0,HUBER/np.maximum(r,1e-9))
    return beta
def apply(beta,X,deg): return np.clip(feats(X,deg)@beta,0,1)
def de_rgb(a,b): return color.deltaE_ciede2000(color.rgb2lab(np.clip(a,0,1)[None]),color.rgb2lab(np.clip(b,0,1)[None]))[0]
def cv_degree(X,Y,ys,xs):
    fold=((ys//(H//4))+(xs//(Wd//4)))%4; res={}
    for deg in (1,2,3):
        e=[]
        for f in range(4):
            tr,te=fold!=f,fold==f
            if te.sum()<50 or tr.sum()<200: continue
            beta=huber_fit(X[tr],Y[tr],deg); e.append(np.median(de_rgb(apply(beta,X[te],deg),Y[te])))
        res[deg]=float(np.mean(e))
    return res
grid=np.stack(np.meshgrid(*[np.linspace(0,1,N)]*3,indexing="ij"),-1)  # [r,g,b,3]
gflat=grid.reshape(-1,3)
def build(region,tag):
    X,Y,ys,xs=pairs(region)
    cvres=cv_degree(X,Y,ys,xs); deg=min(cvres,key=cvres.get)
    beta=huber_fit(X,Y,deg); aff=huber_fit(X,Y,1)
    Xs=X[::max(1,len(X)//20000)]; tree=cKDTree(Xs); d,_=tree.query(gflat)
    d0,d1=0.04,0.20; w=np.clip(1-(d-d0)/(d1-d0),0,1); w=w*w*(3-2*w)
    # outside the observed colour range: carry over the colour SHIFT (out-in) of the nearest observed colours
    # (inverse-distance weighted, k=8) instead of extrapolating the polynomial/affine fit, which blows out.
    dk,ik=tree.query(gflat,k=8); wk=1/(dk+1e-3); wk/=wk.sum(1,keepdims=True)
    shift=(apply(beta,Xs,deg)-Xs)[ik]; far=gflat+(wk[...,None]*shift).sum(1)
    lut=w[:,None]*apply(beta,gflat,deg)+(1-w[:,None])*np.clip(far,0,1)
    lut=lut.reshape(N,N,N,3); lut=ndi.gaussian_filter(lut,sigma=(0.7,0.7,0.7,0)); lut=np.clip(lut,0,1)
    return dict(lut=lut,deg=deg,cv=cvres,beta=beta,aff=aff,n=len(X),support_d0=d0,support_d1=d1)
fitB=build(B,"bg"); fitS=build(Sfit,"statue")
print("CV held-out median dE2000 by degree  bg:",fitB["cv"]," statue:",fitS["cv"]," -> degrees",fitB["deg"],fitS["deg"])
def write_cube(path,lut,title):
    with open(path,"w") as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {N}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        for b in range(N):
            for g in range(N):
                for r in range(N): f.write("%.6f %.6f %.6f\n"%tuple(lut[r,g,b]))   # red fastest, as .cube requires
write_cube(f"{OUT}/grade_background.cube",fitB["lut"],"grade_background (water+sand), encoded BT.709 full-range RGB")
write_cube(f"{OUT}/grade_statue.cube",fitS["lut"],"grade_statue (bronze+patina), encoded BT.709 full-range RGB")
# ---- validate through ffmpeg lut3d (tetrahedral) on REF_ORIGINAL (frame 148 at reference scale)
def ff(lutf,outf):
    subprocess.run(["ffmpeg","-v","error","-y","-i",f"{W}/pair_orig.png","-vf",f"lut3d=file={lutf}:interp=tetrahedral",outf],check=True)
ff(f"{OUT}/grade_background.cube",f"{W}/val_bg.png"); ff(f"{OUT}/grade_statue.cube",f"{W}/val_statue.png")
vb=cv2.cvtColor(cv2.imread(f"{W}/val_bg.png"),cv2.COLOR_BGR2RGB).astype(np.float32)/255
vs=cv2.cvtColor(cv2.imread(f"{W}/val_statue.png"),cv2.COLOR_BGR2RGB).astype(np.float32)/255
def report(a,region,blurred):
    A=mblur(a,region,SIGMA) if blurred else a; G=mblur(gr,region,SIGMA) if blurred else gr
    return float(np.median(color.deltaE_ciede2000(lab(A)[region],lab(G)[region])))
Sall=inner(Sfull,BOUNDARY_PX)&valid
val={"statue_converted_objects":{"blurred":report(vs,Sfit,True),"raw":report(vs,Sfit,False),"identity_blurred":report(orig,Sfit,True),"identity_raw":report(orig,Sfit,False)},
     "statue_all_objects":{"blurred":report(vs,Sall,True),"raw":report(vs,Sall,False),"identity_blurred":report(orig,Sall,True)},
     "background":{"blurred":report(vb,B,True),"raw":report(vb,B,False),"identity_blurred":report(orig,B,True),"identity_raw":report(orig,B,False)}}
perobj={}
for i,m in objm.items():
    e=inner(m,BOUNDARY_PX)&valid
    if e.sum()>150: perobj[i]=dict(name=names.get(str(i)),used_in_fit=i in conv,median_dE2000_raw=float(np.median(color.deltaE_ciede2000(lab(vs)[e],lab(gr)[e]))),
                                   median_dE2000_blurred=float(np.median(color.deltaE_ciede2000(lab(mblur(vs,m&valid,SIGMA))[e],lab(mblur(gr,m&valid,SIGMA))[e]))))
print(json.dumps(val,indent=1)); print("per-object",{k:(round(v["median_dE2000_raw"],1),v["used_in_fit"]) for k,v in perobj.items()})
# composite preview of the reference frame with the two LUTs and the SAM mask (feathered), vs target
soft=cv2.GaussianBlur(Sfull.astype(np.float32),(0,0),1.5)[...,None]; comp=vs*soft+vb*(1-soft)
cv2.imwrite(f"{W}/val_composite.jpg",cv2.cvtColor((np.hstack([orig,comp,gr])*255).astype(np.uint8)[::2,::2].copy(),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,88])
params=dict(color_space="encoded BT.709 RGB, full range [0,1] (video decoded tv->pc with the BT.709 matrix); LUT domain 0..1",
  lut_size=N,interp_in_ffmpeg="tetrahedral",blur_sigma_px_at_reference_scale=SIGMA,reference_size=[Wd,H],boundary_exclusion_px=BOUNDARY_PX,
  blur_method="masked-normalised Gaussian (pixels of the other region never leak in)",robust_regression=dict(kind="Huber IRLS",delta=HUBER,ridge=1e-4,iterations=25),
  outside_support_blend=dict(d0=fitB["support_d0"],d1=fitB["support_d1"],fallback="nearest-observed-colour shift (k=8, inverse-distance) carried to unseen colours",lut_smoothing_sigma_cells=0.7),
  background=dict(poly_degree=fitB["deg"],cv_median_dE2000_by_degree=fitB["cv"],n_fit_pixels=fitB["n"],coefficients=fitB["beta"].tolist(),affine=fitB["aff"].tolist(),
                  note="background = everything not in a SAM statue mask (water, sand, plinth slabs, shadows)"),
  statue=dict(poly_degree=fitS["deg"],cv_median_dE2000_by_degree=fitS["cv"],n_fit_pixels=fitS["n"],coefficients=fitS["beta"].tolist(),affine=fitS["aff"].tolist(),
              objects_used=sorted(conv),objects_excluded_not_converted_in_reference={str(k):v for k,v in excluded.items()}),
  feature_order_degree3=["1","r","g","b","r2","g2","b2","rg","rb","gb","r3","g3","b3","r2g","r2b","g2r","g2b","b2r","b2g","rgb"],
  alignment=json.load(open(f"{W}/align.json")),match_frame=json.load(open(f"{W}/match.json")),
  validation_dE2000_median=val,per_object_dE2000=perobj,background_dE_orig_vs_graded_blurred=bg_dE)
json.dump(params,open(f"{OUT}/grade_params.json","w"),indent=1,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o))
print("wrote",os.listdir(OUT))

import cv2, numpy as np, json
W="/tmp/claude-0/s/596377166730/scratchpad/work"
f148=cv2.imread(f"{W}/frames_png/00148.png"); gr=cv2.imread(f"{W}/refs/ref_graded.jpg")
H,Wd=gr.shape[:2]
orig=cv2.resize(f148,(Wd,H),interpolation=cv2.INTER_AREA)
def prep(im):  # luminance-ish, local-contrast normalised, so bronze-vs-grey colour differences matter less
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); c=cv2.createCLAHE(3.0,(8,8)); return c.apply(g)
go,gg=prep(orig),prep(gr)
sift=cv2.SIFT_create(6000)
ko,do=sift.detectAndCompute(go,None); kg,dg=sift.detectAndCompute(gg,None)
bf=cv2.BFMatcher(); mm=bf.knnMatch(dg,do,k=2)
good=[a for a,b in mm if a.distance<0.8*b.distance]
src=np.float32([kg[m.queryIdx].pt for m in good]); dst=np.float32([ko[m.trainIdx].pt for m in good])
Hm,inl=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
inl=inl.ravel().astype(bool)
def resid(Hx,s,d):
    p=cv2.perspectiveTransform(s[None],Hx)[0]; return np.linalg.norm(p-d,axis=1)
r0=resid(Hm,src,dst)
print(f"SIFT matches {len(good)}, RANSAC inliers {inl.sum()}, inlier residual median {np.median(r0[inl]):.2f}px rms {np.sqrt((r0[inl]**2).mean()):.2f}px")
# ECC refinement on blurred gradient-magnitude images (colour-invariant), warp maps ORIGINAL coords -> GRADED coords for findTransformECC template=orig
def grad(im):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),2.0)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0); gy=cv2.Sobel(g,cv2.CV_32F,0,1); return cv2.magnitude(gx,gy)
Ho=np.linalg.inv(Hm).astype(np.float32)          # orig->graded
Hw=Ho.copy()
cc,Hw=cv2.findTransformECC(grad(orig),grad(gr),Hw,cv2.MOTION_HOMOGRAPHY,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-7),None,5)
print("ECC correlation (grad-mag):",round(float(cc),4))
# aligned graded in orig frame: sample graded at Hw(orig pts)
aligned=cv2.warpPerspective(gr,Hw,(Wd,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0))
valid=cv2.warpPerspective(np.full((H,Wd),255,np.uint8),Hw,(Wd,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
valid=cv2.erode(valid,np.ones((9,9),np.uint8))
# independent residual: re-match SIFT between orig and aligned graded, displacement stats (should be ~0)
ga=prep(aligned); k2,d2=sift.detectAndCompute(ga,None)
mm=bf.knnMatch(d2,do,k=2); g2=[a for a,b in mm if a.distance<0.8*b.distance]
s2=np.float32([k2[m.queryIdx].pt for m in g2]); t2=np.float32([ko[m.trainIdx].pt for m in g2])
disp=np.linalg.norm(s2-t2,axis=1); keep=disp<10
print(f"post-align re-match: {keep.sum()} pairs within 10px; displacement median {np.median(disp[keep]):.2f}px  p90 {np.percentile(disp[keep],90):.2f}px  rms {np.sqrt((disp[keep]**2).mean()):.2f}px")
# edge-based check: mean offset of strong edges via phase correlation on gradient maps
pc,resp=cv2.phaseCorrelate(grad(orig).astype(np.float64),grad(aligned).astype(np.float64))
print("residual global shift (phase corr) px:",np.round(pc,3),"response",round(resp,3))
cv2.imwrite(f"{W}/pair_orig.png",orig); cv2.imwrite(f"{W}/pair_graded_aligned.png",aligned); cv2.imwrite(f"{W}/pair_valid.png",valid)
json.dump(dict(sift_matches=len(good),ransac_inliers=int(inl.sum()),ransac_inlier_resid_median_px=float(np.median(r0[inl])),ransac_inlier_resid_rms_px=float(np.sqrt((r0[inl]**2).mean())),
  ecc_corr=float(cc),post_match_pairs=int(keep.sum()),post_disp_median_px=float(np.median(disp[keep])),post_disp_p90_px=float(np.percentile(disp[keep],90)),post_disp_rms_px=float(np.sqrt((disp[keep]**2).mean())),
  residual_shift_phasecorr_px=[float(pc[0]),float(pc[1])],homography_orig_to_graded=Hw.tolist(),size=[Wd,H]),open(f"{W}/align.json","w"),indent=1)
# difference visual: graded-original in Lab (chroma+lightness) so I can see what Gemini changed
lo=cv2.cvtColor(orig,cv2.COLOR_BGR2LAB).astype(np.float32); lg=cv2.cvtColor(aligned,cv2.COLOR_BGR2LAB).astype(np.float32)
lo=cv2.GaussianBlur(lo,(0,0),6); lg=cv2.GaussianBlur(lg,(0,0),6)
dE=np.linalg.norm(lg-lo,axis=2); dE[valid==0]=0
vis=cv2.applyColorMap(np.clip(dE*255/np.percentile(dE[valid>0],99),0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
side=np.hstack([orig,aligned,vis]); cv2.imwrite(f"{W}/pair_diff.jpg",cv2.resize(side,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,85])

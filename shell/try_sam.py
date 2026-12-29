import sys; from shell.sam import *
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 4); torch.set_flush_denormal(True); t=time.time(); S=Sam(); print("load",round(time.time()-t),flush=True)
view=lambda c:(np.clip(c,0,1)**GAMMA*255+.5).astype(np.uint8)
for i in map(int,sys.argv[1].split(",")):
    x=den(i); ox,oy=origin(i); cx,cy,w,h=track()[i]; cx-=ox; cy-=oy; t=time.time()
    side=1792; y0=int(np.clip(cy-side/2,0,CH-side)); S.image(view(x[y0:y0+side])); t1=time.time()-t
    p,m=S._ground(S.text1,2); 
    for k,n in enumerate(TEXT1):
        o=torch.argsort(-p[k])[:5].tolist(); print(i,n,[(round(float(p[k][q]),2),int((m[k][q]>0).sum()*(side/288)**2),*[int(v) for v in ((np.argwhere(m[k][q].numpy()>0).mean(0)[::-1]*side/288+[0,y0]) if (m[k][q]>0).any() else [0,0])]) for q in o])
    q=int(p[0].argmax()); z=m[0][q].numpy(); print("  shell expected bowl",int(cx),int(cy),int(w),int(h)); s=np.argwhere(z>0)*side/288; b=[s[:,1].min(),s[:,0].min()+y0,s[:,1].max(),s[:,0].max()+y0]; print("  shell box",[int(v) for v in b],"encode",round(t1,1),"total",round(time.time()-t,1),flush=True)
    c=[(b[0]+b[2])/2,(b[1]+b[3])/2]; sd=int(1.3*max(b[2]-b[0],b[3]-b[1])); X0=int(np.clip(c[0]-sd/2,0,max(CW-sd,0))); Y0=int(np.clip(c[1]-sd/2,0,max(CH-sd,0))); cl=x[Y0:Y0+sd,X0:X0+sd]; S.image(view(cl)); p,m=S._ground(S.text2,2)
    ch,cw=cl.shape[:2]; res={}
    for k,n in enumerate(TEXT2): q=int(p[k].argmax()); res[f"t{k}"]=m[k][q].numpy(); print("  close",n,round(float(p[k][q]),2),"area",round(float((res[f't{k}']>0).mean()),3))
    pt=[((cx-X0)/cw,(cy-Y0)/ch)]; mm,iou,_=S.refine(None,pt,[],multi=True); print("  bowl multi",[(round(float(a),2),round(float((q>0).mean()),3)) for a,q in zip(iou,mm)],"total",round(time.time()-t,1),flush=True)
    np.savez_compressed(WORK/f"try_{i}.npz",box=[X0,Y0,cw,ch],mm=mm,iou=iou,pt=pt,**res)

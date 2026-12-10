import sys, subprocess; sys.path.insert(0,'/home/user/base_app')
from p3.rd import *; from p3.m3 import classes, er
ys=np.load('/tmp/claude-0/s/984077962206/scratchpad/enc_float.npy').astype(np.float32); N0=30
def ydec(path,j):
    p=subprocess.run(["ffmpeg","-v","error","-i",path,"-vf",f"select=eq(n\\,{j})","-frames:v","1","-pix_fmt","gray","-f","rawvideo","-"],capture_output=True).stdout
    return np.frombuffer(p,np.uint8).reshape(H,W).astype(np.float32)
for j in (0,12):
    i=N0+j; x8=None
    for k,f in reader(SRC,step=1):
        if k==i: x8=f; break
    M=classes(i,x8.astype(np.float32)@LUMA); m=er(M['water'],5)
    r8=np.round(np.clip(ys[j],0,1)*255); print('frame',i,'float->RGB8 luma lapvar',round(lapv(r8@LUMA,m),3), ' orig(8bit decode) lapvar',round(lapv(x8.astype(np.float32)@LUMA,m),3))
    for nm in ("J_crf1_default","L_crf16_dither_none"):
        pth=f'/tmp/claude-0/s/984077962206/scratchpad/enc_{nm}.mp4'
        g=[gg for k,gg in reader(pth,step=1) if k==j][0]; print('  ',nm,'decoded RGB luma lapvar',round(lapv(g.astype(np.float32)@LUMA,m),3),' Y plane lapvar',round(lapv(ydec(pth,j),m),3))
    # theoretical: Y plane from float directly
    Y=(16+219*(np.clip(ys[j],0,1)@LUMA)); print('   ideal 8-bit Y plane (rounded) lapvar',round(lapv(np.round(Y),m),3),' unrounded',round(lapv(Y,m),3))

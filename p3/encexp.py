import sys, subprocess, time; sys.path.insert(0,'/home/user/base_app')
from p3.render3 import *
import p3.render3 as R
from p3.m3 import classes, er
from multiprocessing import Pool
N0,N=30,24
if __name__=="__main__":
    fr=[]
    for i,x in enumerate(iter_frames(SRCP,info)):
        if N0<=i<N0+N: fr.append((i,x))
        if i>=N0+N: break
    ys=np.load('/tmp/claude-0/s/984077962206/scratchpad/enc_float.npy').astype(np.float32)
    orig={i:(x*255) for i,x in fr}
    variants={"J_crf1_default":("", "1", ""),"K_crf1_dither_none":("", "1", ":sws_dither=none"),"L_crf16_dither_none":("", "16", ":sws_dither=none"),"M_crf16_dither_ed":("", "16", ":sws_dither=ed")}
    for nm,(xp,crf,dz) in variants.items():
        dst=f'/tmp/claude-0/s/984077962206/scratchpad/enc_{nm}.mp4'
        cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb48le","-s","1080x1920","-r","30000/1001","-i","-","-vf","scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"+dz+",format=yuv420p","-c:v","libx264","-profile:v","high","-preset","slow","-crf",crf]+(["-x264-params",xp] if xp else [])+["-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709","-color_range","tv",dst]
        pr=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for y in ys: pr.stdin.write((np.clip(y,0,1)*65535+.5).astype(np.uint16).tobytes())
        pr.stdin.close(); pr.wait()
        res=[]
        for j,g in reader(dst,step=1):
            i=N0+j
            if j in (0,12,23):
                yo=orig[i]@LUMA; M=classes(i,yo); m=er(M['water'],5); yg=g.astype(np.float32)@LUMA
                res.append(round(lapv(yg,m)/lapv(yo,m),2))
        import os; print(nm,res,round(os.path.getsize(dst)/1e6,2),'MB',flush=True)

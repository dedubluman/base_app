import subprocess, numpy as np, sys
W,H,N=1232,1078,433
out=np.lib.format.open_memmap('work/frames_u8.npy',mode='w+',dtype=np.uint8,shape=(N,H,W,3))
p=subprocess.Popen(['ffmpeg','-v','fatal','-i','inputs/dive.mov','-fps_mode','passthrough','-vf','scale=in_range=tv:in_color_matrix=bt709,format=rgb24','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE,bufsize=W*H*3*2)
i=0
while True:
    b=p.stdout.read(W*H*3)
    if len(b)<W*H*3: break
    out[i]=np.frombuffer(b,np.uint8).reshape(H,W,3); i+=1
p.wait(); out.flush(); print('decoded',i)

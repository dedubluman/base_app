import subprocess, numpy as np, sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
cmd = ['ffmpeg','-v','error','-i',str(ROOT/'input/dive.mov'),'-an',
       '-vf','scale=out_range=full:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int+bicubic,format=rgb48le',
       '-f','rawvideo','-pix_fmt','rgb48le','-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)
fsz = W*H*3*2
n=0
while True:
    buf = p.stdout.read(fsz)
    if len(buf) < fsz: break
    a = np.frombuffer(buf, np.uint16).reshape(H,W,3)
    np.save(SRC/f'{n:03d}.npy', a); n+=1
p.wait()
print('decoded', n, 'frames')
a = np.load(SRC/'000.npy'); print(a.dtype, a.shape, a.min(), a.max(), a.reshape(-1,3).mean(0)/65535)

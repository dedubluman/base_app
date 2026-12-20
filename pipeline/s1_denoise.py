"""Step 1: motion-compensated 5-frame temporal filter (float32) + edge-aware
guided deblocking of the flat water (removes the 16x16 H.264 macroblock grid)."""
import sys, time, multiprocessing as mp
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
SIGMA_T = 0.015      # temporal match tolerance (~4/255)
GF_R, GF_EPS = 20, 0.006**2

def gray8(f, s):
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return np.clip(g*255+.5,0,255).astype(np.uint8)

def denoise(i):
    cv2.setNumThreads(1)
    c = load_src(i)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gc = gray8(c, .5)
    acc = c.copy(); wsum = np.ones((H,W,1), np.float32)
    yy, xx = np.mgrid[0:H,0:W].astype(np.float32)
    for k in (-2,-1,1,2):
        j = i+k
        if j<0 or j>=N: continue
        nb = load_src(j)
        fl = dis.calc(gc, gray8(nb,.5), None)*2.0
        fl = cv2.resize(fl,(W,H),interpolation=cv2.INTER_LINEAR)
        wp = cv2.remap(nb, xx+fl[...,0], yy+fl[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        d = ((wp-c)**2).mean(-1)
        d = cv2.boxFilter(d,-1,(9,9))
        w = np.exp(-d/(2*SIGMA_T**2))[...,None].astype(np.float32) * (0.75 if abs(k)==2 else 1.0)
        acc += wp*w; wsum += w
        del nb, wp, fl, d, w
    tm = acc/wsum
    luma = cv2.cvtColor(tm, cv2.COLOR_RGB2GRAY)
    sm = np.stack([cv2.ximgproc.guidedFilter(luma, np.ascontiguousarray(tm[...,ch]), GF_R, GF_EPS) for ch in range(3)], -1)
    out = np.clip(sm, 0, 1)
    np.save(DN/f'{i:03d}.npy', to_u16(out))
    return i, float(np.abs(out-c).mean()*255)

if __name__ == '__main__':
    idx = [int(a) for a in sys.argv[1:]] or list(range(N))
    t=time.time()
    with mp.Pool(3) as p:
        for i,m in p.imap_unordered(denoise, idx):
            print(f'frame {i:02d} mean|delta|={m:.3f}/255  elapsed {time.time()-t:.0f}s', flush=True)

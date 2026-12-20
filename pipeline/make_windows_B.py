"""Crop windows (square, 4K px) that follow the diver (from pass-A coarse masks), and the cropped JPEG video for pass B."""
import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
from scipy.ndimage import gaussian_filter1d
S = 1152
cx=[];cy=[];bw=[];bh=[]
for i in range(N):
    z = np.load(WORK/f'masks/A/vg{i:03d}.npz'); ids=list(z['all_ids']); lg=z['logits'][ids.index(0)].astype(np.float32)
    m = cv2.resize((lg>0).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
    ys,xs = np.nonzero(m); cx.append((xs.min()+xs.max())/2); cy.append((ys.min()+ys.max())/2); bw.append(xs.max()-xs.min()); bh.append(ys.max()-ys.min())
cx=gaussian_filter1d(np.array(cx),1.5,mode='nearest'); cy=gaussian_filter1d(np.array(cy),1.5,mode='nearest')
x0=np.clip(np.round(cx-S/2),0,W-S).astype(int); y0=np.clip(np.round(cy-S/2),0,H-S).astype(int)
print('diver bbox (coarse) max w,h:', int(max(bw)), int(max(bh)), 'window', S, 'center range x', int(cx.min()),int(cx.max()),'y',int(cy.min()),int(cy.max()))
save_json(WORK/'winB.json', dict(S=S, x0=x0.tolist(), y0=y0.tolist()))
out = WORK/'sam_frames'/'diverB'; out.mkdir(parents=True, exist_ok=True)
for i in range(N):
    f = load_dn(i)[y0[i]:y0[i]+S, x0[i]:x0[i]+S]
    s = cv2.resize(f,(1008,1008),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out/f'{i:05d}.jpg'), cv2.cvtColor(np.clip(s*255+.5,0,255).astype(np.uint8),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,97])
print('windows ok')

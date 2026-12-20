import sys; sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
out = WORK/'sam_frames'/'clip'; out.mkdir(parents=True, exist_ok=True)
for i in range(N):
    f = load_dn(i)
    s = cv2.resize(f, (1920,1680), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out/f'{i:05d}.jpg'), cv2.cvtColor(np.clip(s*255+.5,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 97])
# single-frame 'image mode' folders for the references (kept at native 1060x928)
for k in (1,2):
    d = WORK/'sam_frames'/f'ref{k}'; d.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(ROOT/f'reference/ref{k}.jpg')); cv2.imwrite(str(d/'00000.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 97])
print('ok')

"""One contact sheet of the final masks: 12 frames, 1-px outlines (diver red, near col green, mid col yellow, right col magenta,
amphorae orange/white). Usage: python pipeline/qa_sheet.py out.jpg [frames...]"""
import sys
sys.path.insert(0, '/home/user/base_app/pipeline')
from common import *
COL = {1: (255, 0, 0), 2: (0, 255, 0), 3: (255, 255, 0), 4: (255, 0, 255), 5: (255, 160, 0), 6: (255, 200, 0), 7: (255, 255, 255)}
def cell(i, s=0.125):
    f = load_dn(i); im = cv2.resize((np.clip(f, 0, 1)*255).astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.imread(str(WORK/f'masks/final/lab_{i:03d}.png'), 0)
    # outline at the sheet's resolution (1 px): from nearest-resampled labels
    l = cv2.resize(lab, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST); im = np.ascontiguousarray(im)
    for k, c in COL.items():
        m = (l == k).astype(np.uint8)
        if m.sum() == 0: continue
        edge = (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0; im[edge] = c
    cv2.putText(im, str(i), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return im
if __name__ == '__main__':
    out = sys.argv[1]; fr = [int(a) for a in sys.argv[2:]] or [0, 6, 12, 18, 24, 30, 37, 44, 52, 58, 66, 72]
    cs = [cell(i) for i in fr]
    rows = [np.hstack(cs[r*4:(r+1)*4]) for r in range(len(cs)//4)]
    cv2.imwrite(out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

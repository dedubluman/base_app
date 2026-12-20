"""Per-frame render: stabilised 9:16 crop -> 1080x1920, base corrections, region LUT blend, vignette+glow (output coords)."""
import sys, time
sys.path.insert(0,'/home/user/base_app/pipeline')
from colorlib import *
from s5_fit import gain_field, CLASSES, base_correct
from scipy.ndimage import gaussian_filter1d
OW, OH = 1080, 1920
GRADED = WORK/'graded'; GRADED.mkdir(exist_ok=True)

class Ctx:
    def __init__(self):
        self.stab = load_json(WORK/'stab.json'); self.win = np.load(WORK/'crop_win.npy')
        m = np.load(WORK/'fit'/'model.npz'); self.A = m['A']; self.p = m['gain_p']; self.luts = {c: m[f'lut_{c}'] for c in CLASSES}
        st = load_json(WORK/'masks'/'stats_B.json') if (WORK/'masks'/'stats_B.json').exists() else load_json(WORK/'masks'/'stats_A.json')
        self.stats = {s['frame']: s for s in st}
        # diver centroid/height in output coords per frame, smoothed (stable glow placement)
        cx=[];cy=[];hd=[]
        for i in range(N):
            if i not in self.stats: cx.append(np.nan); cy.append(np.nan); hd.append(np.nan); continue
            s = self.stats[i]; b = s['bbox']; M = np.array(self.stab['M'][i]); x0,y0,cw,ch = self.win[i]
            c = M@np.array([s['centroid'][0], s['centroid'][1], 1.0]); sc = OW/cw
            cx.append((c[0]-x0)*sc); cy.append((c[1]-y0)*sc); hd.append((b[3]-b[1])*sc)
        f = lambda v: gaussian_filter1d(np.nan_to_num(np.array(v), nan=np.nanmean(v)), 2.0, mode='nearest')
        self.cx, self.cy, self.hd = f(cx), f(cy), f(hd)

def crop_warp(img, M, win, interp=cv2.INTER_LANCZOS4):
    """img (4K raw) -> native-scale crop (cw x ch) in stabilised coordinates -> resized to 1080x1920 (area)."""
    x0,y0,cw,ch = win
    Mi = np.linalg.inv(np.vstack([np.array(M),[0,0,1]]))
    T = np.array([[1,0,x0],[0,1,y0],[0,0,1]],float)
    Mo = (Mi@T)[:2]
    cwi, chi = int(round(cw)), int(round(ch))
    crop = cv2.warpAffine(img, Mo, (cwi,chi), flags=interp|cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(crop, (OW,OH), interpolation=cv2.INTER_AREA)

def load_alphas(i):
    a = cv2.imread(str(WORK/f'masks/final/alpha_{i:03d}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32)/255.0   # BGR order -> (diver, cols, amph)
    return a

def skin_chroma(out, a_d, sig=9.0, strength=0.8):
    """Specular sheen on wet skin comes out of the cyan source as pale blue-white patches. One-sided harmonisation of the diver's
    highlight chroma: where b* of a bright diver pixel is below the local (normalised-convolution) mean b*, pull it up towards it."""
    lab = srgb_to_lab(out); L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    w = a_d*np.clip((L-50.0)/20.0, 0, 1)
    den = cv2.GaussianBlur(w, (0, 0), sig) + 1e-4
    bt = cv2.GaussianBlur(b*w, (0, 0), sig)/den; at = cv2.GaussianBlur(a*w, (0, 0), sig)/den
    lab[..., 2] = b + strength*w*np.maximum(0, bt-b)
    lab[..., 1] = a + strength*w*np.maximum(0, at-a)*0.5
    return np.clip(lab_to_srgb(lab), 0, 1)

def render(i, ctx, save=True):
    f = load_dn(i); M = ctx.stab['M'][i]; win = ctx.win[i]
    img = crop_warp(f, M, win)
    al = crop_warp(load_alphas(i), M, win, cv2.INTER_LINEAR)
    a_d, a_c, a_a = [np.clip(al[...,k],0,1) for k in range(3)]
    sc = OW/win[2]
    # seabed halo around amphorae (smooth), water = remainder
    halo = cv2.GaussianBlur(cv2.dilate((a_a>0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(60*sc)|1,int(60*sc)|1))).astype(np.float32),(0,0),12*sc)
    a_s = np.maximum(a_a, halo*np.clip(1-a_d-a_c,0,1))
    a_s = np.minimum(a_s, np.clip(1-a_d-a_c,0,1))
    a_w = np.clip(1-a_d-a_c-a_s,0,1)
    x = flatten(base_correct(img, sc, np.clip(a_d+a_c,0,1), ctx.A), a_w)
    out = a_d[...,None]*apply_lut(x,ctx.luts['diver']) + a_c[...,None]*apply_lut(x,ctx.luts['columns']) + a_s[...,None]*apply_lut(x,ctx.luts['amphseabed']) + a_w[...,None]*apply_lut(x,ctx.luts['water'])
    out = skin_chroma(out, a_d)
    g = gain_field(ctx.p, (OH,OW), (ctx.cx[i], ctx.cy[i]), ctx.hd[i]).astype(np.float32)
    out = np.clip(out*g[...,None], 0, 1)
    if save:
        np.save(GRADED/f'{i:03d}.npy', to_u16(out))
        np.save(GRADED/f'w_{i:03d}.npy', (np.clip(a_d+a_c,0,1)*255+.5).astype(np.uint8))   # sharpening weight source
    return out, dict(a_d=a_d,a_c=a_c,a_s=a_s,a_w=a_w, base=x, raw=img)

"""SAM 3.1 image mode on the two reference stills (single-frame sessions). The diver comes from the text prompt 'person'
(id chosen by overlap with the mask transferred from the matching clip frame); columns/amphorae from point prompts placed at
interior points of the transferred masks (same recipe as the clip).  Saves ref-grid label maps + IoU vs the transferred masks.
Usage: python pipeline/s5_refsam.py <t1> <t2>"""
import sys, json
sys.path.insert(0, '/home/user/base_app/pipeline')
from common import *
from s5_register import RW, RH, ref_gray, frame_small, struct, ecc
import numpy as np, cv2
REF = WORK/'masks'/'ref'; REF.mkdir(parents=True, exist_ok=True)
OBJID = {'col_right':101, 'col_near':102, 'col_mid':103, 'amph_single':104, 'amph_pile':105, 'amph_small':106}
LABID = {'col_near':2, 'col_mid':3, 'col_right':4, 'amph_single':5, 'amph_pile':6, 'amph_small':7}

def transferred_labels(k, t):
    """frame label map (4K) -> ref grid via the registration homography (ref->frame grid)."""
    from s5_fit import register
    H, al, st = register(k, t)
    lab = cv2.imread(str(WORK/f'masks/final/lab_{t:03d}.png'), cv2.IMREAD_GRAYSCALE)
    l = cv2.resize(lab, (RW, RH), interpolation=cv2.INTER_NEAREST)
    lr = cv2.warpPerspective(l, H, (RW, RH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return lr, H, st

def make_seeds(lr):
    S = {}
    for name, oid in OBJID.items():
        m = (lr == LABID[name]).astype(np.uint8)
        if m.sum() < 60: continue
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        pts = []
        cand = np.argwhere(dt >= max(1.0, 0.45*dt.max()))
        if len(cand) == 0: continue
        first = cand[np.argmax(dt[cand[:, 0], cand[:, 1]])]; pts.append(first)
        for _ in range(3 if name.startswith('col') or name == 'amph_pile' else 0):
            d = np.min([np.linalg.norm(cand - p, axis=1) for p in pts], axis=0)
            if d.max() < 12: break
            pts.append(cand[np.argmax(d)])
        S[name] = dict(obj_id=oid, cls='x', points=[[float(p[1])/RW, float(p[0])/RH] for p in pts], labels=[1]*len(pts))
    return S

def run_sam(k, lr):
    import pass_a
    outdir = str(REF/f'R{k}')
    pass_a.run((0, 1, 0), outdir, mode='both', frames_src=str(WORK/'sam_frames'/f'ref{k}'), text='person', seeds=make_seeds(lr), tag=f'R{k}')
    return outdir

def assemble(k, lr, outdir):
    """-> label map on ref grid from SAM outputs; IoU per class vs transferred."""
    rimg, _ = ref_gray(k)
    lab = np.zeros((RH, RW), np.uint8); iou = {}
    z = np.load(f'{outdir}/vg000.npz'); ids = list(z['all_ids']); lg = z['logits'].astype(np.float32)
    best = None
    tm = lr == 1
    for j, o in enumerate(ids):
        m = cv2.resize(lg[j], (RW, RH), interpolation=cv2.INTER_CUBIC) > 0
        u = (m | tm).sum(); i_ = (m & tm).sum() / max(1, u)
        if best is None or i_ > best[0]: best = (i_, o, j)
    if best is not None:
        p = 1/(1+np.exp(-1.4*np.clip(cv2.resize(lg[best[2]], (RW, RH), interpolation=cv2.INTER_CUBIC), -12, 12)))
        gray = cv2.cvtColor(rimg, cv2.COLOR_RGB2GRAY)
        q = cv2.ximgproc.guidedFilter(gray, p.astype(np.float32), 4, 3e-4)
        dm = q > 0.5
        lab[dm] = 1; iou['diver'] = float(((dm & tm).sum())/max(1, (dm | tm).sum())); iou['diver_obj'] = int(best[1])
    kz = np.load(f'{outdir}/kf000.npz'); kids = list(kz['ids']); shp = kz['shape']
    mk = np.unpackbits(kz['masks'], axis=-1)[..., :shp[-1]]
    for name, oid in OBJID.items():
        if oid not in kids: continue
        m = mk[kids.index(oid)].reshape(shp[-2], shp[-1]).astype(np.uint8)
        if m.shape != (RH, RW): m = cv2.resize(m, (RW, RH), interpolation=cv2.INTER_NEAREST)
        m = (m > 0) & (lab == 0)
        lab[m] = LABID[name]
        tmm = lr == LABID[name]
        iou[name] = float((m & tmm).sum()/max(1, (m | tmm).sum()))
    cv2.imwrite(str(REF/f'lab_ref{k}.png'), lab)
    return lab, iou

if __name__ == '__main__':
    t1, t2 = int(sys.argv[1]), int(sys.argv[2]); res = {}
    for k, t in ((1, t1), (2, t2)):
        lr, H, st = transferred_labels(k, t)
        cv2.imwrite(str(REF/f'lab_xfer{k}.png'), lr)
        od = run_sam(k, lr)
        lab, iou = assemble(k, lr, od)
        res[k] = dict(t=t, iou=iou, ecc=st)
        print(f'ref{k} (frame {t}) SAM image-mode vs mask transferred from clip: ', {a: round(b, 3) if isinstance(b, float) else b for a, b in iou.items()}, flush=True)
    save_json(REF/'iou.json', res)

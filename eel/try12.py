"""Test masks on the 12 test pictures before the full run (carried mask = pure flow transport). EEL_TRY=1 python -m eel.try12"""
import json, sys
from multiprocessing import Pool
from .base import *
from . import carry as CR, masks as MK
from .prep import test_pictures


def one(n):
    import torch; torch.set_num_threads(1); cv2.setNumThreads(1)
    S = MK.Clicker(); c = (CR.pre(n)).astype(np.uint8); a = [k for k, v in ANCHOR.items() if v == n]
    if a: c = (M.outline(a[0], W // 2, H // 2) > .5).astype(np.uint8)
    else:                                               # the transported outline drifts over 100 pictures: here the detector's own shape stands in for the neighbour
        z = S.load(n); c = MK.one_blob(MK.to_half(MK.sig(z.z["moray eel|box|m"][0].astype(np.float32)), z.crop) > .5)
    m, r, how = MK.picture(S, n, c, c); MK.save(n, m, r, how); T = M.expect(n / FPS)[0]; d = (np.array(MK.bbox(m)) - T).astype(int).tolist()
    return f"f{n} t{n / FPS:.2f} {how} IoU carried {r['iou']:.3f} detector {r['det_iou']:.3f} ({r['det']} {r['detp']:.2f}) area {m.sum() / c.sum():.3f} box-table {d} skin {MK.skin_missed(n, m)[0]}" + " hist" + str(r["hist"]) + (f" OUTLINE IoU {MK.iou(m, c):.3f}" if a else "")


if __name__ == "__main__":
    N = [n for n in ([int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else test_pictures()) if (SAMD / f"{n:04d}.npz").exists()]
    with Pool(2) as P: [print(s, flush=True) for s in P.imap(one, N)]

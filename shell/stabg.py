"""luma and shell mask of the graded frames of version 2, for trimming the camera on what the video really shows. python -m shell.stabg cam_file (the camera grd2 was rendered with) -> work/stab_G2.npy, stab_S2.npy (half size), stab_G2.json"""
import sys, json
from multiprocessing import Pool
from shell.base import *
U = [int(i) for i in used()]; OUT, OUM = WORK / "stab_G2.npy", WORK / "stab_S2.npy"
def one(k):
    cv2.setNumThreads(1); np.load(OUT, mmap_mode="r+")[k] = (np.sqrt(np.clip(luma(f16(np.load(WORK / f"grd2/{U[k]:04d}.npy"))), 0, 1)) * 255 + .5).astype(np.uint8); np.load(OUM, mmap_mode="r+")[k] = cv2.resize(np.load(WORK / f"grdw2/{U[k]:04d}.npy")[..., 1], (OW // 2, OH // 2), interpolation=cv2.INTER_AREA); return k
if __name__ == "__main__":
    np.lib.format.open_memmap(OUT, "w+", np.uint8, (len(U), OH, OW)); np.lib.format.open_memmap(OUM, "w+", np.uint8, (len(U), OH // 2, OW // 2))
    with Pool(4) as P: print(len(P.map(one, range(len(U)), chunksize=8)))
    (WORK / "stab_G2.json").write_text(json.dumps(dict(cam=sys.argv[1])))

"""luma of the graded frames of version 1 (same camera as stab_L.npy) -> work/stab_G.npy: what a tracker sees in the finished picture, before anything new is rendered"""
from multiprocessing import Pool
from shell.base import *
U = [int(i) for i in used()]; OUT = WORK / "stab_G.npy"
def one(k): cv2.setNumThreads(1); np.load(OUT, mmap_mode="r+")[k] = (luma(f16(np.load(WORK / f"grd/{U[k]:04d}.npy"))).clip(0, 1) * 255 + .5).astype(np.uint8); return k
if __name__ == "__main__":
    np.lib.format.open_memmap(OUT, "w+", np.uint8, (len(U), OH, OW))
    with Pool(3) as P: print(len(P.map(one, range(len(U)), chunksize=8)))

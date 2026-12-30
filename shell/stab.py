"""raw used frames (no grade) seen through the camera of cam.npz: full-size luma (gamma .5, uint8) and half-size rgb (uint16), for tracking and mask voting. python -m shell.stab [cam file] -> work/stab_L.npy, stab_C.npy"""
import sys
from multiprocessing import Pool
from shell.base import *
from shell import cam as CM
U = [int(i) for i in used()]
def one(k):
    cv2.setNumThreads(1); i = U[k]; x = np.clip(CM.warp(den(i), CAM[i], origin(i), cv2.INTER_CUBIC), 0, 1); L = np.load(WORK / "stab_L.npy", mmap_mode="r+"); C = np.load(WORK / "stab_C.npy", mmap_mode="r+"); L[k] = (np.sqrt(np.clip(luma(x), 0, 1)) * 255 + .5).astype(np.uint8); C[k] = u16(cv2.resize(x, (OW // 2, OH // 2), interpolation=cv2.INTER_AREA)); return k
if __name__ == "__main__":
    CAM = np.load(WORK / (([a for a in sys.argv[1:] if a.endswith(".npz")] or ["cam.npz"])[0]))["M"]; n = len(U); f = WORK / "stab_done.txt"; done = set(f.read_text().split()) if f.exists() and "new" not in sys.argv else set()
    if not done: np.lib.format.open_memmap(WORK / "stab_L.npy", "w+", np.uint8, (n, OH, OW)); np.lib.format.open_memmap(WORK / "stab_C.npy", "w+", np.uint16, (n, OH // 2, OW // 2, 3)); f.write_text("")
    with Pool(4) as P, open(f, "a") as h:
        for k in P.imap_unordered(one, [k for k in range(n) if str(k) not in done]): h.write(f"{k} "); h.flush()
    print(n, "frames")

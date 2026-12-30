"""quick test of a camera before anything is rendered: raw luma of every output frame through cam2.npz (fractional times: blend of the two frames), then the trackers of jerk.py. python -m shell.preview [cam file]"""
import sys, json
from multiprocessing import Pool
from shell.base import *
from shell.timemap import build as tm
from shell import jerk as JK
U = [int(i) for i in used()]; M1 = np.load(WORK / "cam.npz")["M"]
def rel(M2, i, f=1.): T = np.linalg.inv(np.r_[M1[i], [[0, 0, 1]]]) @ np.r_[M2[i], [[0, 0, 1]]]; T = T[:2]; T = np.c_[T[:, :2], T[:, 2] * f]; T[:, 2] += T[:, :2] @ [.5, .5] - .5; return T
def one(a):
    j, cam = a; cv2.setNumThreads(1); u = float(tm()[0][j]); M2 = np.load(WORK / cam)["M"]; i = int(np.floor(u)); t = u - i; L = np.load(WORK / "stab_L.npy", mmap_mode="r"); GS = np.load(WORK / "guide_S.npy", mmap_mode="r"); w = lambda k: (cv2.warpAffine(np.array(L[U.index(k)]), rel(M2, k), (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), cv2.warpAffine(np.array(GS[U.index(k)]), rel(M2, k, .5), (OW // 2, OH // 2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)); A, S = w(i)
    if t > 0: B, T = w(i + 1); A, S = (1 - t) * A + t * B, (1 - t) * S + t * T
    O = np.load(WORK / "prev_L.npy", mmap_mode="r+"); O[j] = np.clip(A + .5, 0, 255).astype(np.uint8); Q = np.load(WORK / "prev_M.npy", mmap_mode="r+"); Q[j] = S.astype(np.uint8); return j
def track(a):
    j0, n = a; cv2.setNumThreads(1); L = np.load(WORK / "prev_L.npy", mmap_mode="r"); Q = np.load(WORK / "prev_M.npy", mmap_mode="r"); R = []
    for j in range(j0, j0 + n): R.append(JK.pair(np.array(L[j]), np.array(L[j + 1]), (cv2.resize(np.array(Q[j]), (OW, OH)) > 127).astype(np.uint8), None, j))
    return R
if __name__ == "__main__":
    cam = sys.argv[1] if len(sys.argv) > 1 else "cam2.npz"; np.lib.format.open_memmap(WORK / "prev_L.npy", "w+", np.uint8, (450, OH, OW)); np.lib.format.open_memmap(WORK / "prev_M.npy", "w+", np.uint8, (450, OH // 2, OW // 2)); p = int(os.environ.get("PROCS", 4))
    with Pool(p) as P: P.map(one, [(j, cam) for j in range(450)], chunksize=10); R = sum(P.map(track, [(j, min(15, 449 - j)) for j in range(0, 449, 15)], chunksize=1), [])
    (WORK / "jerk_preview.json").write_text(json.dumps(R)); JK.report(R)

"""Motion-compensated denoise of the used pictures (+-2), chroma stronger than luma. Resumable. python -m dive.den k n"""
import sys, json, time, os
import cv2
from pipeline.common import *
from pipeline import denoise as D
def main(k, n):
    cv2.setNumThreads(1); U = json.loads((WORK / "used.json").read_text()); U = np.array_split(U, n)[k].tolist(); (WORK / "den").mkdir(exist_ok=True); C = {}; t0 = time.time()
    N = len(list((WORK / "raw").glob("*.png")))
    for c, i in enumerate(U):
        o = WORK / "den" / f"{i:04d}.png"
        if o.exists(): continue
        for j in range(max(i - 2, 0), min(i + 3, N)):
            if j not in C: C[j] = load16(WORK / "raw" / f"{j:04d}.png")
        for j in [j for j in C if j < i - 2]: del C[j]
        r = D.denoise_frame(i, C, N); t = o.with_name(f"tmp{k}.png"); save16(t, r); os.replace(t, o)
        if c < 2 or c % 20 == 0: print(k, i, c + 1, len(U), round((time.time() - t0) / (c + 1), 1), "s each", flush=True)
    print(k, "done", flush=True)
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))

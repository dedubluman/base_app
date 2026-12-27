"""2. fit the three looks on the denoised frames A, B, C against the graded photos -> work/looks.pkl"""
import pickle
from .base import *


def looks():
    p = REPO / "work/looks.pkl"                          # one fit for both clips: the three photo pairs belong to clip 1
    if not p.exists():
        rs = lambda x: cv2.resize(x, (736, 1308), interpolation=cv2.INTER_AREA)
        r = M.fit_looks({k: rs(den(n)) for k, n in ANCHOR.items()}, {k: photo(REPO / f"refs/graded_{k}.jpg") for k in ANCHOR}); pickle.dump(r, open(p, "wb"))
    return pickle.load(open(p, "rb"))


if __name__ == "__main__":
    (WORK / "looks.pkl").unlink(missing_ok=True); looks()

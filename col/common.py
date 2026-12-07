import cv2, numpy as np, os
TERRA_OBJS = ("sculpt_r", "sculpt_ul", "amph_l", "pile")
def load_alphas(f, size, masks="col/refined"):
    """size = (w,h). Returns dict for grade(): column alpha + list of terracotta alphas (one per object)."""
    def A(n):
        p = f"{masks}/{n}/{f:05d}.png"
        return None if not os.path.exists(p) else cv2.resize(cv2.imread(p, 0), size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    d = {"column": A("column")}; d["terra"] = [a for a in (A(n) for n in TERRA_OBJS) if a is not None]
    return d

"""do the masks sit still on the shell? centre and size of every final mask in the camera of cam2.npz, against their own smoothed course in output time (sigma 4). A piece of crust that comes and goes shows here. python -m shell.steady [px]"""
import sys, json
from scipy.ndimage import gaussian_filter1d as G
from shell.base import *
from shell.timemap import build as tm
def course(cam="cam2.npz"):
    E = {int(k): v for k, v in json.loads((WORK / "edges.json").read_text()).items()}; U = sorted(E); M = np.load(WORK / cam)["M"]; J = np.interp(U, tm()[0], np.arange(450.)); c = np.array([(np.linalg.inv(np.r_[M[i], [[0, 0, 1]]]) @ [*E[i]["c"], 1])[:2] for i in U]); r = np.array([np.sqrt(E[i]["area"]) / np.hypot(*M[i][:, 0]) for i in U]); return U, J, c, r
if __name__ == "__main__":
    lim = float(sys.argv[1]) if len(sys.argv) > 1 else 1.; U, J, c, r = course(); u = tm()[0]; g = np.arange(450.); C = np.stack([np.interp(u, U, c[:, q]) for q in (0, 1)], 1); R = np.interp(u, U, r); st = np.diff(C, axis=0); sd = np.hypot(*(st - G(st, 4, axis=0, mode="nearest")).T); pd = np.hypot(*(C - G(C, 4, axis=0, mode="nearest")).T); rd = 100 * np.abs(R / G(R, 4, mode="nearest") - 1)
    print("mask centre in the output: step off the smoothed course max %.2f at %d, p95 %.2f; path off sigma 4 max %.2f at %d; size max %.1f %% at %d" % (sd.max(), sd.argmax(), np.percentile(sd, 95), pd.max(), pd.argmax(), rd.max(), rd.argmax()))
    q = np.flatnonzero(sd > lim); print("steps over", lim, [(int(j), round(float(sd[j]), 1), f"src {u[j]:.1f}-{u[j + 1]:.1f}") for j in q])

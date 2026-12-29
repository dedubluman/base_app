import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
N_SRC, N_OUT = 495, 450                      # usable source frames @60, output frames @30 (15.000 s)
F = [0, 120, 200, 272, 292, 312, 350, 430, 494]        # source frame (relative to the clip start)
V = [1.3, 1.3, 1.0, 1.0, 1.7, 1.0, 1.0, 1.3, 1.3]      # knots 3-7 are multiples of the slow speed s
SLOW = slice(2, 7)
def build():
    def run(s):
        v = np.array(V, float); v[SLOW] *= s; sp = PchipInterpolator(F, v); u = [0.0]
        for _ in range(N_OUT - 1): u.append(u[-1] + 2 * float(sp(min(u[-1], F[-1]))))   # 2 source frames per output frame at 1x
        return np.array(u), sp
    s = brentq(lambda s: run(s)[0][-1] - (N_SRC - 1), .1, .6); u, sp = run(s)
    for f in (183, 229): j = int(np.abs(u - f).argmin()); u = u + (f - u[j]) * np.exp(-((np.arange(N_OUT) - j) / 9.) ** 2)      # the two reference moments become real frames
    u[-1] = N_SRC - 1; near = np.rint(u); u = np.where(np.abs(u - near) < .12, near, u)  # snap to real frames when close
    return u, s, sp
if __name__ == "__main__":
    u, s, sp = build(); fl = u != np.floor(u); used = np.unique(np.r_[np.floor(u), np.ceil(u)])
    print("slow", round(s, 3), "synthetic", int(fl.sum()), "used source frames", len(used), "monotone", bool((np.diff(u) > 0).all()))
    print([(j / 30, round(float(u[j]), 1), round(float(sp(u[j])), 2)) for j in range(0, 450, 30)])

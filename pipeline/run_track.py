import sys; sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2, json, pickle
cv2.setNumThreads(1)
from pipeline.common import *
from pipeline import camera as CM
gray = [cv2.cvtColor(cv2.imread(str(WORK / f"sam_in_A/{i:05d}.jpg")), cv2.COLOR_BGR2GRAY) for i in range(N_FRAMES)]
masks = [cv2.imread(str(WORK / f"masks_A/{i:05d}.png"), 0) > 127 for i in range(N_FRAMES)]
T, inl = CM.track_background(gray, masks)
pickle.dump(dict(T=T, inl=inl), open(WORK / "track.pkl", "wb"))
C = CM.cumulative(T)
P = CM.decompose(C, FULL_W / 2, FULL_H / 2)
np.set_printoptions(suppress=True, linewidth=170)
print('inlier ratio min/median', np.min(inl[1:]), np.median(inl[1:]))
print('path (tx,ty,theta,lns) every 15 frames:\n', np.round(P[::15], 4))
for win in (15, 31, 45):
    Bs, P0, Ps = CM.stabilising_warps(C, win=win)
    print('win', win, 'max shake corr tx,ty px', np.abs(P0[:, :2] - Ps[:, :2]).max(0).round(1), 'theta deg %.2f' % np.degrees(np.abs(P0[:, 2] - Ps[:, 2]).max()), 'lns %.3f' % np.abs(P0[:, 3] - Ps[:, 3]).max())

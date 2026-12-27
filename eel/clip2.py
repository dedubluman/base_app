"""Second clip: the same moray in profile, mouth closed, one eye visible (EEL_CLIP=2). Its own measurements; look, masks, eyes, camera and finish are those of the first clip.
Original speed and length: every source picture once, no synthetic frames."""
import numpy as np
NSRC = 425
# read off a contact sheet (tiles of 322 x 573): frame, eel box x0 y0 x1 y1, eye centre. In source px: x 4.72
_T = np.array([(0, 72, 310, 242, 445, 102, 357), (30, 78, 303, 246, 430, 111, 349), (60, 86, 293, 258, 425, 118, 341), (90, 84, 293, 259, 425, 122, 342), (120, 80, 296, 262, 430, 118, 349), (150, 74, 296, 265, 430, 112, 351),
               (180, 64, 290, 263, 415, 106, 344), (210, 62, 283, 256, 410, 102, 334), (240, 62, 275, 264, 412, 105, 326), (270, 64, 275, 276, 408, 111, 326), (300, 58, 280, 281, 415, 106, 333), (330, 54, 298, 284, 435, 104, 360),
               (360, 55, 317, 280, 440, 104, 382), (390, 53, 317, 280, 440, 99, 380), (420, 48, 313, 268, 425, 90, 369), (424, 46, 313, 256, 425, 89, 369)], float)
EYE = np.array([(0, 28.7, 18.3, 3.4), (210, 32.3, 23.4, 5.8), (360, 33.9, 26.4, 8.5), (424, 33.9, 26.4, 8.5)]).T      # frame, half length, half width, lean


def table(fps): t = _T.copy(); t[:, 1:] *= 4.72; return np.column_stack([t[:, 0] / fps, t[:, 1:], *[np.interp(t[:, 0], EYE[0], e) for e in EYE[1:]]])
def weights(t):                                          # same drift of the three moods as in clip 1 (A, then B, C at the end), over this clip's length
    q = lambda a, b: (lambda z: z * z * (3 - 2 * z))(np.clip((t - a) / (b - a), 0, 1)); p, r = q(1., 7.5), q(11., 14.); return np.array([1 - p, p * (1 - r), r])
def ramp(): return np.arange(NSRC, dtype=float), [("real", n) for n in range(NSRC)]


GAIN = 1.22                                              # the same skin gets less light here (blue skin raw L 26 against 33-36 in clip 1): one constant for the whole clip, eel only, not the eye
def grade(M, B, G, x, alpha, eyes, wt, u, v, k):
    """M.grade() of the supplied code with two additions. Eel: raw colour kept inside the range the look was fitted on (this view shows brown flank, a* up to -9, b* up to 5; beyond the range the
    speckles turn pink). Background: open water and rock keep separate statistics, otherwise a bright seam forms where they meet"""
    import cv2
    q = np.ones((5, 5), np.uint8); y = x.copy(); y[..., 0] *= 1 + (GAIN - 1) * (1 - eyes); y[..., 1] = np.minimum(y[..., 1], -12.5); y[..., 2] = np.minimum(y[..., 2], .5)
    F = M.fill(np.where(eyes[..., None] > 0, x * eyes[..., None] + y * (1 - eyes[..., None]), y), cv2.erode((alpha > .97).astype(np.uint8), q) > 0, 1.5); P = M.fill(x, cv2.dilate((alpha > .03).astype(np.uint8), q) == 0, 1.5); wb = alpha < .03; we = ((alpha > .97) & (eyes < .02)).astype(np.float32); use = [i for i in range(3) if wt[i] > .003]
    s = M.blur(P[..., 2], 2.); core = cv2.morphologyEx((s < -6.5).astype(np.uint8), cv2.MORPH_OPEN, M.ELL(9)); n, l, st, _ = cv2.connectedComponentsWithStats(core); core = np.isin(l, [i for i in range(1, n) if st[i, 1] == 0 and st[i, 4] > 1500])      # open water: bluish and reaches the top of the frame
    o = (cv2.dilate(core.astype(np.uint8), M.ELL(5)) > 0) * (1 - M.ss(-6.5, -3.5, M.blur(P[..., 2], 1.))) if core.any() else np.zeros_like(alpha); o = np.clip(o, 0, 1).astype(np.float32); near = cv2.dilate((o > .02).astype(np.uint8), M.ELL(3)) > 0
    look = lambda z, w: sum(wt[i] * M.bg_look(B[i], z, w.astype(np.float32), u, v, k) for i in use)
    if core.any(): R, S = M.fill(P, ~near, 1.), M.fill(P, cv2.erode((o > .97).astype(np.uint8), M.ELL(2)) > 0, 1.); bg = look(R, wb & ~near) * (1 - o[..., None]) + look(S, o > .97) * o[..., None]
    else: bg = look(P, wb)
    eel = sum(wt[i] * M.eel_look(G[i], F, we, k) for i in use); t = eel[..., 1]; eel[..., 1] = np.where(t > 2, 2 + (t - 2) * .25, t); e = (eyes * alpha)[..., None]; eel = eel      # speckles pale, as in the photos (a* up to 3)
    eel = eel * (1 - e) + M.eye_look(x, wt, k) * e; a = alpha[..., None]; return bg * (1 - a) + eel * a

import cv2, numpy as np
def colour_mask(lab):                                                  # ungraded Lab of the whole frame at 960x840 -> rough diver + stick mask from colour alone. QA only, never a mask source
    y, x = np.mgrid[0:210, 0:240]; x, y = x / 120 - 1, y / 105 - 1; F = np.stack([np.ones_like(x), x, y, x*x, y*y, x*y, x**3, y**3, x*x*y, x*y*y], -1).reshape(-1, 10)
    lab = cv2.GaussianBlur(lab, (0, 0), 1.2); s = cv2.resize(lab, (240, 210), interpolation=cv2.INTER_AREA).reshape(-1, 3); w = np.ones(len(s))
    for _ in range(12):
        C = np.linalg.lstsq(F * w[:, None], s * w[:, None], rcond=None)[0]; r = s - F @ C; w = 1 / (1 + (r[:, 2] / 1.5) ** 2 + (np.minimum(r[:, 0], 0) / 6) ** 2 + (r[:, 1] / 2.5) ** 2)
    W = cv2.resize((F @ C).reshape(210, 240, 3).astype(np.float32), (960, 840)); r = lab - W
    m = (r[..., 2] > 3.5) | ((r[..., 0] < -11) & (r[..., 2] > 1)) | ((lab[..., 0] < .62 * W[..., 0]) & (lab[..., 0] < 26))
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

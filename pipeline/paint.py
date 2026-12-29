"""Two small painting helpers shared by the renderer and the show graphics."""
import cv2
import numpy as np


def to_bgra(img):
    return cv2.cvtColor(np.asarray(img.convert("RGBA")), cv2.COLOR_RGBA2BGRA)


def over(dst, src, x, y):
    """Alpha-paste a BGRA sprite onto a BGR or BGRA image, in place."""
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.uint16)
    d = dst[y0:y1, x0:x1]
    d[..., :3] = ((s[..., :3].astype(np.uint16) * a + d[..., :3].astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)
    if d.shape[2] == 4:
        d[..., 3] = np.maximum(d[..., 3], s[..., 3])

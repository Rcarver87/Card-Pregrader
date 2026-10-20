"""Image loading/saving that works with any path (spaces, unicode) and jpeg/png/tiff."""
import os
import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def is_image(path):
    return os.path.splitext(path)[1].lower() in EXTS and not os.path.basename(path).startswith(".")


def imread(path):
    data = np.fromfile(path, dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError("Could not read image: %s" % path)
    if im.dtype == np.uint16:
        im = (im / 257).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255.0
        im = (im[..., :3].astype(np.float32) * a + 255 * (1 - a)).astype(np.uint8)
    return im


def imwrite(path, im, quality=90):
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, im, params)
    if not ok:
        raise IOError("Could not encode " + path)
    buf.tofile(path)


def resize_max(im, max_side):
    h, w = im.shape[:2]
    s = max_side / float(max(h, w))
    if s >= 1:
        return im
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

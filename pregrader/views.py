"""Inspection views (contrast, edge, holo and surface views)."""
import cv2
import numpy as np

FULL_MAX = 2600


def boost(t, clip=4.0, grid=8):
    lab = cv2.cvtColor(t, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def high_contrast(t):
    b = boost(t, 3.0, 8).astype(np.float32)
    m = b.mean()
    return np.clip((b - m) * 1.7 + m, 0, 255).astype(np.uint8)


def equalized(t):
    lab = cv2.cvtColor(t, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.equalizeHist(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def inverted(t):
    return 255 - t


def emboss(t):
    g = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32)
    e = cv2.filter2D(g, -1, k) + 128 - g  # relief only
    e = cv2.normalize(e, None, 0, 255, cv2.NORM_MINMAX)
    e = boost(cv2.cvtColor(e.astype(np.uint8), cv2.COLOR_GRAY2BGR), 2.0)
    return e


def highpass(t, sigma=3.0):
    g = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
    hp = cv2.absdiff(g, cv2.GaussianBlur(g, (0, 0), sigma)).astype(np.float32)
    hi = np.percentile(hp, 99.7) or 1
    hp = np.clip(hp / hi * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hp, cv2.COLOR_GRAY2BGR)


def label(t, s, scale=0.7, color=(0, 0, 255)):
    t = t.copy()
    th = max(1, int(round(scale * 2.5)))
    cv2.putText(t, s, (6, int(26 * scale / 0.7)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 3, cv2.LINE_AA)
    cv2.putText(t, s, (6, int(26 * scale / 0.7)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
    return t


def fit(t, max_side=FULL_MAX):
    h, w = t.shape[:2]
    s = max_side / float(max(h, w))
    return t if s >= 1 else cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def card_crop(im, bbox, ppm, margin_mm=1.5):
    x0, x1, y0, y1 = bbox
    m = int(margin_mm * ppm)
    h, w = im.shape[:2]
    return im[max(0, int(y0) - m):min(h, int(y1) + m), max(0, int(x0) - m):min(w, int(x1) + m)], (max(0, int(x0) - m), max(0, int(y0) - m))


def full_views(card):
    v = fit(card)
    return {
        "01_original": v,
        "02_high_contrast": high_contrast(v),
        "03_equalized": equalized(v),
        "04_inverted": inverted(v),
        "05_emboss": emboss(v),
        "06_highpass": highpass(v),
    }


def _triple(t):
    return [t, boost(t), highpass(t, 2.0)]


def corner_sheet(im, lines, bbox, ppm, tile=420):
    x0, x1, y0, y1 = bbox
    S = int(5.5 * ppm); P = int(0.8 * ppm)
    h, w = im.shape[:2]
    cols = []
    for cn in ("TL", "TR", "BL", "BR"):
        xc = x0 if "L" in cn else x1; yc = y0 if "T" in cn else y1
        if lines.get("left") is not None and lines.get("top") is not None:
            sx = "left" if "L" in cn else "right"; sy = "top" if "T" in cn else "bottom"
            xc = np.polyval(lines[sx], yc); yc = np.polyval(lines[sy], xc)
        xa = int(xc - P) if "L" in cn else int(xc + P - S)
        ya = int(yc - P) if "T" in cn else int(yc + P - S)
        c = im[max(0, ya):min(h, ya + S), max(0, xa):min(w, xa + S)]
        c = cv2.resize(c, (tile, tile), interpolation=cv2.INTER_CUBIC)
        trip = _triple(c)
        names = ["as scanned", "boosted", "high-pass"]
        cols.append(np.vstack([cv2.copyMakeBorder(label(t, "%s %s" % (cn, n), 0.6), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t, n in zip(trip, names)]))
    return np.hstack(cols)


def edge_strips(im, lines, bbox, ppm, segs=3, width=1500):
    """4 strips (top, bottom, left, right), each segment shown as original / boosted / high-pass."""
    x0, x1, y0, y1 = bbox
    O = int(1.0 * ppm); D = int(2.5 * ppm); C = int(3.5 * ppm)
    h, w = im.shape[:2]
    def cr(ya, yb, xa, xb):
        return im[max(0, ya):min(h, yb), max(0, xa):min(w, xb)]
    yt = int(np.polyval(lines["top"], (x0 + x1) / 2)) if lines.get("top") is not None else int(y0)
    yb_ = int(np.polyval(lines["bottom"], (x0 + x1) / 2)) if lines.get("bottom") is not None else int(y1)
    xl = int(np.polyval(lines["left"], (y0 + y1) / 2)) if lines.get("left") is not None else int(x0)
    xr = int(np.polyval(lines["right"], (y0 + y1) / 2)) if lines.get("right") is not None else int(x1)
    strips = {
        "top": cr(yt - O, yt + D, int(x0) + C, int(x1) - C),
        "bottom": cr(yb_ - D, yb_ + O, int(x0) + C, int(x1) - C)[::-1],
        "left": np.ascontiguousarray(cr(int(y0) + C, int(y1) - C, xl - O, xl + D).transpose(1, 0, 2)),
        "right": np.ascontiguousarray(cr(int(y0) + C, int(y1) - C, xr - D, xr + O)[:, ::-1].transpose(1, 0, 2)),
    }
    out = {}
    for s, st in strips.items():
        L = st.shape[1]; parts = []
        for i in range(segs):
            p = st[:, i * L // segs:(i + 1) * L // segs]
            p = cv2.resize(p, (width, max(20, int(p.shape[0] * width / max(1, p.shape[1])))), interpolation=cv2.INTER_CUBIC)
            for t, n in zip(_triple(p), ["as scanned", "boosted", "high-pass"]):
                parts.append(cv2.copyMakeBorder(label(t, "%s %d/%d %s" % (s, i + 1, segs, n), 0.55), 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
            parts.append(np.full((10, width, 3), 200, np.uint8))
        out[s] = np.vstack(parts)
    return out

"""Card detection, deskew and centering measurement.

Measures border widths with: automatic border mode, resolution scaling, 120 readings per side,
sub-pixel edges, robust (trimmed) averaging, precision estimate and confidence flags.
"""
import math
import cv2
import numpy as np

CARD_ASPECT = 88.0 / 63.0  # standard Pokemon card
REF_LONG = 4150.0          # card long side (px) at ~1200 dpi, the calibration resolution
N_READ = 120               # readings per side


def lab(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)


def _score(L, bg, mode):
    if mode == "chroma":
        return np.hypot(L[..., 1] - 128, L[..., 2] - 128) * 1.5
    return np.linalg.norm(L - bg, axis=2)


def _bg(L):
    c = 40
    corners = np.concatenate([L[:c, :c].reshape(-1, 3), L[:c, -c:].reshape(-1, 3),
                              L[-c:, :c].reshape(-1, 3), L[-c:, -c:].reshape(-1, 3)])
    return np.median(corners, 0)


def _mask(d, k=15):
    m = (d > 25).astype(np.uint8) * 255
    m[:15, :] = 0; m[-15:, :] = 0; m[:, :15] = 0; m[:, -15:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    return m


def _card_rect(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (cx, cy), (rw, rh), ang = rect
    if rw < 10 or rh < 10:
        return None
    fill = cv2.contourArea(c) / (rw * rh)
    aspect = max(rw, rh) / min(rw, rh)
    area = rw * rh / float(mask.shape[0] * mask.shape[1])
    return dict(rect=rect, fill=fill, aspect=aspect, area=area)


def _rect_ok(r):
    return r is not None and r["fill"] > 0.9 and 1.30 < r["aspect"] < 1.50 and r["area"] > 0.15


def prepare(im):
    """Scale, orient to portrait, find the card, deskew. Returns dict."""
    scale = 1.0
    if max(im.shape[:2]) > 6000:
        im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        scale = 2.0
    if im.shape[1] > im.shape[0]:
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    L = lab(im)
    bg = _bg(L)
    mode = "chroma"
    r = _card_rect(_mask(_score(L, bg, "chroma")))
    if not _rect_ok(r):
        r2 = _card_rect(_mask(_score(L, bg, "lab")))
        if _rect_ok(r2) or (r is None) or (r2 is not None and r2["fill"] > r["fill"]):
            mode, r = "lab", r2
    if r is None:
        raise ValueError("No card found in the scan")
    (cx, cy), (rw, rh), ang = r["rect"]
    while ang > 45: ang -= 90
    while ang < -45: ang += 90
    h, w = im.shape[:2]
    if abs(ang) > 0.01:
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        im = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    L = lab(im)
    d = _score(L, bg, mode)
    d[:15, :] = 0; d[-15:, :] = 0; d[:, :15] = 0; d[:, -15:] = 0
    m = cv2.morphologyEx((d > 25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    ys, xs = np.where(m > 0)
    if len(xs) < 1000:
        raise ValueError("No card found in the scan")
    x0, x1 = np.percentile(xs, 0.5), np.percentile(xs, 99.5)
    y0, y1 = np.percentile(ys, 0.5), np.percentile(ys, 99.5)
    k = max(x1 - x0, y1 - y0) / REF_LONG
    return dict(im=im, L=L, d=d, bg=bg, mode=mode, angle=float(ang), scale=scale,
                bbox=(float(x0), float(x1), float(y0), float(y1)), k=k, rect=r)


def _cross(arr, level, lo, hi):
    """first sub-pixel index in [lo,hi) where arr rises through level."""
    lo = max(0, lo); hi = min(len(arr) - 1, hi)
    for j in range(lo, hi):
        if arr[j] < level <= arr[j + 1]:
            return j + (level - arr[j]) / max(1e-6, arr[j + 1] - arr[j])
    return None


def _profiles(P, side, n=N_READ, inner=True):
    L, d = P["L"], P["d"]
    x0, x1, y0, y1 = P["bbox"]
    k = P["k"]
    TH = 28.0
    hb = max(3, int(round(6 * k)))
    if side in ("top", "bottom"):
        pos = np.linspace(x0 + (x1 - x0) * 0.2, x0 + (x1 - x0) * 0.8, n).astype(int)
    else:
        pos = np.linspace(y0 + (y1 - y0) * 0.2, y0 + (y1 - y0) * 0.8, n).astype(int)
    out = []
    a10, a20, a45, a600 = [int(round(v * k)) for v in (10, 20, 45, 600)]
    a10 = max(a10, 4); a20 = max(a20, 8); a45 = max(a45, 18)
    for p in pos:
        band = slice(p - hb, p + hb + 1)
        if side == "top": prof = L[:, band].mean(1); dm = d[:, band].mean(1)
        elif side == "bottom": prof = L[::-1, band].mean(1); dm = d[::-1, band].mean(1)
        elif side == "left": prof = L[band, :].mean(0); dm = d[band, :].mean(0)
        else: prof = L[band, ::-1].mean(0); dm = d[band, ::-1].mean(0)
        nn = len(dm)
        hit = np.convolve((dm > 25).astype(np.float32), np.ones(5), "valid") >= 5
        idx = np.flatnonzero(hit)
        if not len(idx):
            continue
        e = int(idx[0])
        lo_v = np.median(dm[max(0, e - a20):max(1, e - 3)]) if e > 4 else 0.0
        hi_v = np.median(dm[e + 5:e + a20 + 5])
        es = _cross(dm, (lo_v + hi_v) / 2.0, e - 8, e + 8)
        if es is None:
            es = float(e)
        if not inner:
            out.append((int(p), es, None)); continue
        ref = np.median(prof[e + a10:e + a45], 0)
        draw = np.linalg.norm(prof - ref, axis=1)
        dd = np.convolve(draw, np.ones(5) / 5, "same")
        above = dd > TH
        cs = np.concatenate([[0], np.cumsum(above)])
        w8 = int(round(8 * max(k, 0.5))); w40 = int(round(40 * max(k, 0.5)))
        inn = None
        for i in range(e + a20, min(nn - w40 - 1, e + a600)):
            if above[i:i + w8].all() and (cs[i + w40] - cs[i]) >= 0.8 * w40:
                inn = i; break
        if inn is None:
            out.append((int(p), es, None)); continue
        hi2 = np.median(draw[inn + 3:inn + 3 + w8 * 2])
        isub = _cross(draw, hi2 / 2.0, inn - w8, inn + 3)
        if isub is None:
            isub = float(inn)
        out.append((int(p), es, isub))
    return pos, out


def _robust(v, k):
    v = np.asarray(v, float)
    win = 4 * max(k, 0.5)
    counts = [(np.abs(v - c) <= win).sum() for c in v]
    best = v[int(np.argmax(counts))]
    cl = v[np.abs(v - best) <= win]
    med = np.median(cl)
    mad = 1.4826 * np.median(np.abs(cl - med))
    keep = cl[np.abs(cl - med) <= max(2.5 * mad, 0.75)]
    if len(keep) < 3:
        keep = cl
    mean = float(np.mean(keep))
    se = float(np.std(keep) / math.sqrt(len(keep))) if len(keep) > 1 else 5.0
    return mean, se, len(keep), cl


def split(a, b):
    """pixel widths -> ('51-49', percent_a_float)"""
    pa = 100.0 * a / (a + b)
    ia = int(math.floor(pa + 0.5))
    return "%d-%d" % (ia, 100 - ia), pa


def _split_se(a, b, sa, sb):
    return 100.0 * math.hypot(b * sa, a * sb) / (a + b) ** 2


def measure(P):
    res = {}
    readings = {}
    for s in ("top", "bottom", "left", "right"):
        pos, out = _profiles(P, s)
        readings[s] = out
        widths = [inn - e for _, e, inn in out if inn is not None]
        if len(widths) < 0.25 * N_READ:
            res[s] = None; continue
        mean, se, nk, cl = _robust(widths, P["k"])
        outer = float(np.median([e for _, e, inn in out]))
        res[s] = dict(px=mean, se=se, n=nk, frac=len(cl) / float(N_READ),
                      spread=float(np.percentile(widths, 90) - np.percentile(widths, 10)),
                      outer=outer)
    C = dict(sides=res, readings=readings)
    if all(res[s] for s in res):
        t, b, l, r = (res[s]["px"] for s in ("top", "bottom", "left", "right"))
        C["TB"], C["tb_pct"] = split(t, b)
        C["SS"], C["ss_pct"] = split(l, r)
        C["tb_se"] = _split_se(t, b, res["top"]["se"], res["bottom"]["se"])
        C["ss_se"] = _split_se(l, r, res["left"]["se"], res["right"]["se"])
        C["worst"] = max(C["tb_pct"], 100 - C["tb_pct"], C["ss_pct"], 100 - C["ss_pct"])
    else:
        C["TB"] = C["SS"] = None
        C["worst"] = None
    return C

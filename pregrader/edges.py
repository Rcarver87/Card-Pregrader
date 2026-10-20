"""Dense outer-edge tracing + robust line fits (shared by wear + overlay)."""
import numpy as np


def _first_run(sub, run=3):
    s = sub[:-2] & sub[1:-1] & sub[2:] if run == 3 else sub
    has = s.any(0)
    idx = np.argmax(s, 0).astype(float)
    idx[~has] = np.nan
    return idx


def trace(P, step=2, thr=25.0):
    """For every `step` px along each side return (positions, outer-edge coordinate in image px)."""
    d = P["d"]; h, w = d.shape
    x0, x1, y0, y1 = P["bbox"]; k = P["k"]
    O = int(60 * k) + 10
    out = {}
    m = d > thr
    xs = np.arange(int(x0 + (x1 - x0) * 0.06), int(x0 + (x1 - x0) * 0.94), step)
    ys = np.arange(int(y0 + (y1 - y0) * 0.06), int(y0 + (y1 - y0) * 0.94), step)
    a = max(0, int(y0) - O); b = min(h, int(y0) + O)
    out["top"] = (xs, a + _first_run(m[a:b, xs]))
    a = min(h, int(y1) + O); b = max(0, int(y1) - O)
    out["bottom"] = (xs, a - 1 - _first_run(m[b:a, xs][::-1]))
    a = max(0, int(x0) - O); b = min(w, int(x0) + O)
    out["left"] = (ys, a + _first_run(m[ys, a:b].T))
    a = min(w, int(x1) + O); b = max(0, int(x1) - O)
    out["right"] = (ys, a - 1 - _first_run(m[ys, b:a][:, ::-1].T))
    return out


def fit_line(pos, val):
    ok = ~np.isnan(val)
    p, v = pos[ok].astype(float), val[ok]
    if len(p) < 10:
        return None
    c = np.polyfit(p, v, 1)
    for _ in range(3):
        r = v - np.polyval(c, p)
        s = max(0.5, 1.4826 * np.median(np.abs(r - np.median(r))))
        keep = np.abs(r) < 2.5 * s
        c = np.polyfit(p[keep], v[keep], 1)
    return c


def fit_all(tr):
    return {s: fit_line(*tr[s]) for s in tr}

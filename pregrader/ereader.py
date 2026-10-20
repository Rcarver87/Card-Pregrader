"""e-Reader (dual-border) centering.

e-Reader era cards (Expedition, Aquapolis, Skyridge, e-series) are printed with deliberately wide LEFT and
BOTTOM borders (dash marks / dot-code strip).  Collector convention (PSA is said to follow it, and to be lenient
on e-Reader fronts) compares the two wide borders with each other (left vs bottom) and the two thin borders with
each other (top vs right), each measured from the card edge to the inner coloured art/text panel - not to the
dash marks and not to the dot code.

Method per side: many readings along a straight stretch of the panel edge.  For each reading every
border->non-border transition inside the border is found; the panel edge is the transition depth shared by
(nearly) every reading, so dash marks, the e-logo and small text that only occur in some readings are ignored.
The readings at that depth are then fitted with a straight line (outliers trimmed) and evaluated at the middle
of the side.
"""
import math
import numpy as np
from . import centering

N_READ = 120
TH = 28.0
# stretch of each side used for the panel edge (fractions along the side, card coordinates)
#   left: text panel only (clear of the top-left Stage/evolution swoosh and the bottom weakness swoosh)
#   bottom: right part of the bottom edge (clear of the e-logo and the weakness swoosh)
RANGES = {"top": [(0.40, 0.88)], "right": [(0.20, 0.80)], "left": [(0.52, 0.84)], "bottom": [(0.55, 0.84)]}
ALT_RANGES = {"top": [(0.20, 0.90)], "right": [(0.10, 0.90)], "left": [(0.20, 0.90)], "bottom": [(0.20, 0.90)]}


def ppm_of(P):
    x0, x1, y0, y1 = P["bbox"]
    return ((x1 - x0) / 63.0 + (y1 - y0) / 88.0) / 2.0


def _band(P, side, p, hb):
    L, d = P["L"], P["d"]
    band = slice(max(0, p - hb), p + hb + 1)
    if side == "top": return L[:, band].mean(1), d[:, band].mean(1)
    if side == "bottom": return L[::-1, band].mean(1), d[::-1, band].mean(1)
    if side == "left": return L[band, :].mean(0), d[band, :].mean(0)
    return L[band, ::-1].mean(0), d[band, ::-1].mean(0)


def _outer(dm):
    hit = np.convolve((dm > 25).astype(np.float32), np.ones(5), "valid") >= 5
    idx = np.flatnonzero(hit)
    if not len(idx):
        return None
    e = int(idx[0])
    lo_v = np.median(dm[max(0, e - 20):max(1, e - 3)]) if e > 4 else 0.0
    hi_v = np.median(dm[e + 5:e + 25])
    es = centering._cross(dm, (lo_v + hi_v) / 2.0, e - 8, e + 8)
    return float(es if es is not None else e), e


def _positions(P, side, ranges, n):
    x0, x1, y0, y1 = P["bbox"]
    a, b = (x0, x1) if side in ("top", "bottom") else (y0, y1)
    # fractions are in card coordinates; bottom/right profiles are read from the far edge but positions are not mirrored
    pos = []
    per = max(10, n // len(ranges))
    for f0, f1 in ranges:
        pos += list(np.linspace(a + (b - a) * f0, a + (b - a) * f1, per))
    return np.array(pos).astype(int)


def _side_reads(P, side, ranges, n=N_READ):
    ppm = ppm_of(P)
    hb = max(3, int(round(0.13 * ppm)))
    pos = _positions(P, side, ranges, n)
    raw = []
    for p in pos:
        prof, dm = _band(P, side, p, hb)
        o = _outer(dm)
        if o is None:
            continue
        raw.append((int(p), o[0], o[1], prof))
    if len(raw) < 10:
        return None
    a0, a1 = int(round(0.25 * ppm)), int(round(1.0 * ppm))
    ref = np.median(np.array([prof[e + a0:e + a1].reshape(-1, 3).mean(0) for _, _, e, prof in raw]), 0)
    sm = max(3, int(round(0.1 * ppm)) | 1)
    lo, hi = int(round(0.3 * ppm)), int(round(14 * ppm))
    sus = max(3, int(round(0.25 * ppm)))
    reads = []
    for p, es, e, prof in raw:
        draw = np.linalg.norm(prof - ref, axis=1)
        dd = np.convolve(draw, np.ones(sm) / sm, "same")
        nb = dd > TH
        seg = nb[e + lo:min(len(nb) - sus - 1, e + hi)]
        tr = []
        for j in np.flatnonzero(~seg[:-1] & seg[1:]):
            i = e + lo + j + 1
            if not nb[i:i + sus].all():
                continue
            hi2 = np.median(draw[i + 2:i + 2 + sus * 2])
            isub = centering._cross(draw, hi2 / 2.0, i - sus, i + 2)
            tr.append(float(isub if isub is not None else i) - es)
        reads.append((p, es, tr))
    return reads


def _fit(P, side, reads):
    ppm = ppm_of(P)
    allw = np.array([w for _, _, tr in reads for w in tr])
    if not len(allw):
        return None
    n = len(reads)
    tol = 0.35 * ppm
    cand = np.unique(np.round(allw / (0.05 * ppm)) * 0.05 * ppm)
    sup = np.array([sum(1 for _, _, tr in reads if any(abs(w - c) <= tol for w in tr)) for c in cand])
    best = float(cand[int(np.argmax(sup))])
    support = float(sup.max()) / n
    pts = []
    for p, es, tr in reads:
        near = [w for w in tr if abs(w - best) <= 2 * tol]
        if near:
            pts.append((p, es, min(near, key=lambda w: abs(w - best))))
    if len(pts) < 8:
        return None
    pp = np.array([q[0] for q in pts], float); ww = np.array([q[2] for q in pts], float)
    keep = np.ones(len(ww), bool)
    for _ in range(4):
        A = np.vstack([pp[keep], np.ones(keep.sum())]).T
        coef = np.linalg.lstsq(A, ww[keep], rcond=None)[0]
        res = ww - (coef[0] * pp + coef[1])
        mad = 1.4826 * np.median(np.abs(res[keep])) if keep.sum() > 3 else 1.0
        nk = np.abs(res) <= max(2.5 * mad, 0.02 * ppm)
        if nk.sum() < 6 or (nk == keep).all():
            keep = nk if nk.sum() >= 6 else keep
            break
        keep = nk
    A = np.vstack([pp[keep], np.ones(keep.sum())]).T
    coef = np.linalg.lstsq(A, ww[keep], rcond=None)[0]
    x0, x1, y0, y1 = P["bbox"]
    mid = (x0 + x1) / 2.0 if side in ("top", "bottom") else (y0 + y1) / 2.0
    res = ww[keep] - (coef[0] * pp[keep] + coef[1])
    sd = float(np.std(res))
    first = [tr[0] for _, _, tr in reads if tr]  # naive 'first non-border pixel' read, for comparison
    return dict(px=float(coef[0] * mid + coef[1]), slope=float(coef[0]), se=sd / math.sqrt(keep.sum()), std=sd,
                n=int(keep.sum()), frac=keep.sum() / float(n), support=support,
                naive_std=float(np.std(first)) if first else None, naive_median=float(np.median(first)) if first else None,
                outer=float(np.median([q[1] for q in pts])), coef=(float(coef[0]), float(coef[1])),
                lines=[(int(pp[i]), float(pts[i][1]), float(pts[i][1] + ww[i])) for i in np.flatnonzero(keep)])


def measure_side(P, side):
    best = None
    for rng in (RANGES[side], ALT_RANGES[side]):
        reads = _side_reads(P, side, rng)
        if not reads:
            continue
        f = _fit(P, side, reads)
        if f and (best is None or f["support"] > best["support"] + 0.1):
            best = f
        if best and best["support"] >= 0.6:
            break
    return best


def pattern(P, sides=None):
    """dash marks / dot-code strip inside the left and bottom borders. returns dict side -> description or None."""
    ppm = ppm_of(P)
    out = {}
    for side, w in (sides or {}).items():
        if not w:
            out[side] = None; continue
        reads = _side_reads(P, side, [(0.04, 0.96)], n=400)
        if not reads:
            out[side] = None; continue
        # fraction of the outer border band (0.4 mm .. panel-0.4 mm) that is not border colour, per reading
        hb = max(3, int(round(0.13 * ppm)))
        a0, a1 = int(round(0.25 * ppm)), int(round(1.0 * ppm))
        fr = []
        refs = []
        for p, es, tr in reads:
            prof, dm = _band(P, side, p, hb)
            refs.append(prof[int(es) + a0:int(es) + a1].reshape(-1, 3).mean(0))
        ref = np.median(np.array(refs), 0)
        for p, es, tr in reads:
            prof, dm = _band(P, side, p, hb)
            s0, s1 = int(es + 0.4 * ppm), int(es + w["px"] - 0.4 * ppm)
            if s1 - s0 < 0.8 * ppm:
                fr.append(0.0); continue
            fr.append(float((np.linalg.norm(prof[s0:s1] - ref, axis=1) > TH).mean()))
        fr = np.array(fr)
        on = fr > 0.25
        runs = []; i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j < len(on) and on[j]: j += 1
                runs.append(j - i); i = j
            else:
                i += 1
        step = (reads[-1][0] - reads[0][0]) / max(1, len(reads) - 1) / ppm  # mm per reading
        dashes = sum(1 for r in runs if 0.2 <= r * step <= 3.0)
        long_strip = sum(r for r in runs if r * step > 3.0) * step
        desc = None
        if dashes >= 6:
            desc = "%d dash marks" % dashes
        elif long_strip > 20:
            desc = "dot-code strip %.0f mm" % long_strip
        out[side] = desc
    return out


def clean_depth(P, side):
    """depth (px) of the plain border before any printing (dash marks, e-logo, dot code) along the whole side."""
    reads = _side_reads(P, side, [(0.06, 0.94)], n=240)
    if not reads:
        return None
    firsts = [tr[0] for _, _, tr in reads if tr]
    if not firsts:
        return None
    return max(0.0, float(np.percentile(firsts, 3)) - 0.3 * ppm_of(P))


def marks_C(P, C):
    """standard centering result with the left/bottom border widths cut back to the plain part, so the wear
    check does not report the printed dash marks / e-logo / dot code as border marks."""
    out = {"sides": {}}
    for s, v in C["sides"].items():
        if v is None or s not in ("left", "bottom"):
            out["sides"][s] = v; continue
        cd = clean_depth(P, s)
        out["sides"][s] = dict(v, px=min(v["px"], cd)) if cd is not None else None
    return out


def measure(P):
    sides = {s: measure_side(P, s) for s in ("top", "bottom", "left", "right")}
    C = dict(sides=sides, layout="ereader")
    if all(sides.values()):
        t, b, l, r = (sides[s]["px"] for s in ("top", "bottom", "left", "right"))
        C["LB"], C["lb_pct"] = centering.split(l, b)
        C["TR"], C["tr_pct"] = centering.split(t, r)
        C["lb_se"] = centering._split_se(l, b, sides["left"]["se"], sides["bottom"]["se"])
        C["tr_se"] = centering._split_se(t, r, sides["top"]["se"], sides["right"]["se"])
        C["worst"] = max(C["lb_pct"], 100 - C["lb_pct"], C["tr_pct"], 100 - C["tr_pct"])
    else:
        C["LB"] = C["TR"] = None; C["worst"] = None
    return C


def detect(P, C=None):
    """-> (is_ereader, reason, C_ereader)"""
    if C is None:
        C = measure(P)
    s = C["sides"]
    if not all(s.values()):
        return False, "panel not found on all sides", C
    lr = s["left"]["px"] / max(1e-6, s["right"]["px"]); bt = s["bottom"]["px"] / max(1e-6, s["top"]["px"])
    ppm = ppm_of(P)
    mm = {k: v["px"] / ppm for k, v in s.items()}
    # physical sanity: e-Reader thin borders ~2-4.5 mm, wide borders ~4.5-10 mm, and each pair roughly alike
    sane = (all(1.8 <= mm[k] <= 4.5 for k in ("top", "right")) and all(4.5 <= mm[k] <= 10.5 for k in ("left", "bottom"))
            and 0.35 <= mm["left"] / (mm["left"] + mm["bottom"]) <= 0.65
            and 0.35 <= mm["top"] / (mm["top"] + mm["right"]) <= 0.65
            and min(v["support"] for v in s.values()) >= 0.5)
    C["mm"] = mm
    if not sane:
        return False, "standard (L/R %.2fx, B/T %.2fx; borders %s mm not e-Reader-like)" % (
            lr, bt, "/".join("%.1f" % mm[k] for k in ("top", "right", "left", "bottom"))), C
    pat = pattern(P, {"left": s["left"], "bottom": s["bottom"]}) if (lr > 1.3 or bt > 1.3) else {}
    C["pattern"] = pat; C["ratios"] = (lr, bt)
    has_pat = any(pat.values())
    if lr > 1.5 and bt > 1.5 and has_pat:
        return True, "wide left/bottom borders (L/R %.1fx, B/T %.1fx) + %s" % (lr, bt, "; ".join("%s: %s" % (k, v) for k, v in pat.items() if v)), C
    if lr > 1.8 and bt > 1.8:
        return True, "wide left/bottom borders (L/R %.1fx, B/T %.1fx)" % (lr, bt), C
    return False, "standard (L/R %.2fx, B/T %.2fx%s)" % (lr, bt, ", pattern: " + ", ".join(v for v in pat.values() if v) if has_pat else ""), C

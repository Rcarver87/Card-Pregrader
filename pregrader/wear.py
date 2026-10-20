"""Edge / corner wear and border surface marks.

whitening = pixels inside the card edge band that are much paler/less colourful than the border;
the outermost few px on top/left are ignored (scanner leaves a thin white line there).
New: dense edge tracing with robust line fit -> nicks = local inward dips of the edge,
corners compared against an ideal rounded corner.
"""
import math
import cv2
import numpy as np
from . import edges as E
from . import damage as DMG

NOMINAL_R_MM = 3.2
SIDES = ("top", "bottom", "left", "right")


def _px_per_mm(P):
    x0, x1, y0, y1 = P["bbox"]
    return ((x1 - x0) / 63.0 + (y1 - y0) / 88.0) / 2.0


def _unroll(arr, side, pos, line, O, D):
    """strip[depth, along] with depth 0 = fitted outer edge line, positive = into card."""
    dep = np.arange(-O, D)
    base = np.polyval(line, pos)
    h, w = arr.shape[:2]
    if side == "top":
        rows = np.clip(np.round(base)[None, :].astype(int) + dep[:, None], 0, h - 1); return arr[rows, pos[None, :]]
    if side == "bottom":
        rows = np.clip(np.round(base)[None, :].astype(int) - dep[:, None], 0, h - 1); return arr[rows, pos[None, :]]
    if side == "left":
        cols = np.clip(np.round(base)[None, :].astype(int) + dep[:, None], 0, w - 1); return arr[pos[None, :], cols]
    cols = np.clip(np.round(base)[None, :].astype(int) - dep[:, None], 0, w - 1); return arr[pos[None, :], cols]


def _to_img(side, line, along, depth):
    base = np.polyval(line, along)
    if side == "top": return along, base + depth
    if side == "bottom": return along, base - depth
    if side == "left": return base + depth, along
    return base - depth, along


def analyze(P, C, is_back=False, marks_C=None):
    L = P["L"]; d = P["d"]; k = P["k"]
    ppm = _px_per_mm(P)
    # light blur so print halftone dots (resolved on 1200+ dpi scans) don't read as white specks
    sig = max(0.8, 0.05 * ppm)
    Lb = cv2.GaussianBlur(L, (0, 0), sig)
    chroma = np.hypot(Lb[..., 1] - 128, Lb[..., 2] - 128)
    Lc = Lb[..., 0]
    tr = E.trace(P, step=1)
    fl = E.fit_all(tr)
    pale = P["mode"] == "lab"
    res = dict(edges={}, corners={}, marks=[], blobs=[], reliable=not pale, ppm=ppm, lines=fl)
    border_px = {s: (C["sides"][s]["px"] if C["sides"].get(s) else 0.045 * 63 * ppm) for s in SIDES}
    O = int(round(0.8 * ppm)); D = int(round(1.0 * ppm))   # 0.8mm outside, 1mm inside
    for s in SIDES:
        pos, val = tr[s]
        line = fl[s]
        if line is None:
            res["edges"][s] = dict(score=None); continue
        dev = val - np.polyval(line, pos)
        if s in ("bottom", "right"):
            dev = -dev
        dev = np.nan_to_num(dev, nan=0.0)
        dev_s = np.convolve(dev, np.ones(3) / 3, "same")
        # reference colour of the border just inside the band
        ins = slice(int(1.5 * ppm), int(2.5 * ppm))
        strip_c = _unroll(chroma, s, pos, line, O, int(3 * ppm))
        strip_L = _unroll(Lc, s, pos, line, O, int(3 * ppm))
        rc = strip_c[O + ins.start:O + ins.stop]; rl = strip_L[O + ins.start:O + ins.stop]
        cthr, lthr = _thresholds(rc, rl, is_back or not pale)
        sc = strip_c[:O + D]; sl = strip_L[:O + D]
        white = (sl > lthr) & ((sc < cthr) if cthr is not None else True)
        skip = int(round((0.12 if s in ("top", "left") else 0.05) * ppm)) + 2  # scanner white line
        white[:O + skip] = False
        # missing material: between fitted line and the actual edge (nick)
        miss = np.zeros_like(white)
        nick_thr = max(1.5, 0.12 * ppm)
        for i in np.flatnonzero(dev_s > nick_thr):
            miss[O:O + int(round(dev[i])) + 1, i] = True
        m = (white | miss).astype(np.uint8)
        n, lab_, st, cen = cv2.connectedComponentsWithStats(m)
        blobs = []
        min_area = max(10, 0.004 * ppm * ppm)  # ~0.004 mm2
        for i in range(1, n):
            a = st[i, 4]
            if a < min_area:
                continue
            along = pos[min(len(pos) - 1, int(cen[i][0]))]
            depth = cen[i][1] - O
            x, y = _to_img(s, line, along, depth)
            blobs.append(dict(side=s, x=float(x), y=float(y), area_mm2=a / ppm ** 2,
                              length_mm=st[i, 2] / ppm, kind="nick" if miss[lab_ == i].mean() > 0.5 else "whitening"))
        area = sum(b["area_mm2"] for b in blobs)
        nicks = int((np.diff(np.concatenate([[0], (dev_s > nick_thr).astype(int), [0]])) == 1).sum())
        rough = float(np.std(np.clip(dev, -3 * ppm, 3 * ppm)) / ppm * 1000)  # microns
        length_mm = len(pos) / ppm
        res["edges"][s] = dict(white_mm2=area, nicks=nicks, blobs=len(blobs), rough_um=rough,
                               per100=area / length_mm * 100, line=line)
        res["blobs"] += blobs
    # corners
    m_card = (d > 25).astype(np.uint8)
    radii = {}
    for cn in ("TL", "TR", "BL", "BR"):
        radii[cn] = corner_radius(P, fl, cn, m_card, ppm)
    rv = [v for v in radii.values() if v]
    r_card = float(np.clip(np.median(rv), 2.6, 4.4)) if rv else NOMINAL_R_MM
    res["corner_radius_mm"] = r_card
    for cn in ("TL", "TR", "BL", "BR"):
        sx = "left" if "L" in cn else "right"; sy = "top" if "T" in cn else "bottom"
        if fl[sx] is None or fl[sy] is None:
            res["corners"][cn] = dict(score=None); continue
        x0, x1, y0, y1 = P["bbox"]
        xg = x0 if "L" in cn else x1; yg = y0 if "T" in cn else y1
        xc = float(np.polyval(fl[sx], yg)); yc = float(np.polyval(fl[sy], xg))
        dx = 1 if "L" in cn else -1; dy = 1 if "T" in cn else -1
        r = r_card * ppm
        B = int(r * 1.6)
        X0 = int(round(xc)) if dx > 0 else int(round(xc)) - B
        Y0 = int(round(yc)) if dy > 0 else int(round(yc)) - B
        X0 = max(0, X0); Y0 = max(0, Y0)
        sub = m_card[Y0:Y0 + B, X0:X0 + B]
        yy, xx = np.mgrid[Y0:Y0 + sub.shape[0], X0:X0 + sub.shape[1]]
        u = (xx - xc) * dx; v = (yy - yc) * dy  # distance into card from each edge line
        cxr = r; cyr = r
        inside = (u >= 0) & (v >= 0)
        incirc = ((u - cxr) ** 2 + (v - cyr) ** 2 <= r * r) | (u >= cxr) | (v >= cyr)
        ideal = inside & incirc
        dist_in = np.minimum(np.where(u >= cxr, v, np.inf), np.where(v >= cyr, u, np.inf))
        rr = np.hypot(u - cxr, v - cyr)
        dist_in = np.where((u < cxr) & (v < cyr), r - rr, dist_in)
        tol = max(1.0, 0.06 * ppm)
        core = ideal & (dist_in > tol)
        cc = chroma[Y0:Y0 + sub.shape[0], X0:X0 + sub.shape[1]]
        ll = Lc[Y0:Y0 + sub.shape[0], X0:X0 + sub.shape[1]]
        ring_ref = ideal & (dist_in > 1.5 * ppm) & (dist_in < 2.5 * ppm)
        skipc = (0.12 * ppm + 2)
        if ring_ref.sum() > 50:
            cthr, lthr = _thresholds(cc[ring_ref], ll[ring_ref], is_back or not pale)
        else:
            cthr, lthr = (26.0, 170.0)
        wh = (ll > lthr) & ((cc < cthr) if cthr is not None else True)
        lo = skipc if ("T" in cn or "L" in cn) else tol
        geo_tol = 0.2 * ppm  # die-cut corners vary a little; only count clearly missing material
        bad = core & (dist_in < 1.0 * ppm) & ((((sub == 0) | wh) & (dist_in > max(lo, geo_tol))) | (wh & (sub > 0) & (dist_in > lo)))
        area = bad.sum() / ppm ** 2
        radius = radii[cn]
        res["corners"][cn] = dict(white_mm2=float(area), radius_mm=radius, excess_mm=(radius - r_card) if radius else 0.0, x=xc + dx * r * 0.3, y=yc + dy * r * 0.3,
                                  box=(X0, Y0, B))
        if area > 0.01:
            ys_, xs_ = np.where(bad)
            res["blobs"].append(dict(side=cn, x=float(X0 + xs_.mean()), y=float(Y0 + ys_.mean()), area_mm2=float(area),
                                     length_mm=0, kind="corner"))
    res["marks"] = border_marks(P, marks_C or C, fl, ppm, pale)
    # outline-shape / shading / colour-continuity / crease checks (do not rely on white pixels only)
    try:
        dm = DMG.analyze(P, C, fl, r_card, ppm, is_back=is_back, pale=pale)
        ev = dm["events"]
        if not pale:
            ev = ev + DMG.face_creases(P, C, ppm)
        res["damage"] = ev; res["damage_debug"] = dict(corners=dm["corners"], sides=dm["sides"])
    except Exception as ex:  # never let the extra checks break a run
        res["damage"] = []; res["damage_debug"] = dict(error=str(ex))
    score(res)
    return res


def _thresholds(rc, rl, colourful):
    """whitening thresholds from the border's own colour spread (handles coarse halftone prints)."""
    ci = float(np.median(rc)); li = float(np.median(rl))
    if colourful:
        return min(ci * 0.65, float(np.percentile(rc, 0.3))), max(li + 6, float(np.percentile(rl, 99.7)))
    return None, max(li + 18, float(np.percentile(rl, 99.7)) + 4)


def corner_radius(P, fl, cn, m_card, ppm):
    sx = "left" if "L" in cn else "right"; sy = "top" if "T" in cn else "bottom"
    if fl[sx] is None or fl[sy] is None:
        return None
    x0, x1, y0, y1 = P["bbox"]
    xg = x0 if "L" in cn else x1; yg = y0 if "T" in cn else y1
    xc = float(np.polyval(fl[sx], yg)); yc = float(np.polyval(fl[sy], xg))
    dx = 1 if "L" in cn else -1; dy = 1 if "T" in cn else -1
    for t in np.arange(0, 4 * NOMINAL_R_MM * ppm, 0.5):
        X = int(round(xc + dx * t / math.sqrt(2))); Y = int(round(yc + dy * t / math.sqrt(2)))
        if m_card[max(0, Y - 1):Y + 2, max(0, X - 1):X + 2].all():
            return t / (math.sqrt(2) - 1) / ppm
    return None


def border_marks(P, C, fl, ppm, pale):
    """Dark marks / light specks on the flat border (where they are detectable)."""
    im = P["im"]; L = P["L"][..., 0]
    h, w = L.shape
    if any(C["sides"].get(s) is None for s in SIDES) or any(fl[s] is None for s in SIDES):
        return []
    x0, x1, y0, y1 = P["bbox"]
    tl = np.polyval(fl["top"], (x0 + x1) / 2); bl = np.polyval(fl["bottom"], (x0 + x1) / 2)
    ll = np.polyval(fl["left"], (y0 + y1) / 2); rl = np.polyval(fl["right"], (y0 + y1) / 2)
    m = np.zeros((h, w), np.uint8)
    e = int(0.6 * ppm); g = int(0.5 * ppm)
    bt, bb, bL, bR = (C["sides"][s]["px"] for s in SIDES)
    cr = int(NOMINAL_R_MM * ppm * 1.2)
    m[int(tl + e):int(tl + bt - g), int(ll + cr):int(rl - cr)] = 1
    m[int(bl - bb + g):int(bl - e), int(ll + cr):int(rl - cr)] = 1
    m[int(tl + cr):int(bl - cr), int(ll + e):int(ll + bL - g)] = 1
    m[int(tl + cr):int(bl - cr), int(rl - bR + g):int(rl - e)] = 1
    L8 = np.clip(L, 0, 255).astype(np.uint8)
    ks = int(0.9 * ppm) | 1
    med = cv2.medianBlur(L8, min(ks, 99) if min(ks, 99) % 2 else min(ks, 99) - 1).astype(np.float32)
    dif = med - L
    out = []
    for kind, mk in (("dark mark", (dif > 30)), ("light speck", (dif < -22))):
        b = (mk & (m > 0)).astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab_, st, cen = cv2.connectedComponentsWithStats(b)
        for i in range(1, n):
            a = st[i, 4] / ppm ** 2
            if a >= 0.01:
                out.append(dict(kind=kind, x=float(cen[i][0]), y=float(cen[i][1]), area_mm2=float(a),
                                size_mm=float(max(st[i, 2], st[i, 3]) / ppm)))
    out = _drop_text(out, (x0, x1, y0, y1), ppm)
    out.sort(key=lambda r: -r["area_mm2"])
    return out[:25]


def _drop_text(marks, bbox, ppm):
    """Printed text in the border (copyright / set line on modern cards) shows up as a row of dark marks."""
    x0, x1, y0, y1 = bbox
    dark = [m for m in marks if m["kind"] == "dark mark"]
    keep = [m for m in marks if m["kind"] != "dark mark"]
    for m in dark:
        horiz = min(m["y"] - y0, y1 - m["y"]) < min(m["x"] - x0, x1 - m["x"])
        n = 0
        for o in dark:
            if o is m: continue
            if horiz and abs(o["y"] - m["y"]) < 0.8 * ppm and abs(o["x"] - m["x"]) < 12 * ppm: n += 1
            if not horiz and abs(o["x"] - m["x"]) < 0.8 * ppm and abs(o["y"] - m["y"]) < 12 * ppm: n += 1
        if n < 3:
            keep.append(m)
    return keep


def _band(v, cuts):
    """map penalty value to 10..1 using ascending cuts for 9,8,7,..."""
    s = 10
    for c in cuts:
        if v > c: s -= 1
    return max(1, s)


def score(res):
    for s, e in res["edges"].items():
        if "white_mm2" not in e:
            continue
        pen = e["per100"]  # whitened mm2 per 100 mm of edge
        sc = _band(pen, [0.02, 0.06, 0.15, 0.35, 0.7, 1.2, 2.0])
        sc = min(sc, _band(e["rough_um"], [35, 55, 80, 120, 170, 250]))
        e["score"] = sc
    for cn, c in res["corners"].items():
        if "white_mm2" not in c:
            continue
        sc = _band(c["white_mm2"], [0.01, 0.03, 0.08, 0.18, 0.35, 0.6, 1.0])
        if c.get("excess_mm") is not None:
            # a worn corner is rounder than the card's other corners
            sc = min(sc, _band(c["excess_mm"], [0.2, 0.35, 0.6, 0.9, 1.3, 1.8]))
        c["score"] = sc
    # The white-pixel check alone over-calls modern / coarse-halftone borders: a light reading (7-9) only
    # counts when the outline / colour-continuity check found something on the same edge or corner.
    if "damage" in res and not res.get("damage_debug", {}).get("error"):
        hit = {ev["where"] for ev in res["damage"] if "crease" not in ev["kind"]}
        for grp in (res["edges"], res["corners"]):
            for k, e in grp.items():
                if e.get("score") is not None and 7 <= e["score"] < 10 and k not in hit:
                    e["raw_score"] = e["score"]; e["score"] = 10
    # extra damage findings (corner dents, shape, notches, creases)
    for ev in res.get("damage", []):
        sev = ev.get("sev", 1.0); w = ev["where"]; k = ev["kind"]
        if "crease" in k:
            continue  # handled as a grade cap / flag in analyze.grade_estimate
        if "dent" in k or "shape" in k:
            cap = 8 if sev < 1.4 else 7
        else:
            cap = 9 if sev < 1.5 else (8 if sev < 3 else 7)
        tgt = res["corners"].get(w) if w in res["corners"] else res["edges"].get(w)
        if tgt is not None and tgt.get("score") is not None:
            tgt["score"] = min(tgt["score"], cap)
    res["creases"] = [e for e in res.get("damage", []) if "crease" in e["kind"]]
    es = [e["score"] for e in res["edges"].values() if e.get("score")]
    cs = [c["score"] for c in res["corners"].values() if c.get("score")]
    big_marks = [m for m in res["marks"] if m["area_mm2"] > 0.03]
    res["edge_min"] = min(es) if es else None
    res["corner_min"] = min(cs) if cs else None
    res["surface_flags"] = len(big_marks)

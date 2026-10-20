"""Full pregrade pipeline for one scan."""
import json
import math
import os
import re
import time
import cv2
import numpy as np
from . import imgio, centering, wear, views, ereader

FRONT_BANDS = [(55, 10), (60, 9), (65, 8), (70, 7), (80, 6), (85, 5), (90, 4)]   # PSA front centering
BACK_BANDS = [(75, 10), (90, 9), (95, 8)]


def ppm_of(P):
    x0, x1, y0, y1 = P["bbox"]
    return ((x1 - x0) / 63.0 + (y1 - y0) / 88.0) / 2.0


def text_orientation(P):
    """ratio of dark text in bottom vs top half (fronts have attack text at the bottom)."""
    im = P["im"]; x0, x1, y0, y1 = [int(v) for v in P["bbox"]]
    c = cv2.resize(im[y0:y1, x0:x1], (630, 880), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    m = (bh > 40) & (g < 110)
    top = m[60:380, 50:580].mean(); bot = m[500:820, 50:580].mean()
    return bot / (top + 1e-6)


def border_hsv(P):
    """median HSV of the border on each side (1-2 mm in from the edge)."""
    im = P["im"]; x0, x1, y0, y1 = [int(v) for v in P["bbox"]]; ppm = ppm_of(P)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    a = int(1 * ppm); b = int(2 * ppm)
    sides = [hsv[y0 + a:y0 + b, x0 + b:x1 - b], hsv[y1 - b:y1 - a, x0 + b:x1 - b],
             hsv[y0 + b:y1 - b, x0 + a:x0 + b], hsv[y0 + b:y1 - b, x1 - b:x1 - a]]
    return [np.median(s.reshape(-1, 3), 0) for s in sides]


def looks_like_back(hsvs):
    # Pokemon backs: deep blue border on all four sides
    return all(95 <= h[0] <= 130 and h[1] > 100 for h in hsvs)


def sleeve_check(P):
    """A sleeve/top-loader edge shows up as a straight line just outside the card (top/left have no scanner shadow)."""
    g = cv2.cvtColor(P["im"], cv2.COLOR_BGR2GRAY).astype(np.float32); h, w = g.shape
    x0, x1, y0, y1 = [int(v) for v in P["bbox"]]; ppm = ppm_of(P)
    a = int(0.5 * ppm); b = int(10 * ppm)
    xs = slice(int(x0 + (x1 - x0) * .2), int(x0 + (x1 - x0) * .8)); ys = slice(int(y0 + (y1 - y0) * .2), int(y0 + (y1 - y0) * .8))
    hits = []
    if y0 - a > 5:
        p = np.abs(np.diff(g[max(0, y0 - b):y0 - a, xs].mean(1)))
        if len(p) and p.max() > 6: hits.append("top")
    if x0 - a > 5:
        p = np.abs(np.diff(g[ys, max(0, x0 - b):x0 - a].mean(0)))
        if len(p) and p.max() > 6: hits.append("left")
    return hits


def glare_frac(P):
    x0, x1, y0, y1 = [int(v) for v in P["bbox"]]; L = P["L"][y0:y1, x0:x1]
    ch = np.hypot(L[..., 1] - 128, L[..., 2] - 128)
    return float(((L[..., 0] > 245) & (ch < 8)).mean())


def cent_cap(worst, back):
    for lim, g in (BACK_BANDS if back else FRONT_BANDS):
        if worst <= lim:
            return g, lim
    return (7 if back else 3), None


def sort_band(worst_int, back, check):
    if check:
        return "Check"
    if worst_int is None:
        return "Check"
    if back:
        return "Possible 10" if worst_int <= 75 else ("Possible 9" if worst_int <= 90 else "Skip")
    return "Possible 10" if worst_int <= 55 else ("Possible 9" if worst_int <= 60 else "Skip")


def grade_estimate(C, W, back):
    notes = []
    if C.get("worst") is None:
        return None, None, "no grade (centering not measured)"
    worst = C["worst"]
    cc, lim = cent_cap(worst, back)
    wear_vals = [v for v in (W.get("edge_min"), W.get("corner_min")) if v]
    wg = min(wear_vals) if wear_vals else 10
    big = [m for m in W["marks"] if m["area_mm2"] > 0.05]
    if big:
        wg = min(wg, 9 if max(m["area_mm2"] for m in big) < 0.15 else 8)
    if W.get("creases"):
        wg = min(wg, 7)   # a bend / crease usually caps a card around PSA 5-7
    likely = min(cc, wg)
    possible = likely
    if likely < 10:
        better = [l for l, g in (BACK_BANDS if back else FRONT_BANDS) if g == likely + 1]
        cent_up = cc > likely or (bool(better) and worst - better[0] <= 1.0)
        scores = [v for v in ([e.get("score") for e in W["edges"].values()] + [c.get("score") for c in W["corners"].values()]) if v is not None]
        wear_up = wg > likely or (sum(1 for v in scores if v <= likely) <= 1 and not big)
        if cent_up and wear_up and not W.get("creases"):
            possible = likely + 1
    txt = "likely %d" % likely + (", %d possible" % possible if possible > likely else "")
    return likely, possible, txt


EREADER_NOTE = ("e-Reader layout: left is compared with bottom (the two wide borders) and top with right (the two thin borders), "
               "each measured from the card edge to the coloured art/text panel (not the dash marks or dot code). "
               "This pairing is collector convention, not a published PSA rule; PSA is said to be lenient on e-Reader fronts.")


def strip_known(name):
    """'52-48TB 51-49SS (Scan 79).jpeg' / '54-46LB 50-50TR (Scan 18).jpeg' -> 'Scan 79.jpeg' so re-sorting never nests names."""
    m = re.match(r"^\d+-\d+(?:TB|LB) \d+-\d+(?:SS|TR) \((.*)\)(\.[A-Za-z0-9]+)$", name)
    return (m.group(1) + m.group(2)) if m else name


def analyze_file(path, outdir, log=print, layout="auto"):
    t0 = time.time()
    raw = imgio.imread(path)
    P = centering.prepare(raw)
    ppm = ppm_of(P)
    hsvs = border_hsv(P)
    is_back = looks_like_back(hsvs)
    flags = []
    if P["mode"] == "lab" or (np.median([h[1] for h in hsvs]) < 60 and not is_back):
        flags.append("pale/silver border")
    rotated180 = False
    if not is_back:
        ratio = text_orientation(P)
        if ratio < 0.7:
            for key in ("im", "L", "d"):
                P[key] = np.ascontiguousarray(P[key][::-1, ::-1])
            h, w = P["d"].shape
            x0, x1, y0, y1 = P["bbox"]
            P["bbox"] = (w - 1 - x1, w - 1 - x0, h - 1 - y1, h - 1 - y0)
            rotated180 = True
    C = centering.measure(P)
    # ---- card layout: standard or e-Reader (dual border). backs always use the normal rules ----
    layout = (layout or "auto").lower().replace("-", "")
    CE = None; er = False; er_why = ""
    if not is_back and layout in ("auto", "ereader"):
        CE = ereader.measure(P)
        if layout == "ereader":
            er, er_why = True, "set manually"
        else:
            er, er_why, CE = ereader.detect(P, CE)
            er_why = "auto-detected: " + er_why
    W = wear.analyze(P, C, is_back=is_back, marks_C=ereader.marks_C(P, C) if er else None)
    x0, x1, y0, y1 = P["bbox"]
    aspect = (y1 - y0) / max(1, (x1 - x0))
    if not 1.36 < aspect < 1.44:
        flags.append("card outline unusual (aspect %.2f)" % aspect)
    CC = CE if er else C   # centering result actually used
    missing = [s for s, v in CC["sides"].items() if v is None]
    if missing:
        flags.append("inner border not found on %s (full art?)" % ", ".join(missing))
    sl = sleeve_check(P)
    if sl:
        flags.append("sleeve edge seen (%s) - marks may be on the sleeve" % ", ".join(sl))
    gl = glare_frac(P)
    if gl > 0.01:
        flags.append("glare (%.1f%% blown-out)" % (gl * 100))
    fr = [v["frac"] for v in CC["sides"].values() if v]
    minfrac = min(fr) if fr else 0
    if er:
        prec = max(CE.get("lb_se", 9), CE.get("tr_se", 9)) if CE.get("LB") else 9
    else:
        prec = max(C.get("tb_se", 9), C.get("ss_se", 9)) if C.get("TB") else 9
    conf = int(round(100 * minfrac))
    if prec > 0.5: conf -= 15
    for f in flags:
        conf -= 25 if ("pale" in f or "not found" in f or "outline" in f) else (0 if "sleeve" in f else 10)
    conf = max(0, min(100, conf))
    if minfrac < 0.4:
        flags.append("border readings inconsistent (frame/sparkle pattern)")
    check = conf < 60 or any(("pale" in f or "not found" in f or "outline" in f or "glare" in f or "inconsistent" in f) for f in flags)
    if rotated180:
        flags.append("scan was upside down - auto-rotated 180°")
    for ev in W.get("creases", []):
        flags.append("possible bend/crease (%s%s) - check under a raking light" % (
            ev["where"] + (" border" if ev["where"] in ("top", "bottom", "left", "right") else ""), ""))
    dn = [ev for ev in W.get("damage", []) if "crease" not in ev["kind"]]
    for ev in sorted(dn, key=lambda e: -e.get("sev", 0))[:4]:
        flags.append("%s at %s" % (ev["kind"], ev["where"]))
    if er:
        flags.insert(0, "e-Reader layout (%s) - centering is L/B and T/R" % er_why)
    worst_int = None
    if er:
        if CE.get("LB"):
            a, b = map(int, CE["LB"].split("-")); c, d = map(int, CE["TR"].split("-"))
            worst_int = max(a, b, c, d)
        cent_txt = "%sLB %sTR" % (CE.get("LB"), CE.get("TR")) if CE.get("LB") else None
    else:
        if C.get("TB"):
            t, b = map(int, C["TB"].split("-")); l, r = map(int, C["SS"].split("-"))
            worst_int = max(t, b, l, r)
        cent_txt = "%sTB %sSS" % (C.get("TB"), C.get("SS")) if C.get("TB") else None
    band = sort_band(worst_int, is_back, check)
    likely, possible, gtxt = grade_estimate(CC, W, is_back)
    if not W["reliable"]:
        gtxt += " (wear check less reliable on pale border)"
    # ---------- outputs ----------
    os.makedirs(outdir, exist_ok=True)
    card, (ox, oy) = views.card_crop(P["im"], P["bbox"], ppm)
    files = {}
    for name, img in views.full_views(card).items():
        fn = name + ".jpg"; imgio.imwrite(os.path.join(outdir, fn), img, 88); files[name] = fn
    lines = W["lines"]
    imgio.imwrite(os.path.join(outdir, "07_corners.jpg"), views.corner_sheet(P["im"], lines, P["bbox"], ppm), 90); files["07_corners"] = "07_corners.jpg"
    for i, (s, st) in enumerate(views.edge_strips(P["im"], lines, P["bbox"], ppm).items()):
        fn = "08_edge_%d_%s.jpg" % (i + 1, s); imgio.imwrite(os.path.join(outdir, fn), st, 88); files["08_edge_" + s] = fn
    ov = ereader_overlay(P, CE, card, (ox, oy), conf, band, flags) if er else centering_overlay(P, C, card, (ox, oy), conf, band, flags)
    imgio.imwrite(os.path.join(outdir, "09_centering_overlay.jpg"), ov, 90)
    files["09_centering_overlay"] = "09_centering_overlay.jpg"
    imgio.imwrite(os.path.join(outdir, "10_wear_overlay.jpg"), wear_overlay(P, W, card, (ox, oy)), 90)
    files["10_wear_overlay"] = "10_wear_overlay.jpg"
    result = dict(
        file=os.path.abspath(path), name=os.path.basename(path), side="back" if is_back else "front",
        layout="e-Reader" if er else "standard", layout_reason=er_why if er else (er_why or ""), centering=cent_txt,
        TB=None if er else C.get("TB"), SS=None if er else C.get("SS"),
        tb_pct=None if er else C.get("tb_pct"), ss_pct=None if er else C.get("ss_pct"),
        LB=CE.get("LB") if er else None, TR=CE.get("TR") if er else None,
        lb_pct=CE.get("lb_pct") if er else None, tr_pct=CE.get("tr_pct") if er else None,
        ereader_detail=({s: ({k: round(v[k], 3) for k in ("px", "std", "support", "frac", "slope") if v.get(k) is not None}
                             | {"naive_first_pixel_std": round(v["naive_std"], 1) if v.get("naive_std") is not None else None} if v else None)
                         for s, v in CE["sides"].items()} if er else None),
        precision_pts=round(prec, 2) if cent_txt else None, worst=worst_int, confidence=conf,
        check=check, band=band, grade_likely=likely, grade_possible=possible, grade_text=gtxt, flags=flags,
        border_px={s: (round(v["px"], 2) if v else None) for s, v in CC["sides"].items()},
        border_mm={s: (round(v["px"] / ppm, 3) if v else None) for s, v in CC["sides"].items()},
        readings={s: (v["n"] if v else 0) for s, v in CC["sides"].items()},
        dpi=round(ppm * 25.4 * P["scale"]), angle_deg=round(P["angle"], 2), rotated180=rotated180,
        edges={s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "line"} for s, e in W["edges"].items()},
        corners={c: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k not in ("box", "x", "y")} for c, d in W["corners"].items()},
        edge_min=W.get("edge_min"), corner_min=W.get("corner_min"), surface_marks=len(W["marks"]),
        wear_spots=len(W["blobs"]) + len(W.get("damage", [])),
        damage=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()} for e in W.get("damage", [])], files=files, outdir=os.path.abspath(outdir), seconds=round(time.time() - t0, 1))
    with open(os.path.join(outdir, "result.json"), "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    from . import report
    report.card_report(result, W, outdir)
    return result


def _put(img, s, org, scale, color, th):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def centering_overlay(P, C, card, off, conf, band, flags):
    v = card.copy(); ox, oy = off
    th = max(2, int(v.shape[1] / 900))
    for s, rd in C["readings"].items():
        for p, e, inn in rd:
            if inn is None: continue
            h, w = P["d"].shape
            if s == "top": a = (p, e); b = (p, inn)
            elif s == "bottom": a = (p, h - 1 - e); b = (p, h - 1 - inn)
            elif s == "left": a = (e, p); b = (inn, p)
            else: a = (w - 1 - e, p); b = (w - 1 - inn, p)
            a = (int(a[0] - ox), int(a[1] - oy)); b = (int(b[0] - ox), int(b[1] - oy))
            cv2.line(v, a, b, (255, 0, 255), 1); cv2.circle(v, a, th + 1, (0, 0, 255), -1); cv2.circle(v, b, th + 1, (255, 0, 0), -1)
    h, w = P["d"].shape
    for s, r in C["sides"].items():
        if not r: continue
        e = r["outer"]; m = r["px"]
        if s == "top": cv2.line(v, (0, int(e - oy)), (v.shape[1], int(e - oy)), (0, 0, 255), th); cv2.line(v, (0, int(e + m - oy)), (v.shape[1], int(e + m - oy)), (255, 0, 0), th)
        if s == "bottom": cv2.line(v, (0, int(h - 1 - e - oy)), (v.shape[1], int(h - 1 - e - oy)), (0, 0, 255), th); cv2.line(v, (0, int(h - 1 - e - m - oy)), (v.shape[1], int(h - 1 - e - m - oy)), (255, 0, 0), th)
        if s == "left": cv2.line(v, (int(e - ox), 0), (int(e - ox), v.shape[0]), (0, 0, 255), th); cv2.line(v, (int(e + m - ox), 0), (int(e + m - ox), v.shape[0]), (255, 0, 0), th)
        if s == "right": cv2.line(v, (int(w - 1 - e - ox), 0), (int(w - 1 - e - ox), v.shape[0]), (0, 0, 255), th); cv2.line(v, (int(w - 1 - e - m - ox), 0), (int(w - 1 - e - m - ox), v.shape[0]), (255, 0, 0), th)
    v = views.fit(v, 2200)
    lines = [("Centering  %sTB  %sSS   %s   confidence %d" % (C.get("TB"), C.get("SS"), band, conf), (0, 0, 180)),
             ("red = card edge   blue = inner border   dots = individual readings", (70, 70, 70))]
    lines += [("! " + f, (0, 110, 230)) for f in flags[:4]]
    return header(v, lines)


def ereader_overlay(P, CE, card, off, conf, band, flags):
    """e-Reader: red = card edge, blue = panel edge (fitted line), dots = accepted readings; pairs L/B and T/R."""
    v = card.copy(); ox, oy = off
    h, w = P["d"].shape
    th = max(2, int(v.shape[1] / 900))
    cols = {"left": (0, 140, 255), "bottom": (0, 140, 255), "top": (200, 60, 0), "right": (200, 60, 0)}
    for s, r in CE["sides"].items():
        if not r: continue
        for p, e, inn in r["lines"][::2]:
            if s == "top": a, b = (p, e), (p, inn)
            elif s == "bottom": a, b = (p, h - 1 - e), (p, h - 1 - inn)
            elif s == "left": a, b = (e, p), (inn, p)
            else: a, b = (w - 1 - e, p), (w - 1 - inn, p)
            a = (int(a[0] - ox), int(a[1] - oy)); b = (int(b[0] - ox), int(b[1] - oy))
            cv2.line(v, a, b, (255, 0, 255), 1); cv2.circle(v, b, th + 1, (255, 0, 0), -1)
    H, Wd = v.shape[:2]
    for s, r in CE["sides"].items():
        if not r: continue
        e = r["outer"]; k1, k0 = r["coef"]
        if s in ("top", "bottom"):
            xs = np.array([0, Wd - 1], float) + ox
            ww = k1 * xs + k0
            if s == "top":
                oe = [(0, e - oy), (Wd, e - oy)]; ie = [(xs[i] - ox, e + ww[i] - oy) for i in (0, 1)]
            else:
                oe = [(0, h - 1 - e - oy), (Wd, h - 1 - e - oy)]; ie = [(xs[i] - ox, h - 1 - e - ww[i] - oy) for i in (0, 1)]
        else:
            ys = np.array([0, H - 1], float) + oy
            ww = k1 * ys + k0
            if s == "left":
                oe = [(e - ox, 0), (e - ox, H)]; ie = [(e + ww[i] - ox, ys[i] - oy) for i in (0, 1)]
            else:
                oe = [(w - 1 - e - ox, 0), (w - 1 - e - ox, H)]; ie = [(w - 1 - e - ww[i] - ox, ys[i] - oy) for i in (0, 1)]
        cv2.line(v, tuple(int(c) for c in oe[0]), tuple(int(c) for c in oe[1]), (0, 0, 255), th)
        cv2.line(v, tuple(int(c) for c in ie[0]), tuple(int(c) for c in ie[1]), cols[s], th + 1)
    v = views.fit(v, 2200)
    lines = [("e-Reader centering  L/B %s   T/R %s   %s   confidence %d" % (CE.get("LB"), CE.get("TR"), band, conf), (0, 0, 180)),
             ("red = card edge   orange = left/bottom panel edge   blue = top/right panel edge   dots = readings", (70, 70, 70)),
             ("Pairs per collector convention (PSA said to be lenient on e-Reader fronts)", (70, 70, 70))]
    lines += [("! " + f, (0, 110, 230)) for f in flags[:4] if not f.startswith("e-Reader layout")]
    return header(v, lines)


def wear_overlay(P, W, card, off):
    v = card.copy(); ox, oy = off; ppm = W["ppm"]
    th = max(2, int(v.shape[1] / 700))
    for b in W["blobs"]:
        r = int(max(1.0 * ppm, math.sqrt(b["area_mm2"]) * ppm * 2.5))
        cv2.circle(v, (int(b["x"] - ox), int(b["y"] - oy)), r, (0, 0, 255), th)
    for m in W["marks"]:
        r = int(max(1.0 * ppm, m["size_mm"] * ppm * 1.5))
        cv2.circle(v, (int(m["x"] - ox), int(m["y"] - oy)), r, (0, 165, 255), th)
    for ev in W.get("damage", []):
        c = (int(ev["x"] - ox), int(ev["y"] - oy))
        col = (255, 0, 200) if "crease" in ev["kind"] else (200, 0, 255)
        cv2.circle(v, c, int(2.2 * ppm), col, th + 1)
        k = ev["kind"]
        lab = "crease?" if "crease" in k else ("dent/bend" if "dent" in k else ("shape" if "shape" in k else ("notch" if "notch" in k else "nick")))
        fs = max(0.8, v.shape[1] / 1500.0)
        (tw, tht), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        r_ = int(2.2 * ppm)
        tx = c[0] + r_ + 6 if c[0] < v.shape[1] / 2 else c[0] - r_ - 6 - tw
        ty = c[1] - r_ - 6 if c[1] > v.shape[0] / 2 else c[1] + r_ + tht + 6
        _put(v, lab, (int(np.clip(tx, 4, v.shape[1] - tw - 4)), int(np.clip(ty, tht + 4, v.shape[0] - 4))), fs, col, th)
    v = views.fit(v, 2200)
    es = W["edges"]; cs = W["corners"]
    lines = ["Edges  T %s  B %s  L %s  R %s" % tuple(es[s].get("score", "-") for s in ("top", "bottom", "left", "right")),
             "Corners  TL %s  TR %s  BL %s  BR %s" % tuple(cs[c].get("score", "-") for c in ("TL", "TR", "BL", "BR")),
             "red = whitening   purple = dent/shape/notch   magenta = bend/crease   orange = surface mark"]
    cr = W.get("creases") or []
    if cr:
        lines.insert(2, "Possible bend/crease: " + ", ".join(sorted({e["where"] for e in cr})))
    return header(v, [(s, (0, 0, 180) if i < (3 if cr else 2) else (70, 70, 70)) for i, s in enumerate(lines)])


def header(v, lines):
    w = v.shape[1]
    sc = w / 1100.0
    lh = int(44 * sc)
    bar = np.full((lh * len(lines) + int(16 * sc), w, 3), 255, np.uint8)
    for i, (s, col) in enumerate(lines):
        cv2.putText(bar, s, (int(14 * sc), int((i + 1) * lh - 8 * sc)), cv2.FONT_HERSHEY_SIMPLEX, (0.95 if i == 0 else 0.75) * sc, col,
                    max(2, int((2.4 if i == 0 else 1.8) * sc)), cv2.LINE_AA)
    return np.vstack([bar, v])

"""Shape / shading / colour-continuity damage checks on an "unrolled" border.

The card's ideal outline (4 fitted edge lines + rounded corners of the card's own radius)
is walked clockwise; at every outline point the image is sampled along the inward normal,
giving a strip  U[depth, perimeter]  where depth 0 = ideal outer edge.  On that strip:
  * outline     - where the card material actually starts vs. the ideal rounded corner
                  (missing / squared-off / kinked corners, edge nicks)
  * colour      - halftone-averaged cells compared with the same depth on the card's own
                  straight edges (whitening, chips, colour breaks - not just "white" pixels)
  * shading     - lightness changes inside the border at corners (dents / bent tips)
  * creases     - faint lines that cross the border (bends), print/text masked out
plus a face check for long faint bend lines (low-texture areas only).
"""
import math
import cv2
import numpy as np

SEGS = ("top", "TR", "right", "BR", "bottom", "BL", "left", "TL")
SIDE_OF = {"TR": ("top", "right"), "BR": ("right", "bottom"), "BL": ("bottom", "left"), "TL": ("left", "top")}


def _corner_pt(fl, cn):
    """intersection of the two fitted edge lines (top/bottom: y=f(x), left/right: x=f(y))."""
    sx = "left" if "L" in cn else "right"; sy = "top" if "T" in cn else "bottom"
    x = np.polyval(fl[sx], 0.0); y = 0.0
    for _ in range(4):
        y = np.polyval(fl[sy], x); x = np.polyval(fl[sx], y)
    return float(x), float(y)


def geometry(fl, r):
    """outline points + inward normals at 1 px spacing, clockwise from the top-left arc end."""
    pts = {cn: _corner_pt(fl, cn) for cn in ("TL", "TR", "BR", "BL")}
    cen = {}
    for cn, (x, y) in pts.items():
        dx = 1 if "L" in cn else -1; dy = 1 if "T" in cn else -1
        cen[cn] = (x + dx * r, y + dy * r)
    X, Y, NX, NY, SEG = [], [], [], [], []

    def add(xs, ys, nx, ny, name):
        X.append(xs); Y.append(ys); NX.append(nx); NY.append(ny); SEG.append(np.full(len(xs), SEGS.index(name)))

    # straight parts
    xs = np.arange(cen["TL"][0], cen["TR"][0]); add(xs, np.polyval(fl["top"], xs), np.zeros_like(xs), np.ones_like(xs), "top")
    arc = lambda cn, a0, a1: _arc(cen[cn], r, a0, a1)
    for cn, a0, a1, side, rng in (("TR", -90, 0, "right", (cen["TR"][1], cen["BR"][1])),
                                  ("BR", 0, 90, "bottom", (cen["BR"][0], cen["BL"][0])),
                                  ("BL", 90, 180, "left", (cen["BL"][1], cen["TL"][1])),
                                  ("TL", 180, 270, None, None)):
        ax, ay, anx, any_ = arc(cn, a0, a1); add(ax, ay, anx, any_, cn)
        if side == "right":
            ys = np.arange(rng[0], rng[1]); add(np.polyval(fl["right"], ys), ys, -np.ones_like(ys), np.zeros_like(ys), "right")
        elif side == "bottom":
            xs = np.arange(rng[0], rng[1], -1.0); add(xs, np.polyval(fl["bottom"], xs), np.zeros_like(xs), -np.ones_like(xs), "bottom")
        elif side == "left":
            ys = np.arange(rng[0], rng[1], -1.0); add(np.polyval(fl["left"], ys), ys, np.ones_like(ys), np.zeros_like(ys), "left")
    return dict(x=np.concatenate(X), y=np.concatenate(Y), nx=np.concatenate(NX), ny=np.concatenate(NY),
                seg=np.concatenate(SEG), cen=cen, r=r)


def _arc(c, r, a0, a1):
    n = max(8, int(round(r * math.radians(a1 - a0))))
    a = np.radians(np.linspace(a0, a1, n, endpoint=False))
    ux, uy = np.cos(a), np.sin(a)
    return c[0] + r * ux, c[1] + r * uy, -ux, -uy


def unroll(arr, G, t0, t1):
    """sample arr along inward normals; rows = depth t0..t1 (px, negative = outside)."""
    t = np.arange(t0, t1, dtype=np.float32)[:, None]
    mx = (G["x"][None, :] + t * G["nx"][None, :]).astype(np.float32)
    my = (G["y"][None, :] + t * G["ny"][None, :]).astype(np.float32)
    return cv2.remap(arr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _rolling_median(a, size):
    h = max(1, size // 2)
    p = np.concatenate([a[-h:], a, a[:h]])
    return np.median(np.lib.stride_tricks.sliding_window_view(p, 2 * h + 1), 1)


def _runs(b):
    """(start, stop) of True runs in a 1-D bool array."""
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _seg_name(G, i):
    return SEGS[int(G["seg"][min(len(G["seg"]) - 1, max(0, int(i)))])]


def _pt(G, i, depth):
    i = int(np.clip(i, 0, len(G["x"]) - 1))
    return float(G["x"][i] + depth * G["nx"][i]), float(G["y"][i] + depth * G["ny"][i])


# ---- tuning (mm / z-scores); set on Ryan's labelled scans, see dev/ev.py ----
NOTCH_MIN_MM = 0.06          # local inward dip of the outline
NOTCH_AREA_EDGE = 0.025      # mm2 of missing/whitened material along a straight edge
NOTCH_AREA_CORNER = 0.033    # mm2 on a corner arc
SHAPE_DEV_MM = 0.30          # corner outline vs ideal rounded corner (blunted / squared)
SHADE_Z = 4.0                # corner shading anomaly (robust z vs the card's own straight border)
CREASE_Z = 10.0              # faint line crossing a border
FACE_Z = 9.0


def analyze(P, C, fl, r_mm, ppm, is_back=False, pale=False):
    out = dict(events=[], corners={}, sides={}, debug={})
    if any(fl.get(s) is None for s in ("top", "bottom", "left", "right")):
        return out
    r = r_mm * ppm
    G = geometry(fl, r)
    N = len(G["seg"])
    seg = G["seg"]
    t0 = -int(round(0.6 * ppm)); t1 = int(round(4.5 * ppm))
    Lab = P["L"]
    Lb = cv2.GaussianBlur(Lab, (0, 0), 0.06 * ppm)
    U = unroll(Lb, G, t0, t1)                                  # [depth, s, 3]
    D = unroll(P["d"].astype(np.float32), G, t0, int(1.2 * ppm))
    z0 = -t0                                                   # row of depth 0

    # ---------- 1. outline: where the card really starts ----------
    m = D > 25
    r3 = m[:-2] & m[1:-1] & m[2:]
    te = (np.argmax(r3, 0) + t0).astype(float)
    te[~r3.any(0)] = np.nan
    te_f = np.where(np.isnan(te), np.nanmedian(te), te)
    base = _rolling_median(te_f, int(2 * ppm) | 1)
    dip = (te_f - base) / ppm                                   # mm, + = notch / missing / whitened
    for a, b in _runs(dip > 0.035):
        area = float(dip[a:b].sum() / ppm)
        depth = float(dip[a:b].max())
        nm = _seg_name(G, (a + b) // 2)
        lim = NOTCH_AREA_CORNER if len(nm) == 2 else NOTCH_AREA_EDGE
        if depth >= NOTCH_MIN_MM and area >= lim and not pale:
            x, y = _pt(G, (a + b) // 2, base[(a + b) // 2] + 2)
            out["events"].append(dict(kind="corner notch/whitening" if len(nm) == 2 else "edge nick", where=nm, x=x, y=y,
                                      area_mm2=area, depth_mm=depth, length_mm=(b - a) / ppm, sev=area / lim))
    # corner outline vs ideal rounded corner of the card's own radius
    for cn in ("TL", "TR", "BR", "BL"):
        i = np.flatnonzero(seg == SEGS.index(cn))
        e = te_f[i] / ppm
        mid = e[len(e) // 4: 3 * len(e) // 4]
        dev_in = float(np.max(mid)); dev_out = float(np.min(mid))
        # kink: second difference of the outline (a bent tip breaks the smooth arc)
        k = max(3, int(0.25 * ppm))
        es = np.convolve(e, np.ones(k) / k, "same")[k:-k]
        kink = float(np.max(np.abs(es[2 * k:] - 2 * es[k:-k] + es[:-2 * k]))) if len(es) > 4 * k else 0.0
        out["corners"][cn] = dict(dev_in_mm=dev_in, dev_out_mm=dev_out, kink_mm=kink)
        if not pale and (dev_in > SHAPE_DEV_MM or dev_out < -SHAPE_DEV_MM):
            x, y = _pt(G, i[len(i) // 2], 0)
            out["events"].append(dict(kind="corner shape (blunted)" if dev_in > SHAPE_DEV_MM else "corner shape (squared/bent out)",
                                      where=cn, x=x, y=y, dev_mm=max(dev_in, -dev_out), sev=max(dev_in, -dev_out) / SHAPE_DEV_MM))

    # ---------- 2. border colour reference + inner limit (where the border colour ends) ----------
    bw = {s: (C["sides"][s]["px"] if C["sides"].get(s) else 2.0 * ppm) for s in ("top", "bottom", "left", "right")}
    a1, b1 = z0 + int(0.35 * ppm), z0 + int(0.65 * ppm)
    refc = {}
    for nm in ("top", "right", "bottom", "left"):
        i = np.flatnonzero(seg == SEGS.index(nm))
        refc[nm] = np.median(U[a1:b1, i].reshape(-1, 3), 0)
    lim = np.zeros(N)
    Uc = cv2.GaussianBlur(U, (0, 0), 0.1 * ppm)
    for k_, nm in enumerate(SEGS):
        i = np.flatnonzero(seg == k_)
        if len(nm) == 2:
            rc = np.mean([refc[s] for s in SIDE_OF[nm]], 0); bwx = min(bw[s] for s in SIDE_OF[nm])
        else:
            rc = refc[nm]; bwx = bw[nm]
        de = np.linalg.norm(Uc[:, i] - rc, axis=2)                 # [depth, n]
        far = de > 28
        far[:z0 + int(0.3 * ppm)] = False
        hit = far.any(0)
        first = np.where(hit, np.argmax(far, 0), Uc.shape[0]) - z0
        lim[i] = np.minimum(first, bwx) - 0.3 * ppm
    lim = _rolling_median(lim, int(1.0 * ppm) | 1)
    lim = np.clip(lim, 0.45 * ppm, None)
    out["debug"]["lim_mm"] = float(np.median(lim) / ppm)
    depth = np.arange(t0, t1)[:, None]
    inb = (depth >= 0.12 * ppm) & (depth <= lim[None, :])       # border pixels in the strip

    # ---------- 3. shading / colour continuity cells ----------
    cw = max(4, int(round(0.35 * ppm)))
    nc = N // cw
    LAY = [(0.12, 0.35), (0.35, 0.65), (0.65, 1.0), (1.0, 9.0)]
    cell = np.full((len(LAY), nc, 3), np.nan, np.float32)
    cs = seg[: nc * cw].reshape(nc, cw)
    cseg = np.array([np.bincount(c).argmax() for c in cs])
    for li, (a, b) in enumerate(LAY):
        ra, rb = z0 + int(a * ppm), z0 + int(b * ppm)
        sub = U[ra:rb, : nc * cw]
        msk = inb[ra:rb, : nc * cw]
        if sub.shape[0] == 0:
            continue
        sm = (sub * msk[..., None]).reshape(sub.shape[0], nc, cw, 3).sum((0, 2))
        cnt = msk.reshape(sub.shape[0], nc, cw).sum((0, 2))
        ok = cnt >= max(6, 0.5 * cw * min(sub.shape[0], 3))
        cell[li, ok] = sm[ok] / cnt[ok, None]
    ref = {}
    for nm in ("top", "right", "bottom", "left"):
        idx = np.flatnonzero(cseg == SEGS.index(nm))
        for li in range(len(LAY)):
            v = cell[li, idx]; v = v[~np.isnan(v[:, 0])]
            if len(v) < 15:
                continue
            md = np.median(v, 0); de = np.linalg.norm(v - md, axis=1)
            ref[nm, li] = (md, 1.4826 * np.median(de) + 0.8, np.percentile(de, 99))
    zmap = np.zeros((len(LAY), nc)); dlmap = np.zeros((len(LAY), nc))
    for c in range(nc):
        nm = SEGS[cseg[c]]
        sides = SIDE_OF[nm] if len(nm) == 2 else (nm,)
        for li in range(len(LAY)):
            rs = [ref[s, li] for s in sides if (s, li) in ref]
            if not rs or np.isnan(cell[li, c, 0]):
                continue
            md = np.mean([q[0] for q in rs], 0); sp = max(q[1] for q in rs)
            de = float(np.linalg.norm(cell[li, c] - md))
            zmap[li, c] = de / sp; dlmap[li, c] = cell[li, c, 0] - md[0]
    out["debug"]["zmap_max"] = {SEGS[k_]: [round(float(zmap[li, cseg == k_].max()), 1) if (cseg == k_).any() else 0 for li in range(len(LAY))] for k_ in range(8)}
    # corner shading: a dent / bent tip changes lightness inside the border (layers 2-3); layer 1 is the
    # edge zone (die-cut variation) so it only counts together with a deeper hit
    for cn in ("TL", "TR", "BR", "BL"):
        cidx = np.flatnonzero(cseg == SEGS.index(cn))
        if not len(cidx):
            continue
        zc = zmap[:, cidx]
        deep = zc[1:3].max(0)
        j = int(np.argmax(deep)); zz = float(deep[j])
        out["corners"][cn].update(shade_z=zz, edge_z=float(zc[0].max()))
        if zz >= SHADE_Z and not pale:
            ci = cidx[j] * cw + cw // 2
            x, y = _pt(G, ci, 0.5 * ppm)
            out["events"].append(dict(kind="corner dent/bend (shading)", where=cn, x=x, y=y, z=zz, sev=zz / SHADE_Z))

    # ---------- 4. creases / bends crossing the border ----------
    L = U[..., 0]
    for nm in ("top", "right", "bottom", "left"):
        i = np.flatnonzero(seg == SEGS.index(nm))
        if len(i) < 200:
            continue
        ra = z0 + int(0.45 * ppm)
        rb = z0 + int(np.percentile(lim[i], 20))
        if rb - ra < 4:
            continue
        band = cv2.GaussianBlur(np.ascontiguousarray(L[ra:rb, i]), (0, 0), 0.12 * ppm)
        refL = np.median(band)
        prt = np.abs(band - refL) > 14                          # printed text / symbols in the border
        prt = cv2.dilate(prt.astype(np.uint8), np.ones((3, 2 * int(0.6 * ppm) + 1), np.uint8)) > 0
        g = np.diff(band, axis=1)
        gv = ~(prt[:, 1:] | prt[:, :-1])
        k = max(3, int(0.25 * ppm))
        g = cv2.blur(g, (k, 1))
        gm = np.where(gv, g, np.nan)
        okc = gv.mean(0) >= 0.6
        prof = np.zeros(g.shape[1])
        with np.errstate(all="ignore"):
            prof[okc] = np.nanmedian(gm[:, okc], 0)
            agree = np.nanmean(np.sign(gm) == np.sign(prof)[None, :], 0)
        agree = np.nan_to_num(agree)
        mad = 1.4826 * np.median(np.abs(prof[okc] - np.median(prof[okc]))) + 1e-6 if okc.any() else 1.0
        zz = np.abs(prof) / mad
        zz[(~okc) | (agree < 0.7)] = 0
        cut = int(1.0 * ppm)                                    # ignore the ends next to the corners
        zz[:cut] = 0; zz[-cut:] = 0
        out["sides"][nm] = dict(crease_z=float(zz.max()))
        for a, b in _runs(zz >= CREASE_Z):
            j = a + int(np.argmax(zz[a:b]))
            x, y = _pt(G, i[j], (ra + rb) / 2 - z0)
            out["events"].append(dict(kind="possible bend/crease", where=nm, x=x, y=y, z=float(zz[j]), sev=float(zz[j]) / CREASE_Z))
    return out


def face_creases(P, C, ppm):
    """Long, faint, thin ridges (light-reflection lines) on the card face, away from the borders.
    Print lines are excluded by contrast (<10 L) and busy art / holo by a local-texture limit."""
    x0, x1, y0, y1 = [int(v) for v in P["bbox"]]
    sc = 12.0 / ppm                                   # work at ~12 px/mm
    L = cv2.resize(np.ascontiguousarray(P["L"][y0:y1, x0:x1, 0]), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    q = ppm * sc
    s = 0.25 * q
    Lg = cv2.GaussianBlur(L, (0, 0), s)
    xx = cv2.Sobel(Lg, cv2.CV_32F, 2, 0, ksize=3); yy = cv2.Sobel(Lg, cv2.CV_32F, 0, 2, ksize=3); xy = cv2.Sobel(Lg, cv2.CV_32F, 1, 1, ksize=3)
    tmp = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    l1 = (xx + yy + tmp) / 2; l2 = (xx + yy - tmp) / 2
    R = np.where(np.abs(l1) > np.abs(l2), l1, l2) * s * s
    hp = L - cv2.GaussianBlur(L, (0, 0), 0.6 * q)
    tex = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 1.5 * q))
    amp = np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0 * q))
    cand = (np.abs(R) / (tex + 1.0) > 1.2) & (amp < 10) & (tex < 4)
    bw = {k: (v["px"] if v else 2 * ppm) for k, v in C["sides"].items()}
    mt, mb, ml, mr = [int((bw[k] + 1.5 * ppm) * sc) for k in ("top", "bottom", "left", "right")]
    cand[:mt] = 0; cand[cand.shape[0] - mb:] = 0; cand[:, :ml] = 0; cand[:, cand.shape[1] - mr:] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        w, h, a = st[i, 2], st[i, 3], st[i, 4]
        ln = max(w, h) / q
        thin = a / (max(w, h) * q * 0.5 + 1)
        if ln >= 10 and thin < 1.5:
            out.append(dict(kind="possible bend/crease", where="face", x=float(cen[i][0] / sc + x0), y=float(cen[i][1] / sc + y0),
                            length_mm=float(ln), sev=ln / 10.0))
    return out

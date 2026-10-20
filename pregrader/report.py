"""Per-card report.html and per-run CSV / index."""
import csv
import html
import os

CSV_COLS = ["name", "side", "layout", "centering", "TB", "SS", "LB", "TR", "worst", "precision_pts", "confidence", "band", "grade_text", "edge_min",
            "corner_min", "wear_spots", "surface_marks", "flags", "dpi", "moved_to", "report", "file"]


def _img(fn, cap):
    return '<figure><a href="%s"><img src="%s" loading="lazy"></a><figcaption>%s</figcaption></figure>' % (html.escape(fn), html.escape(fn), html.escape(cap))


def card_report(r, W, outdir):
    from .analyze import EREADER_NOTE
    e = r["edges"]; c = r["corners"]
    rows = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        s, e[s].get("score", "-"), round(e[s].get("white_mm2", 0), 3) if "white_mm2" in e[s] else "-", e[s].get("nicks", "-")) for s in e)
    crow = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        k, c[k].get("score", "-"), round(c[k].get("white_mm2", 0), 3) if "white_mm2" in c[k] else "-",
        ("%.2f" % c[k]["radius_mm"]) if c[k].get("radius_mm") else "-") for k in c)
    fl = "".join("<li>%s</li>" % html.escape(f) for f in r["flags"]) or "<li>none</li>"
    f = r["files"]
    imgs = [("09_centering_overlay", "Centering lines (red = card edge, blue = inner border)"),
            ("10_wear_overlay", "Possible wear (red) and surface marks (orange)"),
            ("01_original", "Original"), ("02_high_contrast", "High contrast"), ("03_equalized", "Equalized"),
            ("04_inverted", "Inverted"), ("05_emboss", "Emboss"), ("06_highpass", "High-pass detail"),
            ("07_corners", "Corners: as scanned / boosted / high-pass")]
    gallery = "".join(_img(f[k], cap) for k, cap in imgs if k in f)
    strips = "".join(_img(f[k], k.replace("08_edge_", "Edge: ")) for k in sorted(f) if k.startswith("08_edge_"))
    bm = r["border_mm"]
    doc = """<!doctype html><html><head><meta charset="utf-8"><title>%(title)s</title>
<style>body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222}h1{margin:0 0 4px}
.big{font-size:22px;margin:8px 0}.band{display:inline-block;padding:3px 10px;border-radius:6px;background:#eee;font-weight:600}
.Possible10{background:#c8f0c8}.Possible9{background:#fff1b8}.Skip{background:#f6c6c6}.Check{background:#ffd8a8}
table{border-collapse:collapse;margin:8px 16px 8px 0;display:inline-table;vertical-align:top}td,th{border:1px solid #ccc;padding:3px 8px;text-align:center}
figure{display:inline-block;margin:6px;vertical-align:top}figure img{max-width:420px;max-height:560px;border:1px solid #ccc}
.strips figure img{max-width:900px;max-height:none}figcaption{font-size:12px;color:#555}</style></head><body>
<h1>%(title)s</h1><div>%(side)s scan &middot; %(dpi)s dpi &middot; deskew %(ang)s&deg;</div>
<div class="big">Centering <b>%(cent)s</b> &nbsp; <span class="band %(bandc)s">%(band)s</span> &nbsp; Estimate: <b>%(grade)s</b></div>
<div>Confidence %(conf)s/100 &middot; precision about &plusmn;%(prec)s pt &middot; borders (mm) T %(bt)s B %(bb)s L %(bl)s R %(br)s &middot; readings %(nread)s</div>
%(ernote)s<h3>Flags</h3><ul>%(flags)s</ul>
<table><tr><th>Edge</th><th>Score</th><th>White mm&sup2;</th><th>Nicks</th></tr>%(rows)s</table>
<table><tr><th>Corner</th><th>Score</th><th>White mm&sup2;</th><th>Radius mm</th></tr>%(crow)s</table>
<p style="font-size:13px;color:#666">Scores are rough (10 = nothing found). Light scratches that only show under a raking light will not appear on a flatbed scan &mdash; check by hand before submitting.</p>
<div>%(gallery)s</div><h3>Edge strips</h3><div class="strips">%(strips)s</div>
<p style="font-size:12px;color:#888">Source: %(file)s</p></body></html>""" % dict(
        cent=html.escape(r.get("centering") or "?"),
        ernote=(('<p style="background:#eef4ff;padding:8px 10px;border-radius:6px;max-width:900px">%s<br>Left/bottom = %s, top/right = %s. '
                 'Each pair is judged on the normal front limits (55/45 for a 10, 60/40 for a 9). The back still uses the normal back rules.</p>')
                % (html.escape(EREADER_NOTE), r.get("LB"), r.get("TR"))) if r.get("layout") == "e-Reader" else "",
        title=html.escape(r["name"]), side=r["side"].title(), dpi=r["dpi"], ang=r["angle_deg"], TB=r["TB"] or "?", SS=r["SS"] or "?",
        band=r["band"], bandc=r["band"].replace(" ", ""), grade=html.escape(r["grade_text"] or "-"), conf=r["confidence"],
        prec=r["precision_pts"], bt=bm["top"], bb=bm["bottom"], bl=bm["left"], br=bm["right"],
        nread="/".join(str(r["readings"][s]) for s in ("top", "bottom", "left", "right")), flags=fl, rows=rows, crow=crow,
        gallery=gallery, strips=strips, file=html.escape(r["file"]))
    with open(os.path.join(outdir, "report.html"), "w", encoding="utf-8") as fh:
        fh.write(doc)
    return os.path.join(outdir, "report.html")


def run_outputs(results, run_dir_root, stamp):
    os.makedirs(run_dir_root, exist_ok=True)
    csv_path = os.path.join(run_dir_root, "Pregrade run %s.csv" % stamp)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            row = dict(r); row["flags"] = "; ".join(r.get("flags", [])); row["report"] = os.path.join(r.get("outdir", ""), "report.html")
            w.writerow(row)
    idx = os.path.join(run_dir_root, "Pregrade run %s.html" % stamp)
    trs = []
    for r in results:
        if r.get("error"):
            trs.append("<tr><td>%s</td><td colspan=6>ERROR: %s</td></tr>" % (html.escape(r["name"]), html.escape(r["error"]))); continue
        rel = os.path.relpath(os.path.join(r["outdir"], "report.html"), run_dir_root)
        th = os.path.relpath(os.path.join(r["outdir"], "09_centering_overlay.jpg"), run_dir_root)
        trs.append('<tr><td><a href="%s"><img src="%s" height=150></a></td><td><a href="%s">%s</a></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
            html.escape(rel), html.escape(th), html.escape(rel), html.escape(r["name"]), r["side"], html.escape(r.get("centering") or "?"), r["band"],
            html.escape(r["grade_text"] or ""), html.escape("; ".join(r["flags"]))))
    with open(idx, "w", encoding="utf-8") as fh:
        fh.write('<!doctype html><meta charset="utf-8"><title>Pregrade run %s</title><style>body{font-family:-apple-system,Helvetica,sans-serif}td,th{border-bottom:1px solid #ddd;padding:4px 8px}</style>'
                 '<h2>Pregrade run %s</h2><table><tr><th></th><th>Card</th><th>Side</th><th>Centering</th><th>Band</th><th>Estimate</th><th>Flags</th></tr>%s</table>' % (stamp, stamp, "".join(trs)))
    return csv_path, idx

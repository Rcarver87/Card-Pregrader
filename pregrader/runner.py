"""Batch runner: expands folders, makes per-card subfolders, optional sort/rename, run CSV."""
import os
import shutil
import time
import traceback
from . import imgio, analyze, report

BAND_DIRS = ("Possible 10", "Possible 9", "Skip", "Check")


def expand(paths):
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            # only the scans directly inside the dropped folder (not sub-folders like Possible 10 / results)
            for f in sorted(os.listdir(p)):
                fp = os.path.join(p, f)
                if os.path.isfile(fp) and imgio.is_image(f):
                    out.append(fp)
        elif imgio.is_image(p):
            out.append(p)
    seen = set(); res = []
    for p in out:
        if p not in seen:
            seen.add(p); res.append(p)
    return res


def unique(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 2
    while os.path.exists("%s (%d)%s" % (base, i, ext)):
        i += 1
    return "%s (%d)%s" % (base, i, ext)


def unique_dir(path):
    if not os.path.exists(path):
        return path
    i = 2
    while os.path.exists("%s (%d)" % (path, i)):
        i += 1
    return "%s (%d)" % (path, i)


def out_root_for(scan, settings):
    if settings.get("next_to_scan") or not settings.get("output_dir"):
        return os.path.join(os.path.dirname(scan), "Pregrade")
    return settings["output_dir"]


def sort_scan(r, root):
    """move + rename the original scan. never overwrites."""
    src = r["file"]
    base = analyze.strip_known(os.path.basename(src))
    stem, ext = os.path.splitext(base)
    if r.get("layout") == "e-Reader" and r.get("LB") and r.get("TR"):
        new = "%sLB %sTR (%s)%s" % (r["LB"], r["TR"], stem, ext)
    elif r.get("TB") and r.get("SS"):
        new = "%sTB %sSS (%s)%s" % (r["TB"], r["SS"], stem, ext)
    else:
        new = base
    new = new.replace("/", "-")
    dest_dir = os.path.join(root, r["band"])
    os.makedirs(dest_dir, exist_ok=True)
    dest = unique(os.path.join(dest_dir, new))
    shutil.move(src, dest)
    return dest


def run(paths, settings, sort=False, progress=None, log=print, stop=lambda: False):
    files = expand(paths)
    stamp = time.strftime("%Y-%m-%d %H%M%S")
    results = []
    roots = {}
    for i, f in enumerate(files):
        if stop():
            break
        if progress:
            progress(i, len(files), os.path.basename(f))
        root = out_root_for(f, settings)
        stem = os.path.splitext(analyze.strip_known(os.path.basename(f)))[0]
        cdir = unique_dir(os.path.join(root, stem))
        try:
            r = analyze.analyze_file(f, cdir, log=log, layout=settings.get("layout", "auto"))
            if sort:
                try:
                    r["moved_to"] = sort_scan(r, root)
                except Exception as e:  # keep going
                    r["flags"].append("could not move original: %s" % e)
            results.append(r)
            log("%s: %s  %s  %s" % (os.path.basename(f), r.get("centering"), r["band"], r["grade_text"]))
        except Exception as e:
            traceback.print_exc()
            if os.path.isdir(cdir) and not os.listdir(cdir):
                os.rmdir(cdir)
            results.append(dict(name=os.path.basename(f), file=f, error=str(e), flags=[], band="Check", TB=None, SS=None, centering=None, layout="",
                                side="", grade_text="", outdir=cdir))
            log("%s: ERROR %s" % (os.path.basename(f), e))
        roots.setdefault(root, []).append(results[-1])
    outs = []
    for root, rs in roots.items():
        outs.append(report.run_outputs(rs, root, stamp))
    if progress:
        progress(len(files), len(files), "done")
    return results, outs

import argparse, json
from . import runner


def main():
    ap = argparse.ArgumentParser(description="Card pregrader (batch)")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", help="output folder (default: next to each scan)")
    ap.add_argument("--layout", choices=["auto", "standard", "ereader"], default="auto", help="card layout (default auto-detect)")
    ap.add_argument("--sort", action="store_true", help="rename + move originals into band folders")
    a = ap.parse_args()
    s = {"output_dir": a.out, "next_to_scan": not a.out, "layout": a.layout}
    res, outs = runner.run(a.paths, s, sort=a.sort)
    for o in outs:
        print("CSV:", o[0]); print("Index:", o[1])


if __name__ == "__main__":
    main()

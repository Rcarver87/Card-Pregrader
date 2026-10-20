# Card Pregrader

A Mac app that checks trading card scans before you send them in for grading.
Drag card scans (or a folder of scans) onto the window and it makes a report for each card.

## What it does
- **Contrast views:** several high-contrast and edge views to make scratches, dents and print lines easier to see.
- **Centering:** finds the card edges on its own and measures left/right and top/bottom borders, with an overlay picture.
  - **e-Reader cards** (Skyridge, Aquapolis, Expedition) have two borders. It measures from the card edge to the purple panel and compares **left vs bottom** and **top vs right**. Layout can be set to Auto, Standard or e-Reader.
- **Wear checks:** edge whitening, corner shape and shading, and bend/crease detection.
- **Grade estimate:** a rough guess based on centering and wear.
- **Optional sort:** renames the scans with their centering and moves them into folders by grade band.
- **PriceCharting lookup:** shows Grade 9 and PSA 10 prices. This is the only part that uses the internet; everything else works offline.

Works best with flat, high-resolution scans.

## Run from source
Needs Python 3.12.
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```
Command-line batch mode (no window):
```
.venv/bin/python -m pregrader.cli "path/to/scans" --out "path/to/results" [--layout auto|standard|ereader] [--sort]
```

## Build the Mac app
On a Mac (Apple Silicon):
```
./build.sh
```
The app is made at `dist/Card Pregrader.app`. It is signed ad-hoc, so the first time you open it, right-click it and choose **Open**.

Settings are saved in `~/Library/Application Support/Card Pregrader/settings.json`.

## Note
This is a helper for pregrading. It does not replace PSA, BGS, CGC or TAG grading.

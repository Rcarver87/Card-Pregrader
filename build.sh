#!/bin/bash
# Builds "Card Pregrader.app" from this folder (macOS, Apple Silicon).
# Usage:  ./build.sh        (creates .venv here on first run)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements-build.txt
fi
# icon (.icns made from icon_1024.png)
if [ ! -f icon.icns ]; then
  rm -rf icon.iconset && mkdir icon.iconset
  for s in 16 32 64 128 256 512; do
    sips -z $s $s icon_1024.png --out icon.iconset/icon_${s}x${s}.png >/dev/null
    d=$((s*2)); sips -z $d $d icon_1024.png --out icon.iconset/icon_${s}x${s}@2x.png >/dev/null
  done
  iconutil -c icns icon.iconset -o icon.icns
fi
.venv/bin/pyinstaller --noconfirm --clean --distpath dist --workpath build CardPregrader.spec
APPB="dist/Card Pregrader.app"
codesign --force --deep --sign - "$APPB"
codesign --verify --deep --strict "$APPB" && echo "signature ok (ad-hoc)"
echo "built: $(pwd)/$APPB"

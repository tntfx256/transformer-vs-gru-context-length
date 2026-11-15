#!/bin/sh
# Build NAME.html and NAME.pdf from NAME.md (default: report) with pandoc + headless Chrome; no LaTeX needed.
# Usage: ./build.sh [NAME]   (NAME.md in this folder; default: report)
set -eu
cd "$(dirname "$0")"
NAME="${1:-report}"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
pandoc "$NAME.md" --from markdown+implicit_figures --to html5 --standalone --math-method=mathml \
  --embed-resources --css report.css --metadata lang=en -o "$NAME.html"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/$NAME.pdf" "file://$PWD/$NAME.html" 2>/dev/null
echo "built $PWD/$NAME.pdf"

#!/bin/sh
# Build report.html and report.pdf from report.md (pandoc + headless Chrome; no LaTeX needed).
set -eu
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
pandoc report.md --from markdown+implicit_figures --to html5 --standalone --math-method=mathml \
  --embed-resources --css report.css --metadata lang=en -o report.html
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/report.pdf" "file://$PWD/report.html" 2>/dev/null
echo "built $PWD/report.pdf"

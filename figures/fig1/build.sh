#!/usr/bin/env bash
# Build Fig. 1: PowerPoint slide (pptxgenjs) -> PDF (LibreOffice, headless) -> 600-dpi PNG preview (pdftoppm), all in
# ../out/main. Needs Node.js with this folder's packages (run "npm ci" here once), LibreOffice (soffice or libreoffice
# on PATH, or $SOFFICE) and pdftoppm (poppler-utils).
# After editing the slide by hand in PowerPoint, export it as PDF from PowerPoint to the same name instead of rerunning.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$here/../${FIG_OUT:-out}/main"
soffice="${SOFFICE:-$(command -v soffice || command -v libreoffice || true)}"
[[ -n "$soffice" ]] || { echo "LibreOffice not found: install it or set SOFFICE" >&2; exit 1; }
cd "$here"
[[ -d node_modules ]] || { echo "Node packages missing: run 'npm ci' in $here" >&2; exit 1; }
node build_fig1.js
profile="$(mktemp -d)"                          # throw-away LibreOffice profile, so a running instance does not interfere
trap 'rm -rf "$profile"' EXIT
SAL_USE_VCLPLUGIN=svp "$soffice" "-env:UserInstallation=file://$profile" --headless --convert-to pdf --outdir "$out" \
  "$out/fig1_framework.pptx" >/dev/null
pdftoppm -png -r 600 -singlefile "$out/fig1_framework.pdf" "$out/fig1_framework"
echo "Built $out/fig1_framework.{pptx,pdf,png}"

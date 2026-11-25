#!/usr/bin/env bash
# Rebuild every figure of the article (Figs 1-6, Extended Data Figs 1-10) and run the figure QA.
#
#   bash figures/build_all.sh                 # figures -> QA (uses the figure data already in figures/data)
#   bash figures/build_all.sh --data          # first rebuild the figure data from the 25d batch results
#
# Without --data the figure data are built only when figures/data/numbers.json is missing (a fresh checkout).
# Stages: data_build/ (figure data) -> run_cells.py --all (Figs 2-6, Extended Data Figs 1-10) ->
# fig1/build.sh (Fig. 1, PowerPoint) -> qa/run_qa.py (exits non-zero on any failed check). Output: out/main, out/ed.
# Environment: PYTHON (default: the repository's .venv/bin/python), SMR_RESULTS_DIR (default: the repository's
# results/), SOFFICE (LibreOffice executable, default: soffice or libreoffice on PATH).
# Colours come from the role files in tokens/ (chord_E9.json, table_E9.json); together with the four switches below
# they define the published figure set.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # keep the folders free of __pycache__
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${PYTHON:-$here/../.venv/bin/python}"
if [[ -n "${SMR_RESULTS_DIR:-}" ]]; then
  SMR_RESULTS_DIR="$(cd "$SMR_RESULTS_DIR" && pwd)"   # absolute, since the data stage runs inside data_build/
  export SMR_RESULTS_DIR
fi
cd "$here"

export FIG_ROLES="$here/tokens/chord_E9.json" FIG_ROLE_TABLE="$here/tokens/table_E9.json" \
       F5A_STYLE=vfade F4A_GRAD=1 ED3C_FIX=1 F5A_LABELS_IN=1 FIG_OUT=out

if [[ "${1:-}" == "--data" || ! -e data/numbers.json ]]; then
  (cd data_build && "$py" extract.py && "$py" extract_extra.py && for f in extra_*.py; do [[ -e "$f" ]] && "$py" "$f"; done)
fi
"$py" run_cells.py --all
bash fig1/build.sh
"$py" qa/run_qa.py

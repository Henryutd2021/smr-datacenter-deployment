# Figures

This folder draws every figure of the article from the paper batch results: main-text Figs 1–6 (Fig. 1 is a
PowerPoint slide) and Extended Data Figs 1–10. It also writes the article's Source Data (`data/article/`). Nothing
here solves a model: every stage reads saved results and the frozen 25d inputs.

## Pipeline

The inputs (first four lines) are named from the repository root, the outputs from `figures/`.

```text
results/rerun_25d_2026-10-22/                 paper batch: saved plans, report/ and analysis/ tables
results/supplement_unannounced_2026-11-24/    plans with half or all of the unannounced load (Fig. 6)
frozen 25d inputs (data/processed/, data/inputs/, config/) through the smr_dc_learning package
data/raw/geo/cb_2023_us_state_5m.zip          US state outlines for the maps
        │
        ▼
data_build/  ──►  data/source_data/*.csv, data/numbers*.json                         (figure data)
        │
        ├──► cells/*.py via run_cells.py ──► out/main (Figs 2–6), out/ed (Extended Data Figs 1–10)  ──┐
        ├──► fig1/build_fig1.js via fig1/build.sh ──► out/main/fig1_framework.{pptx,pdf,png}             │
        │                                                                                                 ▼
        │                                                                                          qa/run_qa.py
        └──► make_source_data.py ──► ../data/article/source_data/*.csv, ../data/article/README.md   (Source Data)
```

## Requirements

- The repository's Python environment (`.venv`, see the top-level README) with the `smr_dc_learning` package.
- The Arial font. Matplotlib falls back to Helvetica or DejaVu Sans without it, and the QA step then reports the font.
  On Debian or Ubuntu it comes with `ttf-mscorefonts-installer`; delete matplotlib's font cache after installing it.
- For Fig. 1: Node.js 22 with npm (run `npm ci` once in `figures/fig1/` to install the locked packages), LibreOffice
  (`soffice` or `libreoffice`, used headless to export the slide to PDF) and `pdftoppm` from poppler-utils (PNG preview).

The published figures were built with Python 3.10.12 and the package versions of `requirements-lock.txt`
(matplotlib 3.10.9), Node.js 22.16.0, LibreOffice 7.3.7 and pdftoppm 22.02.

## How to run

From the repository root:

```bash
bash figures/build_all.sh --data     # figure data from results/, then every figure, then QA (about 1 min)
bash figures/build_all.sh            # figures and QA from the existing figure data
.venv/bin/python -B figures/make_source_data.py figures/data/source_data data/article/source_data
```

`build_all.sh` without `--data` builds the figure data first when `figures/data/numbers.json` does not exist. The last
command renames the figure data by the panels of the published figures, writes them to `data/article/source_data/`
and writes their description to `data/article/README.md`.

To draw single figures, run from `figures/` with the settings that `build_all.sh` exports (otherwise the colours differ
from the published figures):

```bash
cd figures
export FIG_ROLES=$PWD/tokens/chord_E9.json FIG_ROLE_TABLE=$PWD/tokens/table_E9.json \
       F5A_STYLE=vfade F4A_GRAD=1 ED3C_FIX=1 F5A_LABELS_IN=1
../.venv/bin/python -B run_cells.py fig3 ed4
```

### Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `SMR_RESULTS_DIR` | `<repository>/results` | folder that holds `rerun_25d_2026-10-22/` and `supplement_unannounced_2026-11-24/` |
| `PYTHON` | `<repository>/.venv/bin/python` | interpreter used by `build_all.sh` |
| `SOFFICE` | `soffice` or `libreoffice` on `PATH` | LibreOffice executable used by `fig1/build.sh` |
| `FIG_OUT` | `out` | output folder, relative to `figures/` |
| `FIG_ROLES`, `FIG_ROLE_TABLE` | set by `build_all.sh` | colour roles of the published figures (`tokens/chord_E9.json`, `tokens/table_E9.json`) |
| `F5A_STYLE=vfade`, `F4A_GRAD=1`, `ED3C_FIX=1`, `F5A_LABELS_IN=1` | set by `build_all.sh` | published styles: vertical fade of the Fig. 5a areas, fading Fig. 4a bars, Extended Data Fig. 3c colours, Fig. 5a line-end labels inside the plot |

`E9` in the role-file names is the label of the published figure set.

## Outputs

All outputs are generated and listed in `.gitignore`; every run rewrites them.

- `data/source_data/`: the figure data, 43 CSV files and `Fig2a_states.geojson`, with English column names. The
  scripts check derived values against independent numbers as they write them.
- `data/numbers.json`, `data/numbers_extra.json`, `data/numbers_fig3.json`: key numbers, each with its source; the
  figures print some of them.
- `out/main/` and `out/ed/`: each figure as PDF (vector, TrueType Arial) and as a 600-dpi PNG; `out/main/fig1_framework.pptx`
  is the editable Fig. 1 slide. `out/layout/` holds the axis edges of each figure for the QA step.
- `qa/report.txt` and `qa/cvd/`: the QA report and colour-vision sheets.

## Folders

- `tokens/`: `tokens.json` sets type sizes, stroke weights, dashes, marker sizes and the colour families (each with four
  tiers: L for backgrounds, F for areas, M for lines and marks, D for emphasis). `chord_E9.json` (role colours) and
  `table_E9.json` (the role each figure's colour families take) rebind the families before each figure is drawn: in
  every figure, component learning takes role P, system learning K, and references and no-change marks N.
- `figkit/`: the shared drawing kit. `style.py` reads the tokens and sets the matplotlib defaults, and `fmt()` prints
  numbers rounded half up with thousands separators. `layout.py` provides `Canvas`, which places every axes box in
  millimetres from the top-left corner of the 180 mm canvas. `marks.py` holds the shared marks (guides, labels,
  leaders, brackets, keys, colour ramps, map graticule). `io.py` saves the PDF and PNG and trims the blank above and
  below the figure to 0.3 mm. `qa.py` holds the checks.
- `data_build/`: `figdata.py` reads the results and inputs; `extract.py`, `extract_extra.py` and `extra_fig*.py` write
  the figure data.
- `cells/`: one file per figure, each starting with `# %% <name>`, plus `00_setup.py`. A `LAYOUT` dictionary at the
  top of each cell holds the millimetre boxes of its panels.
- `run_cells.py`: runs the setup cell and then the named cells (`--all` for every figure).
- `fig1/`: `build_fig1.js` builds Fig. 1 with pptxgenjs from the tokens and the figure data; every shape and text box is
  a separate, editable PowerPoint object. `build.sh` writes the slide and exports it to PDF and PNG.
- `qa/run_qa.py`: audits every exported figure.
- `make_source_data.py`: writes the published Source Data from the figure data.

## Quality checks

`qa/run_qa.py` reads each exported PDF and PNG of Figs 2–6 and Extended Data Figs 1–10 and checks:

- page width 180 mm and height of at most 170 mm;
- Arial only, at the token sizes (5, 6, 6.5 and 8 pt), with bold only on panel letters;
- text colours limited to the two inks and white, no text overlapping other text and no text outside the canvas;
- no pattern fills, no stroke heavier than 1 pt, and every stroke at one of the five token weights;
- blank bands inside a figure of at most 3 mm across or down, outer blank of at most 0.6 mm, and no axis edges that
  nearly line up (0.2–2 mm apart);
- no hard-coded line widths or marker sizes in `cells/` (they must come from the tokens).

It also writes colour-vision sheets (deuteranopia, protanopia, tritanopia) to `qa/cvd/` and exits with status 1 if
any check fails. Fig. 1 is a PowerPoint slide and is not audited.

Known exception: Fig. 6 has a 4.4 mm blank band down the figure, between panels a and b, against the 3 mm limit. The
published figure has this band, so `build_all.sh` ends with status 1 at the QA step after every figure is written.
All other checks pass.

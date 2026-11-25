# %% setup
"""Figures of the article. Each cell draws one figure at its printed size (180 mm wide) from the figure data in
data/source_data and writes PDF and PNG files to out/main (Figs 2-6) or out/ed (Extended Data). Fig. 1 is built
in PowerPoint by fig1/build_fig1.js. Layout boxes are in millimetres from the top-left corner of each canvas and sit in
a LAYOUT dictionary at the top of each cell, so any panel or label can be moved by changing one number."""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, RegularPolygon

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import figkit as K  # noqa: E402
from figkit import C, DASH, FS, GRID, INK, INK2, LW, RULE, WHITE, Canvas, fmt  # noqa: E402
from figkit import M  # noqa: E402

K.apply()
SD = ROOT / "data/source_data"
OUT = ROOT / os.environ.get("FIG_OUT", "out")  # FIG_OUT redirects the output folder
OUT_MAIN, OUT_ED = OUT / "main", OUT / "ed"
N = {k: v["value"] for k, v in json.loads((ROOT / "data/numbers.json").read_text()).items()}
REGION_ORDER = ["PJM", "Non-ISO West", "MISO", "ERCOT", "Non-ISO Southeast", "SPP", "NYISO", "CAISO", "ISO-NE"]
YEARS = np.arange(2030, 2061)


def sd(name: str) -> pd.DataFrame:
    return pd.read_csv(SD / f"{name}.csv")


def entry(df, **match) -> float:
    """Upper end of the search interval for the additional revenue needed for first orders."""
    q = df
    for k, v in match.items():
        q = q[q[k] == v]
    assert len(q) == 1, (match, len(q))
    return float(q.entry_upper_usd_per_mwh.iloc[0])

"""Annual NLCD 2024 (30 m) -> 90 m majority class and class-group fractions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from ..grid import NLCD_RES, Grid
from . import LayerInfo

CLASSES = {11: "open_water", 12: "perennial_ice_snow", 21: "developed_open_space", 22: "developed_low",
           23: "developed_medium", 24: "developed_high", 31: "barren", 41: "deciduous_forest",
           42: "evergreen_forest", 43: "mixed_forest", 52: "shrub_scrub", 71: "grassland", 81: "pasture_hay",
           82: "cultivated_crops", 90: "woody_wetlands", 95: "emergent_wetlands"}
GROUPS = {
    "frac_developed": [21, 22, 23, 24], "frac_developed_lmh": [22, 23, 24], "frac_developed_mh": [23, 24],
    "frac_water": [11], "frac_wetland": [90, 95], "frac_forest": [41, 42, 43], "frac_agriculture": [81, 82],
    "frac_open": [31, 52, 71], "frac_barren": [31], "frac_snow": [12],
}
CODE_INDEX = {c: i for i, c in enumerate(CLASSES)}


def _aggregate(args):
    nlcd_path, window, factor = args
    r0, c0, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
    fine = Window(c0 * factor, r0 * factor, w * factor, h * factor)
    with rasterio.open(nlcd_path) as src:
        a = src.read(1, window=fine, boundless=True, fill_value=250)
    # per-class counts within each factor x factor block
    counts = np.zeros((len(CLASSES), h, w), dtype=np.uint8)
    blocks = a.reshape(h, factor, w, factor)
    for code, i in CODE_INDEX.items():
        counts[i] = (blocks == code).sum(axis=(1, 3))
    valid = counts.sum(axis=0).astype(np.uint8)
    majority = np.array(list(CLASSES), dtype=np.uint8)[counts.argmax(axis=0)]
    majority[valid == 0] = 0
    out = {"nlcd_class": majority, "nlcd_valid_n": valid}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, codes in GROUPS.items():
            n = sum(counts[CODE_INDEX[c]].astype(np.uint16) for c in codes)
            pct = np.where(valid > 0, np.round(100.0 * n / np.maximum(valid, 1)), 255).astype(np.uint8)
            out[name] = pct
    return window, out


def build(grid: Grid, nlcd_tif: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    factor = round(grid.res / NLCD_RES)
    names = ["nlcd_class", "nlcd_valid_n", *GROUPS]
    profiles = {"nlcd_class": ("uint8", 0), "nlcd_valid_n": ("uint8", None)}
    for g in GROUPS:
        profiles[g] = ("uint8", 255)
    out_dir.mkdir(parents=True, exist_ok=True)
    dsts = {n: rasterio.open(out_dir / f"{n}.tif", "w", **grid.profile(*profiles[n])) for n in names}
    hist = np.zeros(256, dtype=np.int64)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_aggregate, (str(nlcd_tif), w, factor)) for w in grid.windows(2048)]
            for i, fut in enumerate(as_completed(futs), 1):
                window, arrays = fut.result()
                for n, arr in arrays.items():
                    dsts[n].write(arr, 1, window=window)
                hist += np.bincount(arrays["nlcd_class"].ravel(), minlength=256)
                if i % 50 == 0:
                    print(f"landcover {i}/{len(futs)}", flush=True)
    finally:
        for d in dsts.values():
            d.close()
    src = ["nlcd_2024"]
    infos = [LayerInfo("nlcd_class", f"{out_dir}/nlcd_class.tif", "uint8", "NLCD class code", 0, src,
                       "Majority NLCD 2024 class among the 3x3 30 m cells (0 = no valid data)",
                       codes={str(k): v for k, v in CLASSES.items()},
                       stats={"cells_by_class": {str(k): int(hist[k]) for k in CLASSES}, "nodata_cells": int(hist[0])}),
             LayerInfo("nlcd_valid_n", f"{out_dir}/nlcd_valid_n.tif", "uint8", "count 0-9", None, src,
                       "Number of valid 30 m NLCD cells in the 90 m cell (0 = outside NLCD coverage)")]
    for g, codes in GROUPS.items():
        infos.append(LayerInfo(g, f"{out_dir}/{g}.tif", "uint8", "percent of valid 30 m cells", 255, src,
                               f"Share of NLCD classes {codes} within the cell", codes={"classes": codes}))
    return infos

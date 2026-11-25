"""Distance to developed land (NLCD developed low/medium/high) as the national residence/structure proxy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from ..distance import distance_layer
from ..grid import Grid
from ..vectors import write_array
from . import LayerInfo


def build(grid: Grid, layer_dir: Path, workers: int = 32, min_pct: int = 34) -> list[LayerInfo]:
    with rasterio.open(layer_dir / "frac_developed_lmh.tif") as src:
        frac = src.read(1)
    mask = ((frac != 255) & (frac >= min_pct)).astype(np.uint8)
    del frac
    mpath = write_array(layer_dir / "mask_developed_lmh.tif", mask, grid)
    n = int(mask.sum())
    del mask
    distance_layer(mpath, layer_dir / "dist_developed_lmh.tif", grid, max_m=20_000, workers=workers)
    return [LayerInfo("mask_developed_lmh", f"{layer_dir}/mask_developed_lmh.tif", "uint8", "0/1", None, ["nlcd_2024"],
                      f"Cells with >= {min_pct} % NLCD developed low/medium/high intensity (>= 3 of 9 sub-cells): residence/structure proxy", stats={"cells": n}),
            LayerInfo("dist_developed_lmh", f"{layer_dir}/dist_developed_lmh.tif", "uint16", "m/10 (cap 20000 m)", 65535, ["nlcd_2024"],
                      "Distance to the nearest developed (low/medium/high intensity) cell; proxy for distance to residences and structures")]

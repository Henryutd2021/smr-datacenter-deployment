"""Combined cooling-water makeup sources (OR-SAGE 'adequate stream flow within 20 miles', plus lakes and coast).

Built from existing masks: river classes (mean annual flow), lakes >= 1 km2, coast. Distances saturate at 100 km.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from ..distance import distance_layer
from ..grid import Grid
from ..vectors import write_array
from . import LayerInfo

SOURCES = {  # name -> (river class mask, description)
    "cooling_source_small": ("mask_river_q250cfs", ">= 250 cfs river (10,000 gpm makeup class)"),
    "cooling_source_smr": ("mask_river_q1500cfs", ">= 1,500 cfs river (65,000 gpm makeup class, ORNL/TM-2012/403)"),
    "cooling_source_large": ("mask_river_q4500cfs", ">= 4,500 cfs river (200,000 gpm makeup class, EPRI large LWR)"),
}


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def build(grid: Grid, layer_dir: Path, workers: int = 32) -> list[LayerInfo]:
    lakes = _read(layer_dir / "mask_lake_ge1km2.tif") > 0
    coast = _read(layer_dir / "mask_coast.tif") > 0
    infos = []
    for name, (river_mask, desc) in SOURCES.items():
        mask = (_read(layer_dir / f"{river_mask}.tif") > 0) | lakes | coast
        mpath = write_array(layer_dir / f"mask_{name}.tif", mask.astype(np.uint8), grid)
        n = int(mask.sum())
        del mask
        distance_layer(mpath, layer_dir / f"dist_{name}.tif", grid, max_m=100_000, workers=workers)
        infos.append(LayerInfo(f"mask_{name}", str(mpath), "uint8", "0/1", None, ["usgs_nhd_2026-09-08", "ornl_orsage"],
                               f"Cells with a {desc}, a lake/reservoir >= 1 km2 or marine coast", stats={"cells": n}))
        infos.append(LayerInfo(f"dist_{name}", f"{layer_dir}/dist_{name}.tif", "uint16", "m/10 (cap 100000 m)", 65535,
                               ["usgs_nhd_2026-09-08", "ornl_orsage"], f"Distance to the nearest cooling makeup source: {desc}, lake >= 1 km2 or coast"))
    return infos

"""Distance to mapped surface water from the cached USGS NHD selection (2026-09-08 pull).

Rivers: NHD medium-resolution flowlines with total drainage area >= 1,000 km2 (with NHDPlus mean annual
flow QE_MA, cfs, where present); lakes/reservoirs >= 1 km2; coast (SeaOcean/BayInlet polygons).
Distances describe mapped water, never withdrawable supply or water rights.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import shape

from ..distance import distance_layer
from ..grid import Grid
from ..vectors import rasterize_mask, to_grid_crs, write_array
from . import LayerInfo

CACHE = "smr_siting_2026-09-08/water"


def load_features(raw_root: Path, key: str) -> gpd.GeoDataFrame:
    rows, geoms = [], []
    for p in sorted((raw_root.parent / CACHE / key).glob("features_*.geojson.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for feat in json.load(f)["features"]:
                rows.append({k.lower(): v for k, v in (feat.get("properties") or {}).items()})
                geoms.append(shape(feat["geometry"]) if feat.get("geometry") else None)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def _mask_and_distance(name, geoms, grid, out_dir, max_m, workers, all_touched=True):
    mask = rasterize_mask(geoms, grid, all_touched=all_touched)
    mpath = write_array(out_dir / f"mask_{name}.tif", mask, grid)
    n = int(mask.sum())
    del mask
    distance_layer(mpath, out_dir / f"dist_{name}.tif", grid, max_m=max_m, workers=workers)
    return n


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    src = ["usgs_nhd_2026-09-08"]
    infos = []
    rivers = to_grid_crs(load_features(raw_root, "conus_rivers"), grid)
    if "qe_ma" not in rivers.columns:
        rivers["qe_ma"] = np.nan
    rivers["qe_ma"] = pd.to_numeric(rivers["qe_ma"], errors="coerce")
    for c in ["totdasqkm", "streamorde"]:
        if c not in rivers.columns:
            rivers[c] = np.nan
    if "gnis_name" not in rivers.columns:
        rivers["gnis_name"] = ""
    lakes = to_grid_crs(load_features(raw_root, "conus_lakes"), grid)
    river_poly = to_grid_crs(load_features(raw_root, "conus_river_polygons"), grid)
    coast = to_grid_crs(load_features(raw_root, "conus_coast"), grid)
    specs = [
        ("river_major", list(rivers.geometry) + list(river_poly.geometry), 100_000,
         "NHD flowlines with total drainage area >= 1,000 km2 (plus large river polygons)"),
        ("river_q250cfs", list(rivers.loc[rivers.qe_ma >= 250, "geometry"]), 100_000,
         "flowlines with NHDPlus mean annual flow >= 250 cfs (~10x makeup for a 10,000 gpm SMR sensitivity, OR-SAGE 2012)"),
        ("river_q700cfs", list(rivers.loc[rivers.qe_ma >= 700, "geometry"]), 100_000,
         "flowlines with mean annual flow >= 700 cfs (~10x 30,000 gpm makeup, 360 MWe iPWR, OR-SAGE 2013)"),
        ("river_q1000cfs", list(rivers.loc[rivers.qe_ma >= 1000, "geometry"]), 100_000,
         "flowlines with NHDPlus mean annual flow >= 1,000 cfs (28 m3/s)"),
        ("river_q1500cfs", list(rivers.loc[rivers.qe_ma >= 1500, "geometry"]), 100_000,
         "flowlines with mean annual flow >= 1,500 cfs (~10x 65,000 gpm makeup, 540 MWe SMR bound, OR-SAGE 2012)"),
        ("river_q4500cfs", list(rivers.loc[rivers.qe_ma >= 4500, "geometry"]), 200_000,
         "flowlines with mean annual flow >= 4,500 cfs (~10x 200,000 gpm makeup, large LWR, EPRI/OR-SAGE)"),
        ("river_q10000cfs", list(rivers.loc[rivers.qe_ma >= 10000, "geometry"]), 200_000,
         "flowlines with NHDPlus mean annual flow >= 10,000 cfs (283 m3/s)"),
        ("lake_ge1km2", list(lakes.geometry), 100_000, "NHD LakePond/Reservoir polygons >= 1 km2"),
        ("coast", list(coast.geometry), 300_000, "NHD SeaOcean/BayInlet polygons (marine coast and bays)"),
    ]
    for name, geoms, max_m, desc in specs:
        n = _mask_and_distance(name, geoms, grid, out_dir, max_m, workers)
        infos.append(LayerInfo(f"mask_{name}", f"{out_dir}/mask_{name}.tif", "uint8", "0/1", None, src,
                               f"Cells touched by {desc}", stats={"cells": n, "features": len(geoms)}))
        infos.append(LayerInfo(f"dist_{name}", f"{out_dir}/dist_{name}.tif", "uint16", f"m/10 (cap {max_m} m)",
                               65535, src, f"Distance to nearest cell of {desc}"))
    # water-availability proxy table for later joins
    rivers[["gnis_name", "totdasqkm", "qe_ma", "streamorde"]].describe().to_csv(out_dir / "water_river_stats.csv")
    return infos

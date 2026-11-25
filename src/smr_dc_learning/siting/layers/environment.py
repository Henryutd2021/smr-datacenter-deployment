"""Environmental / hazard layers from the OR-SAGE, GRIDCERF and STAND literature.

- landslide susceptibility (USGS Belair et al. 2024 slope-relief models, 90 m; n10 index and lw score) -> class rasters
- EPA nonattainment areas (all NAAQS standards, GRIDCERF air-permitting constraint) -> count of standards per cell
- BTS National Waterway Network (navigable waters, GRIDCERF heavy-haul / OR-SAGE barge access) -> distance
- EPA FRS hazard classes (refineries, chemical manufacturing, explosives, gas processing/compression, petroleum terminals)
  -> distances (OR-SAGE refinery 1 mi; STAND chemical/energy hazards 5 mi)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

from ..arcgis import read_layer
from ..grid import Grid
from ..vectors import rasterize_values, to_grid_crs, write_array
from . import LayerInfo
from .common import mask_and_distance

NAA_FILES = ["ozone_8hr_2015std_naa", "ozone_8hr_2008std_naa", "pm25_2012std_naa", "pm25_2006std_naa", "pm10_1987std_naa",
             "so2_2010std_naa", "lead_2008std_naa", "co_1971std_naa"]
# USGS national landslide susceptibility map classes on the n10 neighbourhood index (0-81): analyst breaks that follow the
# USGS map legend ordering (very low < low < moderate < high < very high). Recorded in the manifest and adjustable.
N10_BREAKS = {"none": 0, "any": 1, "majority": 41, "dominant": 65}  # 0 susceptible sub-cells; >=1; >=41 (majority of the 81 sub-cells); >=65 (>= 80 %)


def _window_landslide(args):
    tif, window, grid_dict = args
    grid = Grid(**grid_dict)
    r0, c0, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
    transform = Affine(grid.res, 0, grid.x0 + c0 * grid.res, 0, -grid.res, grid.y0 - r0 * grid.res)
    with rasterio.open(tif) as src, WarpedVRT(src, crs=grid.crs, transform=transform, width=w, height=h,
                                              resampling=Resampling.nearest, nodata=src.nodata) as vrt:
        a = vrt.read(1)
    out = np.where(a == 2147483647, 255, np.clip(a, 0, 254)).astype(np.uint8)
    return window, out


def build_landslide(grid: Grid, raw_root: Path, out_dir: Path, workers: int) -> list[LayerInfo]:
    infos = []
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    for key, tif in [("landslide_n10", raw_root / "landslide/n10/n10_susc/n10_conus.tif"), ("landslide_lw", raw_root / "landslide/lw/lw_susc/lw_conus.tif")]:
        hist = np.zeros(256, dtype=np.int64)
        with rasterio.open(out_dir / f"{key}.tif", "w", **grid.profile("uint8", 255)) as dst, ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_window_landslide, (str(tif), w, grid_dict)) for w in grid.windows(2048)]
            for fut in as_completed(futs):
                window, arr = fut.result()
                dst.write(arr, 1, window=window)
                hist += np.bincount(arr.ravel(), minlength=256)
        infos.append(LayerInfo(key, f"{out_dir}/{key}.tif", "uint8", "index", 255, ["usgs_landslide_2024"],
                               f"USGS 2024 slope-relief landslide susceptibility ({'neighbourhood count index n10, 0-81' if key.endswith('n10') else 'weighted linear model score'}), "
                               "nearest source cell (the source grid is ~90 m in NAD83 geographic); 255 = nodata",
                               codes={"n10_class_breaks": N10_BREAKS} if key.endswith("n10") else {},
                               stats={"cells_by_value": {str(i): int(hist[i]) for i in range(256) if hist[i]}}))
    return infos


def build_naa(grid: Grid, raw_root: Path, out_dir: Path) -> list[LayerInfo]:
    count = np.zeros(grid.shape, dtype=np.uint8)
    per_std = {}
    for name in NAA_FILES:
        z = raw_root / "epa_naa" / f"{name}_shapefile.zip"
        if not z.exists():
            continue
        g = to_grid_crs(gpd.read_file(f"zip://{z}"), grid)
        m = rasterize_values(g.geometry, np.ones(len(g), dtype=np.uint8), grid, dtype=np.uint8, fill=0, all_touched=True)
        per_std[name] = int(m.sum())
        count += m
        del m
    write_array(out_dir / "naa_count.tif", count, grid)
    return [LayerInfo("naa_count", f"{out_dir}/naa_count.tif", "uint8", "count of NAAQS standards", None, ["epa_greenbook_naa"],
                      "Number of EPA nonattainment-area designations (ozone 2015/2008, PM2.5 2012/2006, PM10, SO2 2010, lead 2008, CO) covering the cell; "
                      "GRIDCERF treats nonattainment as an optional technology-specific constraint (construction/backup-diesel permitting burden)",
                      stats={"cells_by_standard": per_std, "cells_any": int((count > 0).sum())})]


def build_waterways(grid: Grid, raw_root: Path, out_dir: Path, workers: int) -> list[LayerInfo]:
    lines = to_grid_crs(read_layer(raw_root / "bts_waterway_lines"), grid)
    return mask_and_distance("waterway", grid, out_dir, geoms=lines.geometry, max_m=100_000, workers=workers,
                             description="USDOT BTS National Waterway Network lines (navigable inland and coastal waterways)",
                             sources=["bts_ntad_waterway"], stats={"n_lines": len(lines)})


def build_hazard_classes(grid: Grid, raw_root: Path, out_dir: Path, workers: int) -> list[LayerInfo]:
    f = pd.read_parquet(raw_root / "frs/frs_rmp_tri.parquet")
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    infos = []
    for cls, desc, max_m in [
        ("refinery", "EPA FRS facilities with NAICS 324110 petroleum refineries (OR-SAGE: avoid within 1 mile)", 50_000),
        ("chemical", "EPA FRS facilities with NAICS 3251-3259 chemical manufacturing (STAND: chemical hazard flag within 5 miles)", 50_000),
        ("explosives", "EPA FRS facilities with NAICS 325920 explosives manufacturing", 50_000),
        ("gas_processing", "EPA FRS facilities with NAICS 211130 / 486210 / 221210 gas processing, pipeline transport (compressor stations) and distribution (STAND: energy hazard flag within 5 miles)", 50_000),
        ("petroleum_terminal", "EPA FRS facilities with NAICS 424710 / 493190 bulk petroleum terminals and storage", 50_000),
    ]:
        s = f[f[f"is_{cls}"]]
        x, y = tr.transform(s.LONGITUDE83.to_numpy(float), s.LATITUDE83.to_numpy(float))
        infos += mask_and_distance(f"haz_{cls}", grid, out_dir, x=x, y=y, max_m=max_m, workers=workers, description=desc, sources=["epa_frs"], reuse=False)
    return infos


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    infos += build_landslide(grid, raw_root, out_dir, workers)
    infos += build_naa(grid, raw_root, out_dir)
    if (raw_root / "bts_waterway_lines/manifest.json").exists():
        infos += build_waterways(grid, raw_root, out_dir, workers)
    infos += build_hazard_classes(grid, raw_root, out_dir, workers)
    return infos

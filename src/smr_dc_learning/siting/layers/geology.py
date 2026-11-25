"""Ground and coastal hazard layers.

- karst: USGS OFR 2014-1156 karst map (carbonate and evaporite rocks; Exposure E = at or near the surface) -> masks
- vs30: USGS global slope-based Vs30 (30 arc-second netCDF) -> uint16 m/s (NEHRP site-class proxy; < 180 m/s = class E)
- underground coal mines: NETL EDX underground mining polygons (abandoned known / partially known, current, past) -> mask
- coastal low-lying land: derived from the 3DEP elevation and coast-distance layers (elev <= 3 m within 20 km of the coast)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

from ..arcgis import read_layer
from ..grid import Grid
from ..vectors import rasterize_mask, read_window, to_grid_crs, write_array
from . import LayerInfo

KARST_FILES = ["Carbonates48", "Evaporites48"]
VS30_NODATA = 65535
COASTAL_ELEV_M = 3
COASTAL_DIST_M = 20_000
MINE_DIRS = ["netl_mine_ug_abandoned_known", "netl_mine_ug_abandoned_partial", "netl_mine_ug_current", "netl_mine_ug_past"]


def build_karst(grid: Grid, raw_root: Path, out_dir: Path) -> list[LayerInfo]:
    frames = [gpd.read_file(raw_root / f"karst/extracted/Shapefiles/Continguous48/{n}.shp") for n in KARST_FILES]
    k = to_grid_crs(pd.concat(frames, ignore_index=True), grid)
    infos = []
    for name, sel, desc in [("karst_exposed", k.Exposure == "E", "carbonate or evaporite rocks at or near the land surface (USGS 2014 karst map, Exposure E)"),
                            ("karst_any", np.ones(len(k), bool), "carbonate or evaporite rocks, exposed or buried under < 300 ft of sediment (USGS 2014 karst map)")]:
        mask = rasterize_mask(list(k.loc[sel, "geometry"]), grid, all_touched=False)
        write_array(out_dir / f"mask_{name}.tif", mask, grid)
        n = int(mask.sum())
        del mask
        infos.append(LayerInfo(f"mask_{name}", f"{out_dir}/mask_{name}.tif", "uint8", "0/1", None, ["usgs_karst_2014"],
                               f"Cells whose centre lies on {desc}", stats={"cells": n, "polygons": int(sel.sum()),
                                                                             "karst_type": k.loc[sel, "KARST_TYPE"].value_counts().to_dict()}))
    return infos


def _window_vs30(args):
    grd, window, grid_dict = args
    grid = Grid(**grid_dict)
    r0, c0, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
    transform = Affine(grid.res, 0, grid.x0 + c0 * grid.res, 0, -grid.res, grid.y0 - r0 * grid.res)
    with rasterio.open(grd) as src, WarpedVRT(src, src_crs="EPSG:4326", crs=grid.crs, transform=transform, width=w, height=h,
                                              resampling=Resampling.bilinear, nodata=np.nan) as vrt:
        a = vrt.read(1)
    out = np.where(np.isfinite(a) & (a > 0), np.clip(np.round(a), 1, VS30_NODATA - 1), VS30_NODATA).astype(np.uint16)
    return window, out


def build_vs30(grid: Grid, raw_root: Path, out_dir: Path, workers: int) -> list[LayerInfo]:
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    grd = str(raw_root / "vs30/global_vs30.grd")
    hist = np.zeros(6, dtype=np.int64)  # NEHRP-style bins: <180, 180-360, 360-760, 760-1500, >=1500, nodata
    with rasterio.open(out_dir / "vs30_ms.tif", "w", **grid.profile("uint16", VS30_NODATA)) as dst, ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_window_vs30, (grd, w, grid_dict)) for w in grid.windows(2048)]
        for fut in as_completed(futs):
            window, arr = fut.result()
            dst.write(arr, 1, window=window)
            v = arr[arr != VS30_NODATA]
            hist += np.array([(v < 180).sum(), ((v >= 180) & (v < 360)).sum(), ((v >= 360) & (v < 760)).sum(),
                              ((v >= 760) & (v < 1500)).sum(), (v >= 1500).sum(), (arr == VS30_NODATA).sum()], dtype=np.int64)
    return [LayerInfo("vs30_ms", f"{out_dir}/vs30_ms.tif", "uint16", "m/s", VS30_NODATA, ["usgs_vs30_global"],
                      "Time-averaged shear-wave velocity to 30 m, USGS global slope-based proxy (30 arc-second, bilinear); NEHRP class E < 180, D 180-360, C 360-760, B 760-1500, A >= 1500 m/s",
                      stats={"cells_E_lt180": int(hist[0]), "cells_D": int(hist[1]), "cells_C": int(hist[2]), "cells_B": int(hist[3]), "cells_A": int(hist[4]), "cells_nodata": int(hist[5])})]


def build_mines(grid: Grid, raw_root: Path, out_dir: Path) -> list[LayerInfo]:
    frames, counts = [], {}
    for d in MINE_DIRS:
        if (raw_root / d / "manifest.json").exists():
            g = to_grid_crs(read_layer(raw_root / d), grid)
            counts[d] = int(len(g))
            frames.append(g.geometry)
    geoms = pd.concat(frames, ignore_index=True)
    mask = rasterize_mask(list(geoms), grid, all_touched=True)
    write_array(out_dir / "mask_mine_underground.tif", mask, grid)
    n = int(mask.sum())
    del mask
    return [LayerInfo("mask_mine_underground", f"{out_dir}/mask_mine_underground.tif", "uint8", "0/1", None, ["netl_edx_coal_mining"],
                      "Cells touched by a mapped underground coal mine polygon (NETL EDX: abandoned before 1977 known / partially known, current, past) - subsidence screening",
                      stats={"cells": n, "polygons_by_source": counts})]


def _window_coastal(args):
    elev_path, coast_path, elev_nodata, window, grid_dict = args
    grid = Grid(**grid_dict)
    elev = read_window(Path(elev_path), window, grid)
    coast = read_window(Path(coast_path), window, grid).astype(np.float32) * 10.0
    m = (elev != elev_nodata) & (elev <= COASTAL_ELEV_M) & (coast <= COASTAL_DIST_M)
    return window, m.astype(np.uint8)


def build_coastal(grid: Grid, out_dir: Path, workers: int) -> list[LayerInfo]:
    import json

    manifest = json.loads((out_dir / "layers_manifest.json").read_text())
    elev, coast = manifest["elev_m"], manifest["dist_coast"]
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    n = 0
    with rasterio.open(out_dir / "mask_coastal_lowlying.tif", "w", **grid.profile("uint8", None)) as dst, ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_window_coastal, (elev["path"], coast["path"], elev["nodata"], w, grid_dict)) for w in grid.windows(2048)]
        for fut in as_completed(futs):
            window, arr = fut.result()
            dst.write(arr, 1, window=window)
            n += int(arr.sum())
    return [LayerInfo("mask_coastal_lowlying", f"{out_dir}/mask_coastal_lowlying.tif", "uint8", "0/1", None, ["usgs_3dep_1arcsec", "usgs_nhd_2026-09-08"],
                      f"Cells with mean elevation <= {COASTAL_ELEV_M} m within {COASTAL_DIST_M / 1000:.0f} km of the coast (storm-surge / sea-level-rise screening proxy; not a surge model)",
                      stats={"cells": n})]


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    infos += build_karst(grid, raw_root, out_dir)
    print("geology: karst done", flush=True)
    infos += build_vs30(grid, raw_root, out_dir, workers)
    print("geology: vs30 done", flush=True)
    infos += build_mines(grid, raw_root, out_dir)
    print("geology: mines done", flush=True)
    infos += build_coastal(grid, out_dir, workers)
    return infos

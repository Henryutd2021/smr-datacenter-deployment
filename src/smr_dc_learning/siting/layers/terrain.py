"""USGS 3DEP 1-arc-second DEM -> elevation and slope on the 90 m grid.

Per 2048-cell window: warp the overlapping 1-degree tiles to a 30 m grid aligned with the window
(bilinear), compute slope (percent) from 30 m gradients, then aggregate 3 x 3 -> max and mean slope and
mean elevation.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

from ..grid import Grid
from . import LayerInfo

FINE = 30.0


def tiles_for_bounds(bounds, grid: Grid, index: dict) -> list[str]:
    tr = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    xs = [bounds[0], bounds[2], bounds[0], bounds[2], (bounds[0] + bounds[2]) / 2]
    ys = [bounds[1], bounds[1], bounds[3], bounds[3], (bounds[1] + bounds[3]) / 2]
    lon, lat = tr.transform(xs, ys)
    names = []
    for la in range(math.floor(min(lat)), math.ceil(max(lat)) + 1):
        for lo in range(math.floor(min(lon)), math.ceil(max(lon)) + 1):
            n = f"n{la + 1:02d}w{-lo:03d}" if lo < 0 else None
            if n and n in index:
                names.append(n)
    return names


def _window_terrain(args):
    tiles_dir, index, window, grid_dict, factor = args
    grid = Grid(**grid_dict)
    r0, c0, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
    pad = 1  # one fine cell of margin for gradients
    fh, fw = h * factor + 2 * pad, w * factor + 2 * pad
    x0 = grid.x0 + c0 * grid.res - pad * FINE
    y0 = grid.y0 - r0 * grid.res + pad * FINE
    transform = Affine(FINE, 0, x0, 0, -FINE, y0)
    bounds = (x0, y0 - fh * FINE, x0 + fw * FINE, y0)
    names = tiles_for_bounds(bounds, grid, index)
    dem = np.full((fh, fw), np.nan, dtype=np.float32)
    for n in names:
        p = Path(tiles_dir) / f"USGS_1_{n}.tif"
        if not p.exists():
            continue
        try:
            with rasterio.open(p) as src, WarpedVRT(src, crs=grid.crs, transform=transform, width=fw, height=fh,
                                                    resampling=Resampling.bilinear, nodata=np.nan, dtype="float32") as vrt:
                a = vrt.read(1)
        except rasterio.errors.RasterioIOError:
            continue  # corrupt tile: leave nodata, recorded via tiles_unreadable in the manifest
        take = np.isnan(dem) & ~np.isnan(a)
        dem[take] = a[take]
    if np.isnan(dem).all():
        return window, None
    dzdy, dzdx = np.gradient(dem, FINE)
    slope = 100.0 * np.sqrt(dzdx ** 2 + dzdy ** 2)
    core = slice(pad, -pad)
    dem_c, slope_c = dem[core, core], slope[core, core]
    blocks_e = dem_c.reshape(h, factor, w, factor)
    blocks_s = slope_c.reshape(h, factor, w, factor)
    with np.errstate(invalid="ignore"):
        elev = np.nanmean(blocks_e, axis=(1, 3))
        smax = np.nanmax(blocks_s, axis=(1, 3))
        smean = np.nanmean(blocks_s, axis=(1, 3))
    nod = np.isnan(elev)
    elev, smax, smean = (np.nan_to_num(a, nan=0.0) for a in (elev, smax, smean))
    out = {
        "elev_m": np.where(nod, -32768, np.clip(np.round(elev), -32767, 32767)).astype(np.int16),
        "slope_max_pct": np.where(nod, 255, np.minimum(np.round(smax), 254)).astype(np.uint8),
        "slope_mean_pct": np.where(nod, 255, np.minimum(np.round(smean), 254)).astype(np.uint8),
    }
    return window, out


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    tiles_dir = raw_root / "3dep/tiles"
    index = json.loads((raw_root / "3dep/tile_index.json").read_text())
    present = {n for n in index if (tiles_dir / f"USGS_1_{n}.tif").exists()}
    bad_file = raw_root / "3dep/bad_tiles.json"
    unreadable = set(json.loads(bad_file.read_text())) if bad_file.exists() else set()
    factor = round(grid.res / FINE)
    profiles = {"elev_m": ("int16", -32768), "slope_max_pct": ("uint8", 255), "slope_mean_pct": ("uint8", 255)}
    dsts = {n: rasterio.open(out_dir / f"{n}.tif", "w", **grid.profile(*p)) for n, p in profiles.items()}
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    n_empty = 0
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_window_terrain, (str(tiles_dir), {k: index[k] for k in present}, w, grid_dict, factor))
                    for w in grid.windows(2048)]
            for i, fut in enumerate(as_completed(futs), 1):
                window, arrays = fut.result()
                if arrays is None:
                    n_empty += 1
                    for n, (dt, nod) in profiles.items():
                        dsts[n].write(np.full((int(window.height), int(window.width)), nod, dtype=dt), 1, window=window)
                else:
                    for n, arr in arrays.items():
                        dsts[n].write(arr, 1, window=window)
                if i % 50 == 0:
                    print(f"terrain {i}/{len(futs)}", flush=True)
    finally:
        for d in dsts.values():
            d.close()
    src = ["usgs_3dep_1arcsec"]
    st = {"tiles_available": len(present), "tiles_indexed": len(index), "windows_without_dem": n_empty, "tiles_unreadable_at_build": sorted(unreadable)}
    return [LayerInfo("elev_m", f"{out_dir}/elev_m.tif", "int16", "m", -32768, src, "Mean elevation of the 3 x 3 30 m cells (3DEP 1 arc-second, bilinear warp)", stats=st),
            LayerInfo("slope_max_pct", f"{out_dir}/slope_max_pct.tif", "uint8", "percent", 255, src, "Maximum 30 m slope (percent rise) within the 90 m cell", stats=st),
            LayerInfo("slope_mean_pct", f"{out_dir}/slope_mean_pct.tif", "uint8", "percent", 255, src, "Mean 30 m slope (percent rise) within the 90 m cell", stats=st)]

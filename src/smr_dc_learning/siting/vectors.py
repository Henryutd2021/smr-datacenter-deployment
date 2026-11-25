"""Vector -> grid helpers: load to the grid CRS, rasterise masks/attributes, points to cells."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from shapely import make_valid

from .grid import Grid


def to_grid_crs(gdf: gpd.GeoDataFrame, grid: Grid) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        raise ValueError("vector layer has no CRS")
    out = gdf.to_crs(grid.crs)
    invalid = ~out.geometry.is_valid
    if invalid.any():
        out.loc[invalid, "geometry"] = out.loc[invalid, "geometry"].apply(make_valid)
    return out[~out.geometry.is_empty & out.geometry.notna()]


def rasterize_mask(geoms, grid: Grid, all_touched: bool = True) -> np.ndarray:
    """Whole-grid uint8 mask (1 where any geometry touches a cell). Needs rows*cols bytes of RAM."""
    if len(geoms) == 0:
        return np.zeros(grid.shape, dtype=np.uint8)
    return features.rasterize(((g, 1) for g in geoms), out_shape=grid.shape, transform=grid.transform,
                              fill=0, all_touched=all_touched, dtype=np.uint8)


def rasterize_values(geoms, values, grid: Grid, dtype=np.uint16, fill=0, all_touched: bool = False) -> np.ndarray:
    """Whole-grid attribute raster (later geometries overwrite earlier ones)."""
    return features.rasterize(zip(geoms, values, strict=False), out_shape=grid.shape, transform=grid.transform,
                              fill=fill, all_touched=all_touched, dtype=dtype)


def points_to_mask(x: np.ndarray, y: np.ndarray, grid: Grid) -> np.ndarray:
    mask = np.zeros(grid.shape, dtype=np.uint8)
    row, col = grid.xy_to_rc(x, y)
    ok = grid.inside(row, col)
    mask[row[ok], col[ok]] = 1
    return mask


def points_to_sum(x: np.ndarray, y: np.ndarray, weights: np.ndarray, grid: Grid) -> np.ndarray:
    """Sum point weights per cell (float64)."""
    out = np.zeros(grid.shape, dtype=np.float64)
    row, col = grid.xy_to_rc(x, y)
    ok = grid.inside(row, col)
    np.add.at(out, (row[ok], col[ok]), np.asarray(weights, dtype=np.float64)[ok])
    return out


def write_array(path: Path, arr: np.ndarray, grid: Grid, nodata=None, window_size: int = 4096) -> Path:
    """Write a whole-grid array to a tiled compressed GeoTIFF in windows (keeps peak memory flat)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(arr.dtype).name
    with rasterio.open(path, "w", **grid.profile(dtype, nodata)) as dst:
        for w in grid.windows(window_size):
            r0, c0 = int(w.row_off), int(w.col_off)
            dst.write(arr[r0:r0 + int(w.height), c0:c0 + int(w.width)], 1, window=w)
    return path


def read_window(path: Path, window, grid: Grid | None = None) -> np.ndarray:
    """Read a window of a layer; if the layer is on a coarser grid (integer factor), upsample."""
    with rasterio.open(path) as src:
        factor = round(src.transform.a / grid.res) if grid is not None else 1
        if factor == 1:
            return src.read(1, window=window)
        from rasterio.windows import Window

        r0, c0 = int(window.row_off) // factor, int(window.col_off) // factor
        r1 = -(-int(window.row_off + window.height) // factor)
        c1 = -(-int(window.col_off + window.width) // factor)
        coarse = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        fine = np.repeat(np.repeat(coarse, factor, axis=0), factor, axis=1)
        ro, co = int(window.row_off) - r0 * factor, int(window.col_off) - c0 * factor
        return fine[ro:ro + int(window.height), co:co + int(window.width)]

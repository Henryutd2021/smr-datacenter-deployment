"""The CONUS 90 m analysis grid (NLCD Albers, 3 x 3 aggregation of the NLCD 30 m grid).

All layers share this grid so that rasters can be combined cell-by-cell without resampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.windows import Window

# NLCD Annual Collection 1 CONUS grid: 30 m, origin (-2415585, 3314805), 160000 x 105000.
NLCD_WKT = (
    'PROJCS["AEA WGS84",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Albers_Conic_Equal_Area"],'
    'PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],'
    'PARAMETER["standard_parallel_1",29.5],PARAMETER["standard_parallel_2",45.5],'
    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]'
)
NLCD_ORIGIN = (-2415585.0, 3314805.0)
NLCD_RES = 30.0
NLCD_SHAPE = (105000, 160000)  # rows, cols


@dataclass(frozen=True)
class Grid:
    """A regular raster grid: CRS, affine transform and shape."""

    crs_wkt: str
    x0: float
    y0: float
    res: float
    rows: int
    cols: int

    @property
    def crs(self) -> CRS:
        return CRS.from_wkt(self.crs_wkt)

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.x0, 0.0, -self.res, self.y0)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0 - self.rows * self.res, self.x0 + self.cols * self.res, self.y0)

    @property
    def cell_area_km2(self) -> float:
        return self.res * self.res / 1e6

    def profile(self, dtype: str, nodata=None, count: int = 1) -> dict:
        """rasterio profile for a tiled, compressed, BIGTIFF layer on this grid."""
        return {
            "driver": "GTiff", "dtype": dtype, "count": count, "crs": self.crs,
            "transform": self.transform, "width": self.cols, "height": self.rows,
            "nodata": nodata, "tiled": True, "blockxsize": 512, "blockysize": 512,
            "compress": "DEFLATE", "predictor": 2 if dtype not in ("uint8", "int8") else 1,
            "BIGTIFF": "YES", "zlevel": 6,
        }

    def windows(self, size: int = 2048) -> list[Window]:
        """Non-overlapping processing windows covering the grid."""
        out = []
        for row in range(0, self.rows, size):
            for col in range(0, self.cols, size):
                out.append(Window(col, row, min(size, self.cols - col), min(size, self.rows - row)))
        return out

    def window_with_halo(self, window: Window, halo: int) -> tuple[Window, tuple[int, int, int, int]]:
        """Expand a window by `halo` cells (clipped to the grid).

        Returns the expanded window and the (row_off, col_off, rows, cols) slice that recovers the
        original window inside the expanded array.
        """
        r0 = max(0, int(window.row_off) - halo)
        c0 = max(0, int(window.col_off) - halo)
        r1 = min(self.rows, int(window.row_off + window.height) + halo)
        c1 = min(self.cols, int(window.col_off + window.width) + halo)
        big = Window(c0, r0, c1 - c0, r1 - r0)
        inner = (int(window.row_off) - r0, int(window.col_off) - c0, int(window.height), int(window.width))
        return big, inner

    def window_bounds(self, window: Window) -> tuple[float, float, float, float]:
        return rasterio.windows.bounds(window, self.transform)

    def window_transform(self, window: Window) -> Affine:
        return rasterio.windows.transform(window, self.transform)

    def xy_to_rc(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map grid coordinates to (row, col) integer indices (may fall outside the grid)."""
        col = np.floor((np.asarray(x) - self.x0) / self.res).astype(np.int64)
        row = np.floor((self.y0 - np.asarray(y)) / self.res).astype(np.int64)
        return row, col

    def inside(self, row: np.ndarray, col: np.ndarray) -> np.ndarray:
        return (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)

    def coarsen(self, factor: int) -> Grid:
        return Grid(self.crs_wkt, self.x0, self.y0, self.res * factor,
                    math.ceil(self.rows / factor), math.ceil(self.cols / factor))


def analysis_grid(res: float = 90.0) -> Grid:
    """The 90 m CONUS grid aligned to the NLCD origin (53,334 x 35,000 cells at 90 m)."""
    factor = res / NLCD_RES
    if abs(factor - round(factor)) > 1e-9:
        raise ValueError("resolution must be a multiple of 30 m")
    factor = round(factor)
    return Grid(NLCD_WKT, NLCD_ORIGIN[0], NLCD_ORIGIN[1], res,
                math.ceil(NLCD_SHAPE[0] / factor), math.ceil(NLCD_SHAPE[1] / factor))


def create_layer(path: Path, grid: Grid, dtype: str, nodata=None, fill=None) -> Path:
    """Create an empty layer file on the grid (filled with `fill`, default nodata or 0)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    value = fill if fill is not None else (nodata if nodata is not None else 0)
    with rasterio.open(path, "w", **grid.profile(dtype, nodata)) as dst:
        for window in grid.windows(4096):
            dst.write(np.full((int(window.height), int(window.width)), value, dtype=dtype), 1, window=window)
    return path

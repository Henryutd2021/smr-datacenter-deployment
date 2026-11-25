"""Geometry helpers shared by the derived-table builders: Albers projection of the siting grid, nearest-neighbour
queries on projected coordinates, point sampling of the 90 m siting layers and scenario status rasters.

Everything works in the NLCD Albers metres of the siting grid, so distances are equal-area-plane distances
(within ~0.5 % of great-circle distances over CONUS), and patch ``x``/``y`` columns can be used directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from smr_dc_learning.siting.grid import NLCD_WKT, analysis_grid

DIST_NODATA = 65535
STATE_ABB = {1: "AL", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA", 16: "ID", 17: "IL", 18: "IN",
             19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT",
             31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA",
             44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY"}

_TO_ALBERS = Transformer.from_crs("EPSG:4326", NLCD_WKT, always_xy=True)
_TO_WGS84 = Transformer.from_crs(NLCD_WKT, "EPSG:4326", always_xy=True)


def to_albers(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    x, y = _TO_ALBERS.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(x), np.asarray(y)


def to_wgs84(x, y) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = _TO_WGS84.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.asarray(lon), np.asarray(lat)


def nearest(points_xy: np.ndarray, targets_xy: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Distances (m) and target indices of the k nearest targets for every point (cKDTree)."""
    if len(targets_xy) == 0:
        n = len(points_xy)
        return np.full((n, k), np.inf), np.full((n, k), -1)
    tree = cKDTree(targets_xy)
    d, i = tree.query(points_xy, k=k)
    if k == 1:
        d, i = d[:, None], i[:, None]
    return d, i


def within_radius(points_xy: np.ndarray, targets_xy: np.ndarray, radius_m: float) -> list[np.ndarray]:
    """Indices of targets within ``radius_m`` of every point."""
    if len(targets_xy) == 0:
        return [np.array([], dtype=int) for _ in range(len(points_xy))]
    tree = cKDTree(targets_xy)
    return [np.asarray(ix, dtype=int) for ix in tree.query_ball_point(points_xy, r=radius_m)]


def pair_distances_km(a_xy: np.ndarray, b_xy: np.ndarray) -> np.ndarray:
    """Dense |A| x |B| distance matrix in km (fine for ~1e3 x 1e2)."""
    d = np.sqrt(((a_xy[:, None, :] - b_xy[None, :, :]) ** 2).sum(axis=2))
    return d / 1000.0


def sample_layers(siting_dir: Path, layers: list[str], x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Sample siting layers at projected points; distance layers are decoded from metres/10 to metres, nodata -> NaN."""
    import rasterio

    out = {}
    coords = list(zip(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))
    for lay in layers:
        path = Path(siting_dir) / "layers" / f"{lay}.tif"
        if not path.exists():
            out[lay] = np.full(len(coords), np.nan)
            continue
        with rasterio.open(path) as src:
            vals = np.array([v[0] for v in src.sample(coords)], dtype=float)
            nodata = src.nodata
        if lay.startswith("dist_"):
            vals = np.where(vals >= DIST_NODATA, np.nan, vals * 10.0)   # uint16 metres/10 (siting/config/grid.yaml)
        elif nodata is not None:
            vals = np.where(vals == nodata, np.nan, vals)
        out[lay] = vals
    return pd.DataFrame(out)


def sample_status(siting_dir: Path, scenarios: list[str], x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Availability (status == 0) of every scenario at projected points; missing rasters give NaN."""
    import rasterio

    out = {}
    coords = list(zip(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))
    for s in scenarios:
        path = Path(siting_dir) / "scenarios" / f"status_{s}.tif"
        if not path.exists():
            out[s] = np.full(len(coords), np.nan)
            continue
        with rasterio.open(path) as src:
            vals = np.array([v[0] for v in src.sample(coords)], dtype=float)
        out[s] = np.where(vals == 0, 1.0, np.where(vals == 2, np.nan, 0.0))
    return pd.DataFrame(out)


def grid_rowcol(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = analysis_grid()
    return g.xy_to_rc(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


def lattice_key(x: np.ndarray, y: np.ndarray, cell_km: float) -> np.ndarray:
    """Integer key of the ``cell_km`` lattice cell that holds every point (used for spatial de-duplication)."""
    size = cell_km * 1000.0
    cx = np.floor(np.asarray(x, dtype=float) / size).astype(np.int64)
    cy = np.floor(np.asarray(y, dtype=float) / size).astype(np.int64)
    return cx * 1_000_003 + cy

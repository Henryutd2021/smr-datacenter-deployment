"""Tiled Euclidean distance-to-feature rasters (uint16, metres / 10, saturating)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from .grid import Grid

DIST_SCALE = 10.0  # stored value = metres / 10
DIST_NODATA = 65535


def encode_distance(metres: np.ndarray, max_m: float) -> np.ndarray:
    v = np.minimum(metres, max_m) / DIST_SCALE
    return np.minimum(np.round(v), DIST_NODATA - 1).astype(np.uint16)


def decode_distance(values: np.ndarray) -> np.ndarray:
    out = values.astype(np.float32) * DIST_SCALE
    out[values == DIST_NODATA] = np.nan
    return out


def _window_distance(args):
    mask_path, window, big, inner, res, max_m = args
    with rasterio.open(mask_path) as src:
        m = src.read(1, window=big) > 0
    if not m.any():
        d = np.full((inner[2], inner[3]), max_m, dtype=np.float32)
    else:
        d = ndimage.distance_transform_edt(~m, sampling=res).astype(np.float32)
        d = d[inner[0]:inner[0] + inner[2], inner[1]:inner[1] + inner[3]]
    return window, encode_distance(d, max_m)


def distance_layer(mask_path: Path, out_path: Path, grid: Grid, max_m: float = 50_000.0,
                   workers: int = 32, window_size: int = 2048) -> Path:
    """Distance from every cell to the nearest cell where mask > 0, capped at max_m."""
    halo = int(np.ceil(max_m / grid.res)) + 1
    jobs = []
    for w in grid.windows(window_size):
        big, inner = grid.window_with_halo(w, halo)
        jobs.append((str(mask_path), w, big, inner, grid.res, float(max_m)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **grid.profile("uint16", DIST_NODATA)) as dst, \
            ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_window_distance, j) for j in jobs]):
            window, arr = fut.result()
            dst.write(arr, 1, window=window)
    return out_path

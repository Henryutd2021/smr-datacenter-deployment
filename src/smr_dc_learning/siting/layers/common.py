"""Shared helper: rasterise a feature set to a mask layer and derive its distance layer."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..distance import distance_layer
from ..grid import Grid
from ..vectors import points_to_mask, rasterize_mask, write_array
from . import LayerInfo, load_manifest


def _recorded_cap_m(out_dir: Path, name: str) -> int | None:
    """Distance cap recorded for an existing dist layer in layers_manifest.json."""
    units = load_manifest(out_dir).get(f"dist_{name}", {}).get("units", "")
    found = re.search(r"cap (\d+) m", units)
    return int(found.group(1)) if found else None


def mask_and_distance(name: str, grid: Grid, out_dir: Path, *, geoms=None, x=None, y=None, max_m: float,
                      workers: int, description: str, sources: list[str], stats: dict | None = None,
                      all_touched: bool = True, reuse: bool = True) -> list[LayerInfo]:
    """Write ``mask_<name>`` from the given features and its capped distance layer ``dist_<name>``.

    The mask is always rebuilt from the features passed in. With ``reuse`` the (expensive) distance
    layer is kept only when the rebuilt mask equals the mask on disk cell for cell and the recorded
    distance cap equals ``max_m``; any change of the input features or of the builder therefore
    rebuilds both files instead of silently keeping a layer made from other inputs.
    """
    mpath, dpath = out_dir / f"mask_{name}.tif", out_dir / f"dist_{name}.tif"
    if geoms is not None:
        mask = rasterize_mask(list(geoms), grid, all_touched=all_touched)
        n_feat = len(geoms)
    else:
        mask = points_to_mask(np.asarray(x, float), np.asarray(y, float), grid)
        n_feat = len(x)
    n = int(mask.sum())
    unchanged = False
    if reuse and mpath.exists() and dpath.exists() and _recorded_cap_m(out_dir, name) == int(max_m):
        import rasterio

        with rasterio.open(mpath) as src:
            unchanged = src.shape == mask.shape and bool(np.array_equal(src.read(1), mask))
    if not unchanged:
        write_array(mpath, mask, grid)
    del mask
    if not unchanged:
        distance_layer(mpath, dpath, grid, max_m=max_m, workers=workers)
    st = {"cells": n, "features": n_feat, "distance_reused_unchanged_mask": unchanged, **(stats or {})}
    return [
        LayerInfo(f"mask_{name}", str(mpath), "uint8", "0/1", None, sources, f"Cells touched by {description}", stats=st),
        LayerInfo(f"dist_{name}", str(dpath), "uint16", f"m/10 (cap {int(max_m)} m)", 65535,
                  sources, f"Distance to nearest cell of {description}"),
    ]

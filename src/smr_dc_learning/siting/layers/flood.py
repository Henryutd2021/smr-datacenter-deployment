"""FEMA NFHL: SFHA fraction from 9 m server-rendered tiles, NFHL availability, NID dam proximity."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from ..grid import Grid
from ..vectors import write_array
from . import LayerInfo
from .common import mask_and_distance


def classify_png(path: Path) -> np.ndarray:
    """Decode a paletted PNG rendered with red = SFHA 'T', blue = 'F' into 1 / 0 / 255 (no polygon)."""
    with rasterio.open(path) as s:
        idx = s.read(1)
        cmap = s.colormap(1)
    lut = np.full(256, 255, dtype=np.uint8)
    for k, (red, _green, blue, alpha) in cmap.items():
        if alpha == 0:
            continue
        lut[k] = 1 if red > blue else 0  # red-ish -> SFHA, blue-ish -> mapped non-SFHA (antialias blends split by dominance)
    return lut[idx]


def _tile_fraction(args):
    path, block = args[0], args[1]
    c = classify_png(Path(path))
    px = c.shape[0]
    n = px // block
    v = c.reshape(n, block, n, block)
    mapped = (v != 255).sum(axis=(1, 3))
    sfha = (v == 1).sum(axis=(1, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(mapped > 0, np.round(100.0 * sfha / np.maximum(mapped, 1)), 255).astype(np.uint8)
    covered = (mapped > 0).astype(np.uint8)
    return path, frac, covered


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    fema = raw_root / "fema_nfhl"
    # dams first (independent of the tile fetch)
    dams = gpd.read_file(raw_root / "nid/nid_nation.gpkg", columns=["nidId", "name", "publicHazardId", "nidHeight", "nidStorage", "latitude", "longitude"])
    dams = dams.to_crs(grid.crs)
    dams["nidStorage"] = pd.to_numeric(dams.nidStorage, errors="coerce")
    haz = dams[dams.publicHazardId.astype(str).str.upper().isin(["H", "HIGH", "S", "SIGNIFICANT"])]
    infos += mask_and_distance("dam_high_sig", grid, out_dir, x=haz.geometry.x, y=haz.geometry.y, max_m=100_000, workers=workers,
                               description="National Inventory of Dams: high- or significant-hazard-potential dams", sources=["usace_nid"],
                               stats={"all_dams": len(dams)})
    big = dams[dams.nidStorage.fillna(0) >= 50_000]  # acre-feet
    infos += mask_and_distance("dam_ge50kaf", grid, out_dir, x=big.geometry.x, y=big.geometry.y, max_m=100_000, workers=workers,
                               description="NID dams with >= 50,000 acre-feet NID storage", sources=["usace_nid"])
    # SFHA tiles (405 x 405 cells per tile; 9 m px, block 10)
    index_path = fema / "sfha_tiles_index.json"
    frac = np.full(grid.shape, 255, dtype=np.uint8)
    status = np.full(grid.shape, 255, dtype=np.uint8)  # 255 = tile not fetched
    n_tiles = 0
    if index_path.exists():
        index = json.loads(index_path.read_text())
        jobs = []
        for key in index:
            j, i = (int(v) for v in key.split("_"))
            p = fema / "sfha_9m" / f"sfha_{j:03d}_{i:03d}.png"
            if p.exists():
                jobs.append((str(p), 10, j, i))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_tile_fraction, (p, b)): (j, i) for p, b, j, i in jobs}
            for fut in as_completed(futs):
                j, i = futs[fut]
                _, f, cov = fut.result()
                n = f.shape[0]
                r0, c0 = j * n, i * n
                rs, cs = slice(r0, min(r0 + n, grid.rows)), slice(c0, min(c0 + n, grid.cols))
                frac[rs, cs] = f[: rs.stop - r0, : cs.stop - c0]
                status[rs, cs] = cov[: rs.stop - r0, : cs.stop - c0]
                n_tiles += 1
    write_array(out_dir / "frac_sfha.tif", frac, grid, nodata=255)
    write_array(out_dir / "sfha_status.tif", status, grid, nodata=None)
    fetched = int((status != 255).sum())
    covered = int((status == 1).sum())
    infos.append(LayerInfo("frac_sfha", f"{out_dir}/frac_sfha.tif", "uint8", "percent of mapped 9 m pixels", 255, ["fema_nfhl"],
                           "Share of the cell inside FEMA Special Flood Hazard Areas (NFHL layer 28, SFHA_TF = T); 255 where no NFHL polygon or tile not fetched",
                           stats={"tiles_assembled": n_tiles, "cells_with_nfhl_polygons": covered, "cells_in_fetched_tiles": fetched}))
    infos.append(LayerInfo("sfha_status", f"{out_dir}/sfha_status.tif", "uint8", "code", None, ["fema_nfhl"],
                           "0 = fetched, no NFHL flood-zone polygon at the cell (unmapped or outside study area); 1 = NFHL polygon present; 255 = tile not fetched",
                           codes={"0": "no NFHL polygon", "1": "NFHL polygon present", "255": "not fetched"}))
    return infos

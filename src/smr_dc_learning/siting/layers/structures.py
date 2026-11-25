"""Existing buildings from ORNL/FEMA USA Structures (state geodatabases) -> residential / any-structure masks and distances.

Every structure is placed in the 90 m cell of its centroid (LONGITUDE/LATITUDE fields); buildings larger than
LARGE_M2 are additionally rasterised from their footprint polygon so warehouses and plants cover every cell
they touch. Residential = OCC_CLS "Residential" (single/multi-family, manufactured homes); "any" = every
occupancy class including Unclassified, Agriculture, Industrial and Commercial.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyogrio
from affine import Affine
from pyproj import Transformer
from rasterio import features

from ..distance import distance_layer
from ..grid import Grid
from ..vectors import write_array
from . import LayerInfo

RESIDENTIAL = "Residential"
LARGE_M2 = 4000.0  # about half a 90 m cell


def cells_from_frame(grid: Grid, occ_cls: np.ndarray, lon: np.ndarray, lat: np.ndarray, large_geoms=None,
                     large_res: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Flat cell indices (unique, int64) holding any structure and residential structures."""
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x, y = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
    row, col = grid.xy_to_rc(x, y)
    ok = grid.inside(row, col) & np.isfinite(x) & np.isfinite(y)
    flat = row[ok] * grid.cols + col[ok]
    res = (np.asarray(occ_cls) == RESIDENTIAL)[ok]
    any_idx, res_idx = [flat], [flat[res]]
    if large_geoms is not None and len(large_geoms):
        b = np.array([g.bounds for g in large_geoms])
        c0 = max(0, math.floor((b[:, 0].min() - grid.x0) / grid.res))
        c1 = min(grid.cols, math.ceil((b[:, 2].max() - grid.x0) / grid.res))
        r0 = max(0, math.floor((grid.y0 - b[:, 3].max()) / grid.res))
        r1 = min(grid.rows, math.ceil((grid.y0 - b[:, 1].min()) / grid.res))
        if r1 > r0 and c1 > c0:
            transform = grid.transform * Affine.translation(c0, r0)
            for sel, bucket in [(np.ones(len(large_geoms), bool), any_idx), (np.asarray(large_res, bool), res_idx)]:
                geoms = [g for g, s in zip(large_geoms, sel, strict=False) if s]
                if not geoms:
                    continue
                m = features.rasterize(((g, 1) for g in geoms), out_shape=(r1 - r0, c1 - c0), transform=transform,
                                       fill=0, all_touched=True, dtype=np.uint8)
                rr, cc = np.nonzero(m)
                bucket.append((rr + r0).astype(np.int64) * grid.cols + (cc + c0))
    return np.unique(np.concatenate(any_idx)), np.unique(np.concatenate(res_idx))


def gdb_in_zip(zip_path: str) -> str:
    """Path of the file geodatabase inside a deliverable zip (2023 deliverables nest it under a folder)."""
    import zipfile

    for name in zipfile.ZipFile(zip_path).namelist():
        parts = name.split("/")
        for i, part in enumerate(parts):
            if part.endswith(".gdb"):
                return "/".join(parts[: i + 1])
    raise FileNotFoundError(f"no .gdb inside {zip_path}")


def _state(args):
    zip_path, gdb_layer, grid_dict = args
    grid = Grid(**grid_dict)
    # Extract first: OpenFileGDB seeks inside the .gdbtable, and random access through /vsizip on the 1-3 GB 2023
    # deliverables takes hours (Colorado > 10 min for the attribute table alone; 2 s once extracted).
    import shutil
    import tempfile
    import zipfile

    inner = gdb_in_zip(zip_path)
    tmp = tempfile.mkdtemp(prefix=f"{gdb_layer}_", dir=str(Path(zip_path).parent / "_extract_tmp"))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp, members=[n for n in zf.namelist() if n.startswith(inner)])
        gdb = f"{tmp}/{inner}"
        attrs = pyogrio.read_dataframe(gdb, columns=["OCC_CLS", "LONGITUDE", "LATITUDE"], read_geometry=False)
        # OGR SQL: the `where` argument is silently ignored on OpenFileGDB layers
        large = pyogrio.read_dataframe(gdb, sql=f"SELECT OCC_CLS FROM {gdb_layer} WHERE SQMETERS > {LARGE_M2}").to_crs(grid.crs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    any_idx, res_idx = cells_from_frame(grid, attrs.OCC_CLS.to_numpy(), attrs.LONGITUDE.to_numpy(), attrs.LATITUDE.to_numpy(),
                                        list(large.geometry), (large.OCC_CLS == RESIDENTIAL).to_numpy())
    counts = attrs.OCC_CLS.value_counts().to_dict()
    return any_idx, res_idx, {"structures": int(len(attrs)), "large_polygons": int(len(large)), "occ_cls": counts}


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 8) -> list[LayerInfo]:
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    jobs = []
    for z in sorted((raw_root / "usa_structures").glob("Deliverable*.zip")):
        st = z.stem[-2:]
        jobs.append((str(z), f"{st}_Structures", grid_dict, st))
    (raw_root / "usa_structures/_extract_tmp").mkdir(exist_ok=True)
    any_mask = np.zeros(grid.rows * grid.cols, dtype=np.uint8)
    res_mask = np.zeros(grid.rows * grid.cols, dtype=np.uint8)
    stats = {"states": [], "structures": 0, "large_polygons": 0, "occ_cls": {}}
    with ProcessPoolExecutor(max_workers=min(workers, 12)) as pool:
        futs = {pool.submit(_state, j[:3]): j[3] for j in jobs}
        for fut in as_completed(futs):
            st = futs[fut]
            any_idx, res_idx, s = fut.result()
            any_mask[any_idx] = 1
            res_mask[res_idx] = 1
            stats["states"].append(st)
            stats["structures"] += s["structures"]
            stats["large_polygons"] += s["large_polygons"]
            for k, v in s["occ_cls"].items():
                stats["occ_cls"][k] = stats["occ_cls"].get(k, 0) + int(v)
            print(f"structures {st} done ({len(stats['states'])}/{len(jobs)}): {s['structures']:,}", flush=True)
    stats["states"] = sorted(stats["states"])
    infos = []
    for name, arr, desc in [("structure_res", res_mask, "USA Structures residential buildings (OCC_CLS Residential)"),
                            ("structure_any", any_mask, "USA Structures buildings of any occupancy class")]:
        arr = arr.reshape(grid.shape)
        mpath = write_array(out_dir / f"mask_{name}.tif", arr, grid)
        n = int(arr.sum())
        del arr
        distance_layer(mpath, out_dir / f"dist_{name}.tif", grid, max_m=20_000, workers=workers)
        infos += [LayerInfo(f"mask_{name}", str(mpath), "uint8", "0/1", None, ["usa_structures"],
                            f"Cells holding the centroid of, or touched by the footprint (> {LARGE_M2:.0f} m2) of, {desc}",
                            stats={"cells": n, **stats}),
                  LayerInfo(f"dist_{name}", f"{out_dir}/dist_{name}.tif", "uint16", "m/10 (cap 20000 m)", 65535, ["usa_structures"],
                            f"Distance to the nearest cell with {desc}")]
    return infos

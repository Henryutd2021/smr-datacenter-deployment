"""Contiguous available-land patches per scenario: labelling, area, compact core area, attributes, feasibility.

Steps (all on the 90 m grid):
1. label 8-connected components of status == 0 (available) over the whole grid (scipy.ndimage.label);
2. per label: cell count; compact core = cells surviving a morphological opening with a k x k square
   (k = ceil(sqrt(footprint) / 90 m)) for every footprint side needed by the archetypes, computed in
   windows with a halo; interior point = cell with the largest distance to non-available cells (ties: smallest row, then column);
3. sample attribute layers at the interior point; evaluate archetype feasibility
   (core_area >= footprint) for each footprint scenario; export Parquet (+ GeoPackage polygons for
   patches above a size threshold).
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio import features
from scipy import ndimage

from . import compute
from .distance import DIST_NODATA, DIST_SCALE
from .grid import Grid

ATTR_LAYERS = ["state_fips", "county_fips", "nlcd_class", "frac_developed", "frac_forest", "frac_agriculture", "frac_open",
               "frac_wetland", "frac_gap3", "frac_federal", "slope_mean_pct", "slope_max_pct", "elev_m", "pga_2in50_bc_cg",
               "pop_r1000", "pop_r2000", "pop_r5000", "pop_r10000", "pop_r16093", "pop_r32187",
               "dist_ua_ge25k", "dist_ua_any", "dist_developed_lmh", "dist_river_major", "dist_river_q1000cfs", "dist_river_q10000cfs",
               "dist_lake_ge1km2", "dist_coast", "dist_tx_any", "dist_tx_ge230kv", "dist_road_primary", "dist_rail",
               "dist_airport_long", "dist_haz_facility", "dist_plant_coal_retired", "dist_plant_coal_operating", "dist_plant_nuclear",
               "dist_datacenter", "dist_qfault_active", "dist_dam_high_sig", "frac_sfha", "sfha_status", "state_gate", "mask_tribal"]


def footprint_kernels(archetypes: dict, res: float) -> dict[int, float]:
    """Map kernel side (cells) -> the largest footprint (ha) it certifies, for all archetype footprints."""
    ks = {}
    for a in archetypes.values():
        for ha in a["footprint_ha"].values():
            k = max(1, math.ceil(math.sqrt(ha * 1e4) / res))
            ks[k] = max(ks.get(k, 0.0), ha)
    return dict(sorted(ks.items()))


def label_available(status_path: Path, labels_path: Path, grid: Grid) -> int:
    with rasterio.open(status_path) as src:
        avail = src.read(1) == 0
    structure = np.ones((3, 3), dtype=bool)
    labels, n = ndimage.label(avail, structure=structure)
    del avail
    labels = labels.astype(np.int32)
    with rasterio.open(labels_path, "w", **grid.profile("int32", 0)) as dst:
        for w in grid.windows(4096):
            r0, c0 = int(w.row_off), int(w.col_off)
            dst.write(labels[r0:r0 + int(w.height), c0:c0 + int(w.width)], 1, window=w)
    sizes = np.bincount(labels.ravel())
    np.save(labels_path.with_suffix(".sizes.npy"), sizes)
    return n


def _window_cores(args):
    labels_path, window, big, inner, ks, res, worker_index = args
    compute.pin_device(worker_index)
    with rasterio.open(labels_path) as src:
        lab = src.read(1, window=big)
    avail = lab > 0
    r0, c0, h, w = inner
    lab_in = lab[r0:r0 + h, c0:c0 + w]
    out_core = {}
    for k in ks:
        core = avail if k == 1 else compute.opening_square(avail, k)
        core_in = core[r0:r0 + h, c0:c0 + w] & (lab_in > 0)
        labs, counts = np.unique(lab_in[core_in], return_counts=True)  # sparse: only labels present in this window
        out_core[k] = (labs.astype(np.int64), counts.astype(np.int64))
    # OR-SAGE style aggregation: share of available cells in aligned 5 x 5 blocks (20.25 ha ~ 50 acres) >= 90 %
    agg = _agg50(avail[r0:r0 + h, c0:c0 + w])
    # interior point: max distance to non-available (within the haloed window)
    dist = compute.edt(avail, sampling=res)[r0:r0 + h, c0:c0 + w]
    mask = lab_in > 0
    if mask.any():
        flat_lab = lab_in[mask]
        flat_d = dist[mask]
        rr, cc = np.nonzero(mask)
        # per label: largest distance; ties go to the smallest row, then the smallest column (see compute_cores)
        order = np.lexsort((cc, rr, -flat_d, flat_lab))
        sl, sd = flat_lab[order], flat_d[order]
        first = np.r_[0, np.nonzero(np.diff(sl))[0] + 1]
        best = pd.DataFrame({"label": sl[first], "edt_m": sd[first],
                             "row": rr[order][first] + int(window.row_off), "col": cc[order][first] + int(window.col_off)})
    else:
        best = pd.DataFrame(columns=["label", "edt_m", "row", "col"])
    return out_core, best, agg


AGG_BLOCK = 5       # 5 x 5 cells of 90 m = 450 m x 450 m = 20.25 ha ~ 50 acres (OR-SAGE SMR aggregation unit)
AGG_PASS = 0.90     # OR-SAGE: >= 90 % of the cells in the parcel must pass


def _agg50(avail_in: np.ndarray) -> tuple[int, int]:
    """(blocks passing, blocks total) for aligned AGG_BLOCK x AGG_BLOCK blocks fully inside this window (window offsets are
    multiples of 2048, hence of 5 only when 2048 % 5 == 0 — so blocks are aligned to the window, i.e. to a 2048-cell lattice)."""
    h, w = avail_in.shape
    hh, ww = (h // AGG_BLOCK) * AGG_BLOCK, (w // AGG_BLOCK) * AGG_BLOCK
    if hh == 0 or ww == 0:
        return 0, 0
    share = avail_in[:hh, :ww].reshape(hh // AGG_BLOCK, AGG_BLOCK, ww // AGG_BLOCK, AGG_BLOCK).mean(axis=(1, 3))
    return int((share >= AGG_PASS).sum()), int(share.size)


def compute_cores(labels_path: Path, grid: Grid, ks: list[int], n_labels: int, workers: int = 32):
    halo = max(ks) + 2
    jobs = []
    for i, w in enumerate(grid.windows(2048)):
        big, inner = grid.window_with_halo(w, halo)
        jobs.append((str(labels_path), w, big, inner, ks, grid.res, i))
    cores = {k: np.zeros(n_labels + 1, dtype=np.int64) for k in ks}
    bests = []
    agg_pass, agg_total = 0, 0
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = [pool.submit(_window_cores, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            out_core, best, agg = fut.result()
            for k in ks:
                labs, counts = out_core[k]
                if labs.size:
                    np.add.at(cores[k], labs, counts)
            bests.append(best)
            agg_pass += agg[0]
            agg_total += agg[1]
            if i % 50 == 0:
                print(f"cores {i}/{len(jobs)}", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    best = pd.concat([b for b in bests if len(b)])
    # Windows finish in any order; the full sort key makes the interior point independent of that order.
    best = best.sort_values(["label", "edt_m", "row", "col"], ascending=[True, False, True, True]).drop_duplicates("label", keep="first")
    best = best.astype({"label": np.int64, "row": np.int64, "col": np.int64, "edt_m": np.float64})
    return cores, best, {"agg50acre_blocks_pass": agg_pass, "agg50acre_blocks_total": agg_total,
                         "agg50acre_pass_km2": agg_pass * AGG_BLOCK ** 2 * grid.cell_area_km2}


def sample_attributes(best: pd.DataFrame, manifest: dict, grid: Grid, layers: list[str] = ATTR_LAYERS) -> pd.DataFrame:
    """Sample layers at the interior points: one full read per layer, vectorised indexing (coarse layers by factor)."""
    best = best.dropna(subset=["row", "col"])
    out = best[["label"]].copy().reset_index(drop=True)
    rows, cols = best.row.to_numpy().astype(np.int64), best.col.to_numpy().astype(np.int64)
    for name in layers:
        if name not in manifest:
            continue
        info = manifest[name]
        with rasterio.open(info["path"]) as src:
            factor = round(src.transform.a / grid.res)
            arr = src.read(1)
        v = arr[rows // factor, cols // factor].astype(np.float64)
        nodata = info.get("nodata")
        if name.startswith("dist_"):
            v = np.where(arr[rows // factor, cols // factor] == DIST_NODATA, np.nan, v * DIST_SCALE)
        elif name.startswith("pga_"):
            v = np.where(v == 255, np.nan, v / 100.0)
        elif nodata is not None:
            v = np.where(v == nodata, np.nan, v)
        out[name] = v
        del arr
    return out


def build_patches(scenario: str, grid: Grid, layer_dir: Path, scen_dir: Path, out_dir: Path, archetypes_cfg: Path,
                  workers: int = 32, min_cells_table: int = 2, polygon_min_ha: float = 100.0, export_polygons_gpkg: bool = False) -> dict:
    from .layers import load_manifest

    manifest = load_manifest(layer_dir)
    arche = yaml.safe_load(archetypes_cfg.read_text())["archetypes"]
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = scen_dir / f"status_{scenario}.tif"
    labels_path = out_dir / f"labels_{scenario}.tif"
    sizes_path = labels_path.with_suffix(".sizes.npy")
    if labels_path.exists() and sizes_path.exists() and labels_path.stat().st_mtime > status_path.stat().st_mtime:
        sizes = np.load(sizes_path)
        n = len(sizes) - 1
        print(f"reusing {labels_path.name} ({n} patches)", flush=True)
    else:
        n = label_available(status_path, labels_path, grid)
        sizes = np.load(sizes_path)
    ks_map = footprint_kernels(arche, grid.res)
    ks = list(ks_map)
    cores, best, agg = compute_cores(labels_path, grid, ks, n, workers)
    a_ha = grid.cell_area_km2 * 100.0
    df = pd.DataFrame({"label": np.arange(1, n + 1), "cells": sizes[1:n + 1]})
    df["area_ha"] = df.cells * a_ha
    for k in ks:
        df[f"core_k{k}_ha"] = cores[k][1:n + 1] * a_ha
    df = df[df.cells >= min_cells_table]
    df = df.merge(best, on="label", how="left")
    attrs = sample_attributes(best[best.label.isin(df.label)], manifest, grid)
    df = df.merge(attrs, on="label", how="left")
    # interior point coordinates
    df["x"] = grid.x0 + (df.col + 0.5) * grid.res
    df["y"] = grid.y0 - (df.row + 0.5) * grid.res
    # archetype feasibility: core area for the kernel matching the footprint >= footprint
    feas_cols = []
    for aname, a in arche.items():
        for scen, ha in a["footprint_ha"].items():
            k = max(1, math.ceil(math.sqrt(ha * 1e4) / grid.res))
            col = f"feasible__{aname}__{scen}"
            df[col] = df[f"core_k{k}_ha"] >= ha
            feas_cols.append(col)
    df.to_parquet(out_dir / f"patches_{scenario}.parquet", index=False)
    print(f"{scenario}: table written ({len(df)} patches)", flush=True)
    summary = {"scenario": scenario, "patches": int(n), "patches_in_table": len(df), "kernels": {str(k): v for k, v in ks_map.items()},
               "available_km2": float(sizes[1:].sum() * grid.cell_area_km2), "polygons_exported": 0, **agg,
               "feasible_counts": {c: int(df[c].sum()) for c in feas_cols}}
    (out_dir / f"patches_summary_{scenario}.json").write_text(json.dumps(summary, indent=1))
    if export_polygons_gpkg:
        # optional: polygons of the larger patches (slow for the open scenarios; run separately with --polygons)
        big_labels = set(df.loc[df.area_ha >= polygon_min_ha, "label"].astype(int))
        summary["polygons_exported"] = export_polygons(labels_path, grid, big_labels, out_dir / f"patches_{scenario}_ge{int(polygon_min_ha)}ha.gpkg", df, workers=workers)
        (out_dir / f"patches_summary_{scenario}.json").write_text(json.dumps(summary, indent=1))
    return summary


def _window_shapes(args):
    labels_path, window, keep_path = args
    from shapely.geometry import shape

    keep_arr = np.load(keep_path)
    with rasterio.open(labels_path) as src:
        lab = src.read(1, window=window)
        tr = src.window_transform(window)
    m = keep_arr[np.clip(lab, 0, len(keep_arr) - 1)] & (lab > 0)
    if not m.any():
        return []
    return [(int(val), shape(geom).wkb) for geom, val in features.shapes(lab, mask=m, transform=tr, connectivity=8)]


def export_polygons(labels_path: Path, grid: Grid, keep: set, out_path: Path, table: pd.DataFrame, workers: int = 32) -> int:
    """Polygons of the kept patches: window-parallel shapes; only labels split across windows are unioned."""
    import geopandas as gpd
    from shapely import from_wkb, union_all

    if not keep:
        return 0
    keep_arr = np.zeros(int(max(keep)) + 1, dtype=bool)
    keep_arr[list(keep)] = True
    keep_path = out_path.with_suffix(".keep.npy")
    np.save(keep_path, keep_arr)
    parts: dict[int, list] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_window_shapes, (str(labels_path), w, str(keep_path))) for w in grid.windows(2048)]
        for i, fut in enumerate(as_completed(futs), 1):
            for lab, wkb in fut.result():
                parts.setdefault(lab, []).append(wkb)
            if i % 100 == 0:
                print(f"polygons {i}/{len(futs)}", flush=True)
    labels, geoms = [], []
    for lab, wkbs in parts.items():
        gs = from_wkb(wkbs)
        labels.append(lab)
        geoms.append(gs[0] if len(gs) == 1 else union_all(gs))
    gdf = gpd.GeoDataFrame({"label": labels}, geometry=geoms, crs=grid.crs)
    gdf["geometry"] = gdf.geometry.simplify(45.0)
    cols = [c for c in table.columns if c in ("label", "area_ha", "x", "y", "state_fips", "county_fips") or c.startswith("core_k") or c.startswith("feasible__")]
    gdf = gdf.merge(table[cols], on="label", how="left")
    gdf.to_file(out_path, driver="GPKG", engine="pyogrio")
    keep_path.unlink(missing_ok=True)
    return len(gdf)

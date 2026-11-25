"""USFWS National Wetlands Inventory (state geodatabases) -> wetland and deepwater fractions at 90 m."""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyogrio
from rasterio import features
from rasterio.transform import Affine

from ..grid import Grid
from ..vectors import write_array
from . import LayerInfo

DEEPWATER = {"Lake", "Riverine", "Estuarine and Marine Deepwater"}
FINE = 30.0


def _state(args):
    gdb, layer, grid_dict, factor = args
    grid = Grid(**grid_dict)
    gdf = pyogrio.read_dataframe(gdb, layer=layer, columns=["WETLAND_TYPE"])
    gdf = gdf.to_crs(grid.crs)
    b = gdf.total_bounds
    # snap the state bbox outward to whole 90 m cells
    c0 = max(0, math.floor((b[0] - grid.x0) / grid.res))
    c1 = min(grid.cols, math.ceil((b[2] - grid.x0) / grid.res))
    r0 = max(0, math.floor((grid.y0 - b[3]) / grid.res))
    r1 = min(grid.rows, math.ceil((grid.y0 - b[1]) / grid.res))
    h, w = r1 - r0, c1 - c0
    if h <= 0 or w <= 0:
        return None
    transform = Affine(FINE, 0, grid.x0 + c0 * grid.res, 0, -FINE, grid.y0 - r0 * grid.res)
    out = {}
    for name, sel in [("wet", ~gdf.WETLAND_TYPE.isin(DEEPWATER)), ("deep", gdf.WETLAND_TYPE.isin(DEEPWATER))]:
        geoms = gdf.loc[sel, "geometry"]
        if len(geoms) == 0:
            out[name] = np.zeros((h, w), dtype=np.uint8)
            continue
        fine = features.rasterize(((g, 1) for g in geoms), out_shape=(h * factor, w * factor), transform=transform,
                                  fill=0, all_touched=False, dtype=np.uint8)
        out[name] = np.round(100.0 * fine.reshape(h, factor, w, factor).sum(axis=(1, 3)) / factor ** 2).astype(np.uint8)
        del fine
    counts = gdf.WETLAND_TYPE.value_counts().to_dict()
    return (r0, c0), out, counts


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 6) -> list[LayerInfo]:
    factor = round(grid.res / FINE)
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    jobs = []
    for z in sorted((raw_root / "nwi").glob("*_geodatabase_wetlands.zip")):
        st = z.name[:2]
        gdb = f"/vsizip/{z}/{st}_geodatabase_wetlands.gdb"
        try:
            layers = [name for name, _ in pyogrio.list_layers(gdb) if name.endswith("_Wetlands")]
        except Exception:
            layers = []
        if layers:
            jobs.append((gdb, layers[0], grid_dict, factor, st))
    wet = np.full(grid.shape, 255, dtype=np.uint8)
    deep = np.full(grid.shape, 255, dtype=np.uint8)
    types, states_done = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_state, j[:4]): j[4] for j in jobs}
        for fut in as_completed(futs):
            st = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"NWI {st} failed: {exc}", flush=True)
                continue
            if res is None:
                continue
            (r0, c0), out, counts = res
            h, w = out["wet"].shape
            for arr, name in [(wet, "wet"), (deep, "deep")]:
                view = arr[r0:r0 + h, c0:c0 + w]
                cur = np.where(view == 255, 0, view)
                view[:] = np.maximum(cur, out[name])
            for k, v in counts.items():
                types[k] = types.get(k, 0) + int(v)
            states_done.append(st)
            print(f"NWI {st} done ({len(states_done)}/{len(jobs)})", flush=True)
    write_array(out_dir / "frac_nwi_wetland.tif", wet, grid, nodata=255)
    write_array(out_dir / "frac_nwi_deepwater.tif", deep, grid, nodata=255)
    st = {"states": sorted(states_done), "polygons_by_type": types}
    return [LayerInfo("frac_nwi_wetland", f"{out_dir}/frac_nwi_wetland.tif", "uint8", "percent", 255, ["usfws_nwi"],
                      "Share of the cell mapped as NWI wetland (all types except Lake, Riverine, Estuarine/Marine Deepwater); 255 = no NWI coverage processed", stats=st),
            LayerInfo("frac_nwi_deepwater", f"{out_dir}/frac_nwi_deepwater.tif", "uint8", "percent", 255, ["usfws_nwi"],
                      "Share of the cell mapped as NWI deepwater (Lake, Riverine, Estuarine and Marine Deepwater)", stats=st)]

"""USGS NSHM 2023 PGA (2 % in 50 yr, BC site class) and Quaternary fault proximity."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from ..distance import distance_layer
from ..grid import Grid
from ..vectors import rasterize_mask, rasterize_values, to_grid_crs, write_array
from . import LayerInfo

ACTIVE_AGES = {"historic", "latest Quaternary"}  # < ~15 ka; USGS Qfaults age classes
LATE_AGES = ACTIVE_AGES | {"late Quaternary", "Late Quaternary", "middle and late Quaternary"}
# Analyst standoff by total fault length (OR-SAGE: "the length of the fault line determines the standoff
# distance"; 10 CFR 100 App. A Table 1 gives the investigation zone by fault length, not a siting standoff).
# Values are screening assumptions; the fault-length classes follow Table 1 (1, 5, 10, 20, 40 miles).
STANDOFF_MI_BY_LENGTH_MI = [(1.0, 0.25), (5.0, 0.5), (10.0, 0.75), (20.0, 1.0), (40.0, 1.5), (1e9, 2.0)]  # (max length mi, standoff mi)
MILE = 1609.344


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    pga = gpd.read_file(raw_root / "nshm/pga/US_PGA_2Pct50Yrs_BC_poly.shp")
    pga = to_grid_crs(pga, grid)
    pga["low_cont"] = pd.to_numeric(pga.low_cont, errors="coerce")
    pga = pga[pga.low_cont >= 0]
    values = np.clip(np.round(pga.low_cont.to_numpy(float) * 100), 0, 254).astype(np.uint8)
    order = np.argsort(values)  # draw high hazard last so it wins where contours overlap
    arr = rasterize_values(pga.geometry.to_numpy()[order], values[order], grid, dtype=np.uint8, fill=255, all_touched=False)
    write_array(out_dir / "pga_2in50_bc_cg.tif", arr, grid, nodata=255)
    hist = np.bincount(arr.ravel(), minlength=256)
    del arr
    infos.append(LayerInfo("pga_2in50_bc_cg", f"{out_dir}/pga_2in50_bc_cg.tif", "uint8", "centi-g (0.01 g)", 255,
                           ["usgs_nshm_2023"], "Lower contour of the 2023 NSHM PGA with 2 % probability of exceedance in 50 years, BC site class (Vs30 760 m/s); 255 = outside contoured area",
                           stats={"cells_by_value": {str(i): int(hist[i]) for i in range(256) if hist[i]}}))
    q = gpd.read_file(raw_root / "qfaults/SHP/Qfaults_US_Database.shp", columns=["fault_id", "fault_name", "age", "slip_rate", "class"])
    q = to_grid_crs(q, grid)
    # capable-fault standoff: total trace length per fault_id (the shapefile's fault_leng field is not usable)
    cap = q[q.age.isin(ACTIVE_AGES)].copy()  # historic + latest Quaternary (< 15 ka) traces carry the standoff
    length_mi = cap.geometry.length.groupby(cap.fault_id).sum() / MILE
    cap["length_mi"] = cap.fault_id.map(length_mi)

    def standoff(l_mi):
        for max_len, so in STANDOFF_MI_BY_LENGTH_MI:
            if l_mi <= max_len:
                return so * MILE
        return STANDOFF_MI_BY_LENGTH_MI[-1][1] * MILE

    cap["standoff_m"] = cap.length_mi.map(standoff)
    buffers = [g.buffer(d, resolution=8) for g, d in zip(cap.geometry, cap.standoff_m, strict=False)]
    mask = rasterize_mask(buffers, grid, all_touched=False)
    write_array(out_dir / "mask_fault_standoff.tif", mask, grid)
    infos.append(LayerInfo("mask_fault_standoff", f"{out_dir}/mask_fault_standoff.tif", "uint8", "0/1", None, ["usgs_qfaults", "ornl_orsage"],
                           "Cells within the length-dependent analyst standoff (0.25-2 mi by total fault length) of a fault with historic or latest-Quaternary (< 15 ka) movement; OR-SAGE fault-proximity analogue (OR-SAGE 2012 fault-only exclusion was 0.6 % of CONUS with the 2012 Qfaults database)",
                           codes={"standoff_mi_by_max_length_mi": {str(a): b for a, b in STANDOFF_MI_BY_LENGTH_MI}},
                           stats={"cells": int(mask.sum()), "faults": int(cap.fault_id.nunique()), "length_mi_quantiles": {str(k): float(v) for k, v in length_mi.quantile([0.5, 0.9, 0.99]).items()}}))
    del mask, buffers
    for name, sel, desc, max_m in [
        ("qfault_active", q[q.age.isin(ACTIVE_AGES)], "USGS Quaternary faults with historic or latest-Quaternary (< 15 ka) movement", 100_000),
        ("qfault_late", q[q.age.isin(LATE_AGES)], "USGS Quaternary faults with movement < 130 ka (historic to middle-late Quaternary)", 100_000),
        ("qfault_any", q, "all USGS Quaternary fault and fold traces (incl. class B and undifferentiated)", 100_000),
    ]:
        mask = rasterize_mask(list(sel.geometry), grid, all_touched=True)
        mpath = write_array(out_dir / f"mask_{name}.tif", mask, grid)
        n = int(mask.sum())
        del mask
        distance_layer(mpath, out_dir / f"dist_{name}.tif", grid, max_m=max_m, workers=workers)
        infos.append(LayerInfo(f"dist_{name}", f"{out_dir}/dist_{name}.tif", "uint16", f"m/10 (cap {max_m} m)", 65535,
                               ["usgs_qfaults"], f"Distance to {desc}", stats={"cells": n, "traces": len(sel)}))
    return infos

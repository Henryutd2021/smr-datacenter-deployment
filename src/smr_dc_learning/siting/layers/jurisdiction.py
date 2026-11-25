"""State / county FIPS rasters and the CONUS land mask from TIGER 2024."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np

from ..grid import Grid
from ..vectors import rasterize_values, to_grid_crs, write_array
from . import LayerInfo

NON_CONUS = {"AK", "HI", "PR", "VI", "GU", "MP", "AS"}


def build(grid: Grid, tiger_dir: Path, out_dir: Path) -> list[LayerInfo]:
    states = gpd.read_file(f"zip://{tiger_dir}/tl_2024_us_state.zip")
    states = to_grid_crs(states[~states.STUSPS.isin(NON_CONUS)], grid)
    counties = gpd.read_file(f"zip://{tiger_dir}/tl_2024_us_county.zip")
    counties = to_grid_crs(counties[counties.STATEFP.isin(states.STATEFP)], grid)
    # TIGER polygons include coastal water within the legal boundary; NLCD water handles that later.
    state_arr = rasterize_values(states.geometry, states.STATEFP.astype(int), grid, dtype=np.uint8, fill=0)
    county_arr = rasterize_values(counties.geometry, counties.GEOID.astype(int), grid, dtype=np.uint16, fill=0)
    land = (state_arr > 0).astype(np.uint8)
    write_array(out_dir / "state_fips.tif", state_arr, grid, nodata=0)
    write_array(out_dir / "county_fips.tif", county_arr, grid, nodata=0)
    write_array(out_dir / "mask_conus.tif", land, grid, nodata=None)
    del county_arr
    state_names = dict(zip(states.STATEFP.astype(int).astype(str), states.STUSPS, strict=False))
    cells = {str(int(k)): int(v) for k, v in zip(*np.unique(state_arr, return_counts=True), strict=False) if k > 0}
    return [
        LayerInfo("state_fips", f"{out_dir}/state_fips.tif", "uint8", "FIPS", 0, ["tiger_2024"],
                  "State FIPS of the cell centre (TIGER 2024 legal boundary incl. territorial water)",
                  codes=state_names, stats={"cells_by_state": cells}),
        LayerInfo("county_fips", f"{out_dir}/county_fips.tif", "uint16", "FIPS", 0, ["tiger_2024"],
                  "County GEOID (state+county) of the cell centre"),
        LayerInfo("mask_conus", f"{out_dir}/mask_conus.tif", "uint8", "0/1", None, ["tiger_2024"],
                  "1 inside a CONUS state legal boundary (48 states + DC)",
                  stats={"cells": int(land.sum()), "area_km2": float(land.sum() * grid.cell_area_km2)}),
    ]

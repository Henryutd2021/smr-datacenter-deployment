"""Existing utility-scale wind turbines (USGS USWTDB points) and PV arrays (USGS USPVDB footprint polygons)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from ..grid import Grid
from ..vectors import to_grid_crs
from . import LayerInfo
from .common import mask_and_distance


def _geojson_in_zip(directory: Path) -> str:
    z = sorted(directory.glob("*.zip"))[0]
    import zipfile

    name = [n for n in zipfile.ZipFile(z).namelist() if n.endswith(".geojson")][0]
    return f"zip://{z}!{name}"


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    wt = to_grid_crs(gpd.read_file(_geojson_in_zip(raw_root / "uswtdb")), grid)
    infos += mask_and_distance("wind_turbine", grid, out_dir, x=wt.geometry.x.to_numpy(), y=wt.geometry.y.to_numpy(), max_m=50_000,
                               workers=workers, description="USGS USWTDB wind turbines (all projects, incl. decommissioned flags as listed)",
                               sources=["usgs_uswtdb"], reuse=False,
                               stats={"turbines": int(len(wt)), "capacity_mw": float(wt.t_cap.fillna(0).sum() / 1000.0),
                                      "median_total_height_m": float(wt.t_ttlh.median())})
    pv = to_grid_crs(gpd.read_file(_geojson_in_zip(raw_root / "uspvdb")), grid)
    infos += mask_and_distance("pv_array", grid, out_dir, geoms=pv.geometry, max_m=50_000, workers=workers,
                               description="USGS USPVDB ground-mounted utility-scale PV array footprints (>= 1 MW)",
                               sources=["usgs_uspvdb"], reuse=False,
                               stats={"arrays": int(len(pv)), "capacity_mw_ac": float(pv.p_cap_ac.fillna(0).sum()),
                                      "area_km2": float(pv.geometry.area.sum() / 1e6)})
    return infos

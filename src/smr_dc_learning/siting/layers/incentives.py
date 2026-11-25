"""IRA energy communities (NETL / IWG 2024 layers): coal-closure census tracts and MSA / non-MSA fossil-employment areas.

A qualifying location earns the 10 % energy-community bonus on the 48E investment credit. Informational layer for the
deployment model, not a siting constraint.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..arcgis import read_layer
from ..grid import Grid
from ..vectors import rasterize_mask, to_grid_crs, write_array
from . import LayerInfo


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    coal = to_grid_crs(read_layer(raw_root / "netl_ec_coal_closure"), grid)
    msa = to_grid_crs(read_layer(raw_root / "netl_ec_msa"), grid)
    msa = msa[msa.ec_qual_status.fillna("").str.lower() == "yes"]
    infos = []
    for name, geoms, desc, st in [
        ("ec_coal_closure", coal.geometry, "2024 coal-closure energy-community census tracts (closed mine or generator since 1999, and directly adjoining tracts)",
         {"tracts": int(len(coal)), "adjacent_to_closure": coal.adjacent_to_closure.value_counts().to_dict()}),
        ("energy_community", pd.concat([coal.geometry, msa.geometry], ignore_index=True),
         "2024 IRA energy communities: coal-closure tracts plus MSA / non-MSA areas meeting the fossil-employment and unemployment tests",
         {"tracts": int(len(coal)), "msa_nonmsa_areas": int(len(msa))}),
    ]:
        mask = rasterize_mask(list(geoms), grid, all_touched=False)
        write_array(out_dir / f"mask_{name}.tif", mask, grid)
        n = int(mask.sum())
        del mask
        infos.append(LayerInfo(f"mask_{name}", f"{out_dir}/mask_{name}.tif", "uint8", "0/1", None, ["netl_energy_communities_2024"],
                               f"Cells whose centre lies in {desc}", stats={"cells": n, **st}))
    return infos

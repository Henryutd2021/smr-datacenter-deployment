"""Population within radii (Census 2020 blocks) and distance to Census 2020 Urban Areas.

Blocks are the cached populated-block internal points (2026-09-08 pull, all states). Populations are
summed on a 450 m grid and convolved with disk kernels (FFT); layers are stored at 450 m and read
upsampled to 90 m. RG 4.7 screening density 500 persons/mi^2 = 193.05 /km^2.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from ..compute import fftconvolve_same
from ..distance import distance_layer
from ..grid import Grid
from ..vectors import points_to_sum, rasterize_mask, to_grid_crs, write_array
from . import LayerInfo

RADII_M = [1000, 1609, 2000, 3219, 5000, 6437, 8047, 10000, 16093, 32187]  # incl. 1, 2, 4, 5, 10, 20 mi
RING_MAX_MI = {"popdens_max_2mi": 3219, "popdens_max_4mi": 6437, "popdens_max_5mi": 8047, "popdens_max_10mi": 16093, "popdens_max_20mi": 32187}
SQMI_PER_M2 = 1.0 / 2_589_988.11
COARSE_FACTOR = 5  # 450 m


def disk_kernel(radius_m: float, res: float) -> np.ndarray:
    r = int(np.ceil(radius_m / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (((xx * res) ** 2 + (yy * res) ** 2) <= radius_m ** 2).astype(np.float64)


def load_blocks(raw_root: Path) -> pd.DataFrame:
    files = sorted((raw_root.parent / "smr_siting_2026-09-08/population").glob("blocks_*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["GEOID", "STATE", "POP100", "INTPTLAT", "INTPTLON"]) for f in files])
    return df[df.POP100 > 0]


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    coarse = grid.coarsen(COARSE_FACTOR)
    blocks = load_blocks(raw_root)
    tr = Transformer.from_crs("EPSG:4269", grid.crs, always_xy=True)
    x, y = tr.transform(blocks.INTPTLON.to_numpy(float), blocks.INTPTLAT.to_numpy(float))
    pop = points_to_sum(x, y, blocks.POP100.to_numpy(float), coarse)
    total_in_grid = float(pop.sum())
    write_array(out_dir / "pop_450m.tif", pop.astype(np.float32), coarse)
    infos.append(LayerInfo("pop_450m", f"{out_dir}/pop_450m.tif", "float32", "persons per 450 m cell", None,
                           ["census_2020_blocks"], "2020 resident population (block internal points) summed per cell",
                           scale_m=450, stats={"population_in_grid": total_in_grid, "blocks": len(blocks)}))
    dens_max = np.zeros(coarse.shape, dtype=np.float64)  # running max of ring densities (persons / mi2)
    for r in RADII_M:
        k = disk_kernel(r, coarse.res)
        s = fftconvolve_same(pop, k)
        s = np.clip(np.round(s), 0, 2 ** 32 - 1).astype(np.uint32)
        name = f"pop_r{r}"
        write_array(out_dir / f"{name}.tif", s, coarse)
        infos.append(LayerInfo(name, f"{out_dir}/{name}.tif", "uint32", "persons", None, ["census_2020_blocks"],
                               f"2020 resident population within {r} m of the cell centre (disk kernel on 450 m grid)",
                               scale_m=450, stats={"kernel_cells": int(k.sum()), "kernel_area_km2": float(k.sum() * coarse.cell_area_km2)}))
        # OR-SAGE / RG 4.7 ring test: density over the disk of radius r; keep the running maximum over all radii <= r
        dens = s.astype(np.float64) / (k.sum() * coarse.cell_area_km2 * 1e6 * SQMI_PER_M2)
        np.maximum(dens_max, dens, out=dens_max)
        for lname, rmax in RING_MAX_MI.items():
            if rmax == r:
                arr = np.clip(np.round(dens_max), 0, 65534).astype(np.uint16)
                write_array(out_dir / f"{lname}.tif", arr, coarse)
                infos.append(LayerInfo(lname, f"{out_dir}/{lname}.tif", "uint16", "persons per square mile", None,
                                       ["census_2020_blocks", "nrc_rg_4_7_rev4", "ornl_orsage"],
                                       f"Maximum over all evaluated radii <= {rmax} m of the cumulative population density (OR-SAGE ring method; RG 4.7 500 ppsm screen)",
                                       scale_m=450))
        print(f"population radius {r} done", flush=True)
    # Urban Areas 2020 with population from the Census UA list
    ua = gpd.read_file(f"zip://{raw_root}/tiger/tl_2024_us_uac20.zip")
    lst = pd.read_fwf(raw_root / "tiger/ua_list_all.txt", dtype={"UACE": str}, encoding="latin-1")
    lst.columns = [c.strip() for c in lst.columns]
    lst["POP"] = pd.to_numeric(lst["POP"], errors="coerce")
    lst["UACE"] = lst["UACE"].str.zfill(5)
    ua = ua.merge(lst[["UACE", "POP"]], left_on="UACE20", right_on="UACE", how="left")
    ua = to_grid_crs(ua, grid)
    for name, sel, desc, max_m in [
        ("ua_ge25k", ua[ua.POP >= 25000], "Census 2020 Urban Areas with population >= 25,000 (population-centre proxy, 10 CFR 100.3)", 200_000),
        ("ua_any", ua, "any Census 2020 Urban Area (>= 5,000 population or 2,000 housing units)", 100_000),
    ]:
        mask = rasterize_mask(list(sel.geometry), grid, all_touched=True)
        mpath = write_array(out_dir / f"mask_{name}.tif", mask, grid)
        n = int(mask.sum())
        del mask
        distance_layer(mpath, out_dir / f"dist_{name}.tif", grid, max_m=max_m, workers=workers)
        infos.append(LayerInfo(f"mask_{name}", f"{out_dir}/mask_{name}.tif", "uint8", "0/1", None, ["tiger_2024", "census_ua_list_2020"],
                               f"Cells inside {desc}", stats={"cells": n, "areas": len(sel)}))
        infos.append(LayerInfo(f"dist_{name}", f"{out_dir}/dist_{name}.tif", "uint16", f"m/10 (cap {max_m} m)", 65535,
                               ["tiger_2024", "census_ua_list_2020"], f"Distance to the edge of the nearest {desc}"))
    return infos

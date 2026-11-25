"""PAD-US 4.1 (30 m raster) fractions/majorities, plus military, tribal, critical-habitat and NRHP masks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

from ..arcgis import read_layer
from ..grid import Grid
from ..vectors import rasterize_mask, to_grid_crs, write_array
from . import LayerInfo
from .common import mask_and_distance

FINE = 30.0
# Designation types treated as "strict" protected designations (parks, wilderness, refuges, monuments,
# wild & scenic rivers, research natural areas, national lakeshore/seashore, marine protected areas).
STRICT_DES = {"NP", "WA", "NWR", "NM", "WSA", "WSR", "RNA", "NLS", "MPA", "NCA", "NSBV", "SW", "NT", "SP", "ACEC", "OCS", "SCA"}
MANG_CODES = {"UNK": 0, "FED": 1, "STAT": 2, "LOC": 3, "DIST": 4, "TRIB": 5, "NGO": 6, "PVT": 7, "JNT": 8}


def load_vat(img: Path):
    vat = gpd.read_file(str(img) + ".vat.dbf")
    n = int(vat.Value.max()) + 1
    gap = np.zeros(n, dtype=np.uint8)
    strict = np.zeros(n, dtype=np.uint8)
    mil = np.zeros(n, dtype=np.uint8)
    ease = np.zeros(n, dtype=np.uint8)
    trib = np.zeros(n, dtype=np.uint8)
    fed = np.zeros(n, dtype=np.uint8)
    nf = np.zeros(n, dtype=np.uint8)
    state_prot = np.zeros(n, dtype=np.uint8)
    mang = np.zeros(n, dtype=np.uint8)
    des_codes = {d: i + 1 for i, d in enumerate(sorted(vat.Des_Tp.unique()))}
    des = np.zeros(n, dtype=np.uint8)
    v = vat.Value.to_numpy(int)
    gap[v] = vat.GAP_Sts.astype(int).to_numpy()
    strict[v] = vat.Des_Tp.isin(STRICT_DES).to_numpy()
    mil[v] = ((vat.Mang_Name == "DOD") | (vat.Des_Tp == "MIL")).to_numpy()
    ease[v] = (vat.Des_Tp == "CONE").to_numpy()
    trib[v] = ((vat.Mang_Type == "TRIB") | (vat.Des_Tp == "TRIBL")).to_numpy()
    fed[v] = (vat.Mang_Type == "FED").to_numpy()
    nf[v] = vat.Des_Tp.isin(["NF", "NG", "IRA"]).to_numpy()
    state_prot[v] = ((vat.Mang_Type == "STAT") & vat.GAP_Sts.astype(int).isin([1, 2, 3])).to_numpy()
    mang[v] = vat.Mang_Type.map(MANG_CODES).fillna(0).astype(int).to_numpy()
    des[v] = vat.Des_Tp.map(des_codes).to_numpy()
    luts = {"gap": gap, "strict": strict, "mil": mil, "ease": ease, "trib": trib, "fed": fed, "mang": mang, "des": des, "nf": nf, "state_prot": state_prot}
    return luts, des_codes, dict(zip(vat.Des_Tp, vat.Des_TpDesc, strict=False))


def _window(args):
    img, luts, window, grid_dict, factor = args
    grid = Grid(**grid_dict)
    r0, c0, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
    fh, fw = h * factor, w * factor
    transform = Affine(FINE, 0, grid.x0 + c0 * grid.res, 0, -FINE, grid.y0 - r0 * grid.res)
    with rasterio.open(img) as src, WarpedVRT(src, crs=grid.crs, transform=transform, width=fw, height=fh,
                                              resampling=Resampling.nearest, nodata=0) as vrt:
        v = vrt.read(1)
    v = np.clip(v, 0, len(luts["gap"]) - 1)
    out = {}
    def frac(mask):
        return np.round(100.0 * mask.reshape(h, factor, w, factor).sum(axis=(1, 3)) / factor ** 2).astype(np.uint8)
    gap = luts["gap"][v]
    out["frac_padus_any"] = frac(v > 0)
    out["frac_gap12"] = frac((gap == 1) | (gap == 2))
    out["frac_gap3"] = frac(gap == 3)
    out["frac_padus_strict"] = frac(luts["strict"][v] > 0)
    out["frac_padus_military"] = frac(luts["mil"][v] > 0)
    out["frac_easement"] = frac(luts["ease"][v] > 0)
    out["frac_padus_tribal"] = frac(luts["trib"][v] > 0)
    out["frac_federal"] = frac(luts["fed"][v] > 0)
    out["frac_national_forest"] = frac(luts["nf"][v] > 0)
    out["frac_state_protected"] = frac(luts["state_prot"][v] > 0)
    # majority manager type / designation among protected 30 m cells (0 where none)
    for key, name, n_codes in [("mang", "padus_mang_major", 9), ("des", "padus_des_major", 256)]:
        codes = luts[key][v].astype(np.int64)
        codes[v == 0] = 0
        blocks = codes.reshape(h, factor, w, factor).transpose(0, 2, 1, 3).reshape(h * w, factor * factor)
        counts = np.zeros((h * w, n_codes), dtype=np.uint8)
        for k in range(factor * factor):
            np.add.at(counts, (np.arange(h * w), blocks[:, k]), 1)
        counts[:, 0] = 0
        maj = counts.argmax(axis=1)
        maj[counts.max(axis=1) == 0] = 0
        out[name] = maj.reshape(h, w).astype(np.uint8)
    return window, out


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    img = raw_root / "padus/raster/PADUS4_1_Raster_CONUS.img"
    luts, des_codes, des_desc = load_vat(img)
    factor = round(grid.res / FINE)
    names = ["frac_padus_any", "frac_gap12", "frac_gap3", "frac_padus_strict", "frac_padus_military", "frac_easement",
             "frac_padus_tribal", "frac_federal", "frac_national_forest", "frac_state_protected", "padus_mang_major", "padus_des_major"]
    dsts = {n: rasterio.open(out_dir / f"{n}.tif", "w", **grid.profile("uint8", None)) for n in names}
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_window, (str(img), luts, w, grid_dict, factor)) for w in grid.windows(2048)]
            for i, fut in enumerate(as_completed(futs), 1):
                window, out = fut.result()
                for n, arr in out.items():
                    dsts[n].write(arr, 1, window=window)
                if i % 50 == 0:
                    print(f"padus {i}/{len(futs)}", flush=True)
    finally:
        for d in dsts.values():
            d.close()
    src = ["usgs_padus_4_1"]
    desc = {"frac_padus_any": "any PAD-US 4.1 unit", "frac_gap12": "PAD-US GAP status 1 or 2 (managed for biodiversity)",
            "frac_gap3": "PAD-US GAP status 3 (multiple use)", "frac_padus_strict": f"strict designations {sorted(STRICT_DES)}",
            "frac_padus_military": "Department of Defense managed land or Military designation", "frac_easement": "conservation easements (Des_Tp CONE)",
            "frac_padus_tribal": "American Indian lands (Mang_Type TRIB or Des_Tp TRIBL)", "frac_federal": "federally managed land (Mang_Type FED)",
            "frac_national_forest": "National Forest / National Grassland / Inventoried Roadless Area (OR-SAGE and GRIDCERF treat USFS land as protected)",
            "frac_state_protected": "state-managed land with GAP status 1-3 (GRIDCERF 'U.S. State Protected Lands' analogue)"}
    for n, d in desc.items():
        infos.append(LayerInfo(n, f"{out_dir}/{n}.tif", "uint8", "percent", None, src, f"Share of the 90 m cell covered by {d} (PAD-US 4.1 30 m raster, nearest warp)"))
    infos.append(LayerInfo("padus_mang_major", f"{out_dir}/padus_mang_major.tif", "uint8", "code", None, src,
                           "Majority PAD-US manager type among protected 30 m cells (0 = none)", codes={str(v): k for k, v in MANG_CODES.items()}))
    infos.append(LayerInfo("padus_des_major", f"{out_dir}/padus_des_major.tif", "uint8", "code", None, src,
                           "Majority PAD-US designation type among protected 30 m cells (0 = none)",
                           codes={str(v): f"{k}: {des_desc.get(k, '')}" for k, v in des_codes.items()}))
    tiger = raw_root / "tiger"
    mil = to_grid_crs(gpd.read_file(f"zip://{tiger}/tl_2024_us_mil.zip"), grid)
    infos += mask_and_distance("military", grid, out_dir, geoms=mil.geometry, max_m=50_000, workers=workers,
                               description="TIGER 2024 military installations", sources=["tiger_2024"])
    aian = to_grid_crs(gpd.read_file(f"zip://{tiger}/tl_2024_us_aiannh.zip"), grid)
    aian = aian[aian.COMPTYP.isin(["R", "T"]) | aian.CLASSFP.isin(["D1", "D2", "D3", "D4", "D5", "D6", "D8", "D9", "E1", "F1", "F2"])]
    m = rasterize_mask(list(aian.geometry), grid)
    write_array(out_dir / "mask_tribal.tif", m, grid)
    infos.append(LayerInfo("mask_tribal", f"{out_dir}/mask_tribal.tif", "uint8", "0/1", None, ["tiger_2024"],
                           "TIGER 2024 American Indian reservations and off-reservation trust land (legal/statistical areas excluded)",
                           stats={"cells": int(m.sum()), "areas": len(aian)}))
    del m
    ch = to_grid_crs(gpd.read_file(raw_root / "crithab/crithab_all_layers/CRITHAB_POLY.shp", columns=["comname", "status"]), grid)
    m = rasterize_mask(list(ch.geometry), grid)
    write_array(out_dir / "mask_crithab.tif", m, grid)
    infos.append(LayerInfo("mask_crithab", f"{out_dir}/mask_crithab.tif", "uint8", "0/1", None, ["usfws_critical_habitat"],
                           "USFWS designated/proposed critical habitat polygons (final and proposed)", stats={"cells": int(m.sum()), "polygons": len(ch)}))
    del m
    nrhp = to_grid_crs(read_layer(raw_root / "nps_nrhp_polygons"), grid)
    geoms = list(nrhp.geometry)
    pts_dir = raw_root / "nps_nrhp_points"
    n_pts = 0
    if (pts_dir / "manifest.json").exists():
        pts = to_grid_crs(read_layer(pts_dir), grid)
        geoms += list(pts.geometry.buffer(100))
        n_pts = len(pts)
    m = rasterize_mask(geoms, grid)
    write_array(out_dir / "mask_nrhp.tif", m, grid)
    infos.append(LayerInfo("mask_nrhp", f"{out_dir}/mask_nrhp.tif", "uint8", "0/1", None, ["nps_nrhp"],
                           "National Register of Historic Places: listed polygons plus 100 m buffers of point listings",
                           stats={"cells": int(m.sum()), "polygons": len(nrhp), "points": n_pts}))
    return infos

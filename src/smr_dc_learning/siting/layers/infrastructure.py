"""Roads, rail, transmission, pipelines, airports, power plants and TRI facilities.

The data-center proximity layer is built by the ``datacenters`` step (layers/datacenters.py).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from ..arcgis import read_layer
from ..grid import Grid
from ..vectors import to_grid_crs
from . import LayerInfo
from .common import mask_and_distance

COAL_TECH = ("Conventional Steam Coal", "Coal Integrated Gasification Combined Cycle")


def _xy(grid: Grid, lon, lat, crs="EPSG:4326"):
    tr = Transformer.from_crs(crs, grid.crs, always_xy=True)
    return tr.transform(np.asarray(lon, float), np.asarray(lat, float))


def eia860_plants(raw_root: Path) -> pd.DataFrame:
    """One row per plant with operating / retired capacity by fuel class (EIA-860 2024)."""
    x = raw_root / "eia860/xlsx"
    plants = pd.read_excel(x / "2___Plant_Y2024.xlsx", header=1,
                           usecols=["Plant Code", "Plant Name", "State", "County", "Latitude", "Longitude",
                                    "Balancing Authority Code", "Name of Water Source", "Grid Voltage (kV)", "Ash Impoundment?"])
    gen = pd.ExcelFile(x / "3_1_Generator_Y2024.xlsx")
    op = pd.read_excel(gen, "Operable", header=1, usecols=["Plant Code", "Technology", "Nameplate Capacity (MW)", "Status", "Planned Retirement Year"])
    re = pd.read_excel(gen, "Retired and Canceled", header=1, usecols=["Plant Code", "Technology", "Nameplate Capacity (MW)", "Status", "Retirement Year"])
    re = re[re.Status == "RE"]
    for df_, col in [(op, "Planned Retirement Year"), (re, "Retirement Year"), (op, "Nameplate Capacity (MW)"), (re, "Nameplate Capacity (MW)")]:
        df_[col] = pd.to_numeric(df_[col], errors="coerce")

    def fuel(t):
        t = str(t)
        if t in COAL_TECH:
            return "coal"
        if t == "Nuclear":
            return "nuclear"
        if t.startswith("Natural Gas"):
            return "gas"
        return "other"

    op["fuel"] = op.Technology.map(fuel)
    re["fuel"] = re.Technology.map(fuel)
    op_mw = op.pivot_table(index="Plant Code", columns="fuel", values="Nameplate Capacity (MW)", aggfunc="sum", fill_value=0.0)
    op_mw.columns = [f"op_mw_{c}" for c in op_mw.columns]
    re_mw = re.pivot_table(index="Plant Code", columns="fuel", values="Nameplate Capacity (MW)", aggfunc="sum", fill_value=0.0)
    re_mw.columns = [f"retired_mw_{c}" for c in re_mw.columns]
    coal_ret_year = re[re.fuel == "coal"].groupby("Plant Code")["Retirement Year"].max().rename("coal_last_retirement_year")
    coal_plan = op[op.fuel == "coal"].groupby("Plant Code")["Planned Retirement Year"].min().rename("coal_planned_retirement_year")
    df = plants.merge(op_mw, left_on="Plant Code", right_index=True, how="left") \
               .merge(re_mw, left_on="Plant Code", right_index=True, how="left") \
               .merge(coal_ret_year, left_on="Plant Code", right_index=True, how="left") \
               .merge(coal_plan, left_on="Plant Code", right_index=True, how="left")
    for c in df.columns:
        if c.startswith(("op_mw_", "retired_mw_")):
            df[c] = df[c].fillna(0.0)
    df["op_mw_total"] = df[[c for c in df.columns if c.startswith("op_mw_")]].sum(axis=1)
    df["retired_mw_total"] = df[[c for c in df.columns if c.startswith("retired_mw_")]].sum(axis=1)
    return df.dropna(subset=["Latitude", "Longitude"])


#: Sanity floor for the FAA airport filter (about 19,000 operational US facilities in the 2026 download).
MIN_US_AIRPORTS = 10_000


def airports(raw_root: Path) -> gpd.GeoDataFrame:
    a = read_layer(raw_root / "faa_airports")
    r = read_layer(raw_root / "faa_runways")
    rmax = r.groupby("AIRPORT_ID")["LENGTH"].max().rename("max_runway_ft")
    a = a.merge(rmax, left_on="GLOBAL_ID", right_index=True, how="left")
    # Operational facilities in the United States. The FAA field US_AREA is not a country flag: in the 2026
    # download it is 1 for only 328 of 19,228 operational facilities (JFK, LAS, SEA and SLC are 0), so
    # filtering on it removed about 98 % of the airports from the exclusion layers.
    a = a[a.OPERSTATUS == "OPERATIONAL"]
    if "COUNTRY" in a:
        a = a[a.COUNTRY.astype(str).str.strip().str.upper() == "UNITED STATES"]
    if len(a) < MIN_US_AIRPORTS:
        raise ValueError(f"FAA airport layer has only {len(a)} operational US facilities; expected at least {MIN_US_AIRPORTS}")
    a["cls"] = np.select(
        [a.TYPE_CODE.eq("HP"), a.TYPE_CODE.eq("AD") & (a.max_runway_ft > 3200), a.TYPE_CODE.isin(["AD", "SP", "UL", "GL", "BP"])],
        ["heliport", "airport_long", "airport_short"], "other")
    return a


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    tiger = raw_root / "tiger"
    roads = to_grid_crs(gpd.read_file(f"zip://{tiger}/tl_2024_us_primaryroads.zip"), grid)
    infos += mask_and_distance("road_primary", grid, out_dir, geoms=roads.geometry, max_m=50_000, workers=workers,
                               description="TIGER 2024 primary roads (interstates and other limited-access highways, MTFCC S1100)",
                               sources=["tiger_2024"])
    rails = to_grid_crs(gpd.read_file(f"zip://{tiger}/tl_2024_us_rails.zip"), grid)
    infos += mask_and_distance("rail", grid, out_dir, geoms=rails.geometry, max_m=50_000, workers=workers,
                               description="TIGER 2024 rail lines", sources=["tiger_2024"])
    del roads, rails
    tx = to_grid_crs(read_layer(raw_root / "hifld_transmission"), grid)
    tx = tx[tx.STATUS != "INACTIVE"]
    tx["kv"] = pd.to_numeric(tx.VOLTAGE, errors="coerce")
    hi = tx[(tx.kv >= 230) | tx.VOLT_CLASS.isin(["220-287", "345", "500", "735 AND ABOVE"])]
    mid = tx[(tx.kv >= 100) | tx.VOLT_CLASS.isin(["100-161", "220-287", "345", "500", "735 AND ABOVE"])]
    infos += mask_and_distance("tx_any", grid, out_dir, geoms=tx.geometry, max_m=100_000, workers=workers,
                               description="HIFLD electric transmission lines (all voltages incl. unknown; 2024 archive)",
                               sources=["hifld_transmission_archive"], stats={"unknown_voltage_share": float((tx.kv < 0).mean())})
    infos += mask_and_distance("tx_ge100kv", grid, out_dir, geoms=mid.geometry, max_m=100_000, workers=workers,
                               description="HIFLD transmission lines >= 100 kV", sources=["hifld_transmission_archive"])
    infos += mask_and_distance("tx_ge230kv", grid, out_dir, geoms=hi.geometry, max_m=100_000, workers=workers,
                               description="HIFLD transmission lines >= 230 kV", sources=["hifld_transmission_archive"])
    del tx, hi, mid
    pipes = []
    for key in ["hifld_gas_pipelines", "hifld_crude_pipelines", "hifld_hgl_pipelines", "hifld_product_pipelines"]:
        if (raw_root / key / "manifest.json").exists():
            pipes.append(to_grid_crs(read_layer(raw_root / key), grid).assign(kind=key))
    if pipes:
        pl = pd.concat(pipes)
        infos += mask_and_distance("pipeline", grid, out_dir, geoms=pl.geometry, max_m=50_000, workers=workers,
                                   description="HIFLD natural gas, crude, HGL and petroleum product pipelines (archive)",
                                   sources=["hifld_pipelines_archive"], stats={"by_kind": pl.kind.value_counts().to_dict()})
        del pl
    ap = to_grid_crs(airports(raw_root), grid)  # FAA LATITUDE/LONGITUDE fields are DMS strings; use the point geometry
    ap["x"], ap["y"] = ap.geometry.x, ap.geometry.y
    ap.drop(columns="geometry").to_csv(out_dir / "airports_faa.csv", index=False)
    for cls, max_m, desc in [("airport_long", 100_000, "FAA operational airports with a runway > 3,200 ft (14 CFR 77.9 100:1 notice geometry)"),
                             ("airport_short", 50_000, "FAA operational airports/seaplane/glider/ultralight fields with runways <= 3,200 ft or unknown"),
                             ("heliport", 50_000, "FAA operational heliports")]:
        s = ap[ap.cls == cls]
        x, y = s.x.to_numpy(), s.y.to_numpy()
        # Never reuse cached airport masks: a cache built with another facility filter (US_AREA: 328 facilities) would pass silently.
        infos += mask_and_distance(cls, grid, out_dir, x=x, y=y, max_m=max_m, workers=workers, description=desc, sources=["faa_airports"], reuse=False,
                                   stats={"public_use": int((s.PRIVATEUSE == 0).sum())})
    plants = eia860_plants(raw_root)
    plants.to_csv(out_dir / "plants_eia860_2024.csv", index=False)
    for name, sel, max_m, desc in [
        ("plant_coal_operating", plants[plants.op_mw_coal > 0], 100_000, "EIA-860 plants with operating coal steam capacity (2024)"),
        ("plant_coal_retired", plants[(plants.retired_mw_coal > 0) & (plants.op_mw_coal == 0)], 100_000, "EIA-860 plants whose coal units are all retired (2024)"),
        ("plant_nuclear", plants[plants.op_mw_nuclear > 0], 200_000, "EIA-860 operating nuclear plants (2024)"),
        ("plant_ge100mw", plants[plants.op_mw_total >= 100], 100_000, "EIA-860 plants with >= 100 MW operating nameplate (2024)"),
    ]:
        x, y = _xy(grid, sel.Longitude, sel.Latitude)
        infos += mask_and_distance(name, grid, out_dir, x=x, y=y, max_m=max_m, workers=workers, description=desc, sources=["eia860_2024"])
    frs = raw_root / "frs/frs_rmp_tri.parquet"
    if frs.exists():
        f = pd.read_parquet(frs)
        # The extract also carries NAICS hazard classes (refinery, chemical, explosives, gas, petroleum terminals);
        # those have their own layers and rules (layers/environment.py). This generic proximity layer is TRI only.
        tri = f[f.is_tri]
        x, y = _xy(grid, tri.LONGITUDE83, tri.LATITUDE83)
        infos += mask_and_distance("haz_facility", grid, out_dir, x=x, y=y, max_m=50_000, workers=workers,
                                   description="EPA FRS facilities in the TRI program (RMP facility locations are not published in the FRS national file)",
                                   sources=["epa_frs"], stats={"tri": len(tri), "rmp": int(f.is_rmp.sum())})
        f2 = f[f.is_rmp]
        if len(f2):
            x, y = _xy(grid, f2.LONGITUDE83, f2.LATITUDE83)
            infos += mask_and_distance("rmp_facility", grid, out_dir, x=x, y=y, max_m=50_000, workers=workers,
                                       description="EPA FRS facilities in the RMP program (regulated toxic/flammable substances)",
                                       sources=["epa_frs"])
    return infos

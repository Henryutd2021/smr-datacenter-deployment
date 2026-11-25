"""Grid-access and network-access layers.

- electric substations: public copy of the HIFLD Open "Electric Substations" layer (75,328 points; MAX_VOLT, LINES, STATUS)
  -> masks and distances for all in-service substations, >= 100 kV and >= 230 kV
- internet facilities: PeeringDB facilities in the US (carrier-neutral colocation / interconnection sites with network and IX
  counts) -> distance; a public proxy for fibre-rich locations (no national fibre-route dataset is public)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from ..arcgis import read_layer
from ..grid import Grid
from . import LayerInfo
from .common import mask_and_distance

RETIRED = ("DECOMM", "RETIRED", "ABANDON", "REMOVED")


def substations(raw_root: Path) -> pd.DataFrame:
    s = read_layer(raw_root / "hifld_substations_copy")
    s = s[~s.STATUS.fillna("").str.upper().str.contains("|".join(RETIRED))]
    s["max_kv"] = pd.to_numeric(s.MAX_VOLT, errors="coerce")
    s.loc[s.max_kv < 0, "max_kv"] = np.nan  # -999999 = not available
    s["lines"] = pd.to_numeric(s.LINES, errors="coerce")
    s["x"], s["y"] = s.geometry.x, s.geometry.y
    return pd.DataFrame(s.drop(columns="geometry"))


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    infos = []
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    sub = substations(raw_root)
    x, y = tr.transform(sub.x.to_numpy(float), sub.y.to_numpy(float))
    sub["gx"], sub["gy"] = x, y
    sub.drop(columns=["x", "y"]).to_csv(out_dir / "substations_hifld_copy.csv", index=False)
    common = {"status": sub.STATUS.value_counts().to_dict(), "max_kv_known_share": float(sub.max_kv.notna().mean())}
    for name, sel, desc in [("substation_any", np.ones(len(sub), bool), "electric substations (HIFLD Open copy, all in service incl. unknown voltage)"),
                            ("substation_ge100kv", (sub.max_kv >= 100).to_numpy(), "electric substations with MAX_VOLT >= 100 kV"),
                            ("substation_ge230kv", (sub.max_kv >= 230).to_numpy(), "electric substations with MAX_VOLT >= 230 kV")]:
        infos += mask_and_distance(name, grid, out_dir, x=sub.gx.to_numpy()[sel], y=sub.gy.to_numpy()[sel], max_m=100_000, workers=workers,
                                   description=desc, sources=["hifld_substations_copy"], reuse=False, stats=common)
    fac = json.load(open(raw_root / "peeringdb/facilities_us.json"))["facilities"]
    f = pd.DataFrame([{"lat": d.get("latitude"), "lon": d.get("longitude"), "net_count": d.get("net_count", 0), "ix_count": d.get("ix_count", 0),
                       "name": d.get("name")} for d in fac]).dropna(subset=["lat", "lon"])
    f.to_csv(out_dir / "peeringdb_facilities_us.csv", index=False)
    x, y = tr.transform(f.lon.to_numpy(float), f.lat.to_numpy(float))
    infos += mask_and_distance("ix_facility", grid, out_dir, x=x, y=y, max_m=200_000, workers=workers,
                               description="PeeringDB interconnection / colocation facilities in the US (fibre-rich sites proxy)",
                               sources=["peeringdb"], reuse=False,
                               stats={"facilities": int(len(f)), "with_ix": int((f.ix_count > 0).sum()), "median_networks": float(f.net_count.median())})
    return infos

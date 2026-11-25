#!/usr/bin/env python3
"""Spot checks at known locations + area-conservation checks; writes summary/validation.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import OUT_DIR
from smr_dc_learning.siting.distance import DIST_NODATA, DIST_SCALE
from smr_dc_learning.siting.grid import analysis_grid
from smr_dc_learning.siting.layers import load_manifest

SITES = {  # name: (lat, lon, expectations)
    "Palisades NPP, MI": (42.3226, -86.3147, {"dist_plant_nuclear_max_m": 2000}),
    "Clinch River site, TN": (35.8921, -84.3843, {"nlcd_forest_or_open": True, "status_S0": 0, "status_S1": 0}),
    "Long Mott (Seadrift), TX": (28.4200, -96.7500, {"status_S0": 0}),
    # EIA-860 2024 proposed plant 68635 "Kemmerer Unit 1" (the earlier point 41.76/-110.59 sat on Lake Viva Naughton)
    "Kemmerer Natrium site, WY": (41.705993, -110.560332, {"pop_r10000_max": 20000, "status_S0": 0, "status_S1": 0}),
    "Chicago Loop, IL": (41.8819, -87.6278, {"status_S0": 1, "frac_developed_mh_min": 50}),
    "Yellowstone NP, WY": (44.6000, -110.5000, {"status_S0": 1, "frac_gap12_min": 50}),
    "Lake Michigan (open water)": (43.0000, -87.0000, {"frac_water_min": 90}),
    "Manhattan, KS farmland": (39.3500, -96.4000, {"status_S0": 0}),
    "Fort Bliss, TX": (31.8300, -106.4200, {"military": 1}),
    "Ashburn, VA data-center cluster": (39.0438, -77.4874, {"dist_datacenter_max_m": 5000}),
}
LAYERS = ["state_fips", "nlcd_class", "frac_developed_mh", "frac_water", "frac_gap12", "frac_padus_strict", "mask_military", "slope_mean_pct",
          "pga_2in50_bc_cg", "pop_r10000", "dist_ua_ge25k", "dist_plant_nuclear", "dist_datacenter", "dist_river_major", "dist_tx_ge230kv",
          "frac_sfha", "sfha_status", "state_gate", "dist_structure_res", "mask_structure_any", "dist_developed_lmh"]


def sample(path, row, col, grid):
    with rasterio.open(path) as src:
        f = round(src.transform.a / grid.res)
        return src.read(1, window=((row // f, row // f + 1), (col // f, col // f + 1)))[0, 0]


def main():
    grid = analysis_grid()
    manifest = load_manifest(OUT_DIR / "layers")
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    scen_dir = OUT_DIR / "scenarios"
    scenarios = sorted(p.stem.replace("status_", "") for p in scen_dir.glob("status_*.tif"))
    report, failures = {}, []
    for name, (lat, lon, exp) in SITES.items():
        x, y = tr.transform(lon, lat)
        row, col = grid.xy_to_rc(np.array([x]), np.array([y]))
        row, col = int(row[0]), int(col[0])
        vals = {}
        for ln in LAYERS:
            if ln in manifest:
                v = sample(manifest[ln]["path"], row, col, grid)
                if ln.startswith("dist_"):
                    v = None if v == DIST_NODATA else float(v) * DIST_SCALE
                vals[ln] = None if v is None else float(v)
        for s in scenarios:
            vals[f"status_{s}"] = int(sample(scen_dir / f"status_{s}.tif", row, col, grid))
        report[name] = {"lat": lat, "lon": lon, "row": row, "col": col, **vals}
        for k, want in exp.items():
            got = None
            if k.endswith("_max_m"):
                got = vals.get(k[: -len("_max_m")])
                ok = got is not None and got <= want
            elif k.endswith("_max"):
                got = vals.get(k[: -4])
                ok = got is not None and got <= want
            elif k.endswith("_min"):
                got = vals.get(k[: -4])
                ok = got is not None and got >= want
            elif k == "military":
                got = vals.get("mask_military")
                ok = got == want
            elif k == "nlcd_forest_or_open":
                got = vals.get("nlcd_class")
                ok = got in (41, 42, 43, 52, 71, 81)
            elif k.startswith("status_"):
                key = [c for c in vals if c.startswith(k)]
                got = vals.get(key[0]) if key else None
                ok = got == want
            else:
                ok = True
            if not ok:
                failures.append({"site": name, "check": k, "want": want, "got": got})
    # area conservation per scenario
    conservation = {}
    for s in scenarios:
        j = json.loads((scen_dir / f"summary_{s}.json").read_text())
        conservation[s] = {"land_km2": j["land_km2"], "available_plus_excluded_km2": j["available_km2"] + j["excluded_km2"],
                           "ok": abs(j["land_km2"] - j["available_km2"] - j["excluded_km2"]) < 1e-6}
    out = {"sites": report, "failures": failures, "area_conservation": conservation, "layers_in_manifest": len(manifest)}
    (OUT_DIR / "summary").mkdir(exist_ok=True)
    (OUT_DIR / "summary/validation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"failures": failures, "area_conservation": conservation}, indent=1))
    for name, r in report.items():
        print(name, {k: v for k, v in r.items() if k.startswith("status_") or k in ("nlcd_class", "frac_gap12", "pop_r10000", "dist_plant_nuclear", "dist_datacenter")})


if __name__ == "__main__":
    main()

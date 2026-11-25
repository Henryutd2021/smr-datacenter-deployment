"""National / state summaries of scenario results and patch feasibility."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from .grid import Grid

STATE_NAMES = {1: "AL", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA", 16: "ID", 17: "IL", 18: "IN",
               19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT",
               31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA",
               44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY"}


def _window_state_counts(args):
    status_path, excl_path, state_path, window, n_rules = args
    with rasterio.open(status_path) as s, rasterio.open(excl_path) as e, rasterio.open(state_path) as st:
        status = s.read(1, window=window)
        bits = e.read(1, window=window)
        state = st.read(1, window=window)
    land = status != 2
    out = np.zeros((57, 3 + n_rules), dtype=np.int64)  # per state: land, available, excluded, hit per rule
    if not land.any():
        return out
    sf = state[land]
    out[:, 0] = np.bincount(sf, minlength=57)[:57]
    out[:, 1] = np.bincount(sf[status[land] == 0], minlength=57)[:57]
    out[:, 2] = np.bincount(sf[status[land] == 1], minlength=57)[:57]
    b = bits[land]
    for i in range(n_rules):
        out[:, 3 + i] = np.bincount(sf[((b >> np.uint64(i)) & 1) > 0], minlength=57)[:57]
    return out


def state_table(scenario: str, grid: Grid, layer_dir: Path, scen_dir: Path, workers: int = 32) -> pd.DataFrame:
    summ = json.loads((scen_dir / f"summary_{scenario}.json").read_text())
    rule_ids = [r["id"] for r in summ["exclusion_rules"]]
    jobs = [(str(scen_dir / f"status_{scenario}.tif"), str(scen_dir / f"exclbits_{scenario}.tif"), str(layer_dir / "state_fips.tif"), w, len(rule_ids))
            for w in grid.windows(2048)]
    total = np.zeros((57, 3 + len(rule_ids)), dtype=np.int64)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_window_state_counts, j) for j in jobs]):
            total += fut.result()
    a = grid.cell_area_km2
    rows = []
    for fips, name in STATE_NAMES.items():
        r = total[fips]
        if r[0] == 0:
            continue
        row = {"scenario": scenario, "state_fips": fips, "state": name, "land_km2": r[0] * a, "available_km2": r[1] * a,
               "excluded_km2": r[2] * a, "available_share": r[1] / r[0]}
        for i, rid in enumerate(rule_ids):
            row[f"hit_km2__{rid}"] = r[3 + i] * a
        rows.append(row)
    return pd.DataFrame(rows).sort_values("state")


def patch_tables(scenario: str, patches_dir: Path, archetypes: dict) -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(patches_dir / f"patches_{scenario}.parquet")
    df["state"] = df.state_fips.map(lambda v: STATE_NAMES.get(int(v), "??") if pd.notna(v) else "??")
    feas_cols = [c for c in df.columns if c.startswith("feasible__")]
    # national counts and area of feasible patches per archetype x footprint scenario
    nat = []
    for c in feas_cols:
        _, aname, fscen = c.split("__")
        sel = df[df[c]]
        nat.append({"scenario": scenario, "archetype": aname, "footprint_scenario": fscen, "footprint_ha": archetypes[aname]["footprint_ha"][fscen],
                    "feasible_patches": len(sel), "feasible_patch_area_km2": float(sel.area_ha.sum() / 100),
                    "median_patch_area_ha": float(sel.area_ha.median()) if len(sel) else np.nan})
    national = pd.DataFrame(nat)
    by_state = df.groupby("state")[feas_cols].sum().astype(int).reset_index()
    by_state.insert(0, "scenario", scenario)
    # size classes of patches
    bins = [0, 2, 10, 50, 100, 500, 1000, 5000, np.inf]
    labels = ["<2 ha", "2-10", "10-50", "50-100", "100-500", "500-1000", "1000-5000", ">=5000 ha"]
    df["size_class"] = pd.cut(df.area_ha, bins=bins, labels=labels, right=False)
    size = df.groupby("size_class", observed=False).agg(patches=("label", "size"), area_km2=("area_ha", lambda s: s.sum() / 100)).reset_index()
    size.insert(0, "scenario", scenario)
    return {"national": national, "by_state": by_state, "size_classes": size}


def combine_scenarios(scen_dir: Path, scenarios: list[str]) -> pd.DataFrame:
    rows = []
    for s in scenarios:
        j = json.loads((scen_dir / f"summary_{s}.json").read_text())
        rows.append({"scenario": s, "land_km2": j["land_km2"], "available_km2": j["available_km2"], "available_share": j["available_km2"] / j["land_km2"],
                     "excluded_km2": j["excluded_km2"], "n_exclusion_rules": len(j["exclusion_rules"]), "missing_layers": ";".join(j["missing_layers_for_rules"])})
    return pd.DataFrame(rows)


def exclusion_table(scen_dir: Path, scenarios: list[str]) -> pd.DataFrame:
    rows = []
    for s in scenarios:
        j = json.loads((scen_dir / f"summary_{s}.json").read_text())
        for r in j["exclusion_rules"]:
            rows.append({"scenario": s, "role": "exclusion", **{k: r.get(k) for k in ["bit", "id", "label", "rule_type", "layer", "operator", "threshold", "unit", "hit_km2", "first_cause_km2", "single_issue_km2", "unknown_km2"]},
                         "hit_share_of_land": r["hit_km2"] / j["land_km2"]})
        for r in j["flag_rules"]:
            rows.append({"scenario": s, "role": "flag", **{k: r[k] for k in ["bit", "id", "label", "rule_type", "layer", "operator", "threshold", "unit", "hit_km2"]},
                         "hit_on_available_km2": r["hit_on_available_km2"], "hit_share_of_land": r["hit_km2"] / j["land_km2"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# Literature comparisons: OR-SAGE replication, existing-plant validation (GRIDCERF method),
# site screens around existing coal / nuclear plants (C2N and ORNL-SPR-2024-3483 method).
# ----------------------------------------------------------------------------------------------------------------------
ORSAGE_REFERENCE = {  # scenario -> (base-map share, aggregated share, source)
    "S4_orsage_lwr_smr": (0.334, 0.269, "ORNL/TM-2012/403 Fig. ES-1 (SMR, 65,000 gpm, 50-acre aggregation at 90 % pass)"),
    "S5_orsage_large_lwr": (0.216, 0.13, "EPRI 2012 large LWR as quoted in ORNL/TM-2012/403 (500-acre aggregation)"),
    "S6_orsage_advanced_dry": (0.60, None, "ORNL/TM-2012/403 dry-cooling sensitivity ('almost 60 %')"),
}


def orsage_comparison(scen_dir: Path, patches_dir: Path, scenarios: list[str]) -> pd.DataFrame:
    rows = []
    for s in scenarios:
        j = json.loads((scen_dir / f"summary_{s}.json").read_text())
        pj = patches_dir / f"patches_summary_{s}.json"
        p = json.loads(pj.read_text()) if pj.exists() else {}
        ref = ORSAGE_REFERENCE.get(s, (None, None, ""))
        rows.append({"scenario": s, "land_km2": j["land_km2"], "available_share": j["available_km2"] / j["land_km2"],
                     "agg50acre_share": (p.get("agg50acre_pass_km2", np.nan) / j["land_km2"]) if p else np.nan,
                     "reference_base_share": ref[0], "reference_aggregate_share": ref[1], "reference_source": ref[2]})
    return pd.DataFrame(rows)


def _sample_status(scen_dir: Path, scenarios: list[str], rows: np.ndarray, cols: np.ndarray, grid: Grid) -> dict[str, np.ndarray]:
    out = {}
    for s in scenarios:
        with rasterio.open(scen_dir / f"status_{s}.tif") as src:
            st = src.read(1)
        ok = grid.inside(rows, cols)
        v = np.full(len(rows), 255, dtype=np.uint8)
        v[ok] = st[rows[ok], cols[ok]]
        out[s] = v
        del st
    return out


def _load_plants(layer_dir: Path) -> pd.DataFrame:
    """EIA-860 2024 plant table with usable coordinates (28 of 16,132 rows carry blank lat/lon and are dropped)."""
    df = pd.read_csv(layer_dir / "plants_eia860_2024.csv")
    for c in ("Latitude", "Longitude"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Latitude", "Longitude"])
    return df[(df.Longitude > -130) & (df.Longitude < -60) & (df.Latitude > 20) & (df.Latitude < 55)].reset_index(drop=True)


def plant_validation(scenarios: list[str], grid: Grid, layer_dir: Path, scen_dir: Path) -> pd.DataFrame:
    """Share of existing plants (EIA-860 2024) whose cell is available / excluded per scenario (GRIDCERF-style validation).

    Existing plants sit on developed land by definition, so exclusions caused by land cover / their own buildings (X_DEVELOPED_MH,
    X_DEVELOPED25, X_STRUCTURE_CELL) are reported separately from 'other causes'."""
    from pyproj import Transformer

    plants = _load_plants(layer_dir)
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x, y = tr.transform(plants.Longitude.to_numpy(float), plants.Latitude.to_numpy(float))
    rows, cols = grid.xy_to_rc(np.asarray(x), np.asarray(y))
    groups = {"nuclear_operating": plants.op_mw_nuclear > 0, "coal_operating": plants.op_mw_coal > 0,
              "coal_retired": (plants.retired_mw_coal > 0) & (plants.op_mw_coal == 0), "any_ge100mw_operating": plants.op_mw_total >= 100}
    status = _sample_status(scen_dir, scenarios, rows, cols, grid)
    out = []
    for s in scenarios:
        j = json.loads((scen_dir / f"summary_{s}.json").read_text())
        excl_ids = [r["id"] for r in j["exclusion_rules"]]
        with rasterio.open(scen_dir / f"exclbits_{s}.tif") as src:
            bits = src.read(1)
        ok = grid.inside(rows, cols)
        b = np.zeros(len(rows), dtype=np.uint64)
        b[ok] = bits[rows[ok], cols[ok]]
        del bits
        landcover_bits = np.uint64(sum(1 << i for i, r in enumerate(excl_ids) if r in ("X_DEVELOPED_MH", "X_DEVELOPED25", "X_STRUCTURE_CELL")))
        for g, sel in groups.items():
            st = status[s][sel.to_numpy()]
            bb = b[sel.to_numpy()]
            n = int((st != 255).sum())
            avail = int((st == 0).sum())
            excl = int((st == 1).sum())
            only_lc = int(((st == 1) & ((bb & ~landcover_bits) == 0)).sum())
            causes = {r: int((((bb >> np.uint64(i)) & np.uint64(1)) > 0).sum()) for i, r in enumerate(excl_ids)}
            top = sorted(causes.items(), key=lambda kv: -kv[1])[:5]
            out.append({"scenario": s, "plant_group": g, "plants": n, "available": avail, "excluded": excl,
                        "excluded_only_by_landcover_rules": only_lc, "available_share": avail / n if n else np.nan,
                        "available_or_landcover_only_share": (avail + only_lc) / n if n else np.nan,
                        "top_causes": "; ".join(f"{k}:{v}" for k, v in top)})
    return pd.DataFrame(out)


def site_screens(scenarios: list[str], grid: Grid, layer_dir: Path, scen_dir: Path, radii_m=(805, 1609)) -> pd.DataFrame:
    """Available share within 0.5 and 1.0 mile of each coal (>= 100 MW retired or operating) and nuclear plant (C2N / 2024 method)."""
    from pyproj import Transformer

    plants = _load_plants(layer_dir)
    sel = (plants.op_mw_nuclear > 0) | (plants.op_mw_coal + plants.retired_mw_coal >= 100)
    plants = plants[sel].copy()
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x, y = tr.transform(plants.Longitude.to_numpy(float), plants.Latitude.to_numpy(float))
    rows, cols = grid.xy_to_rc(np.asarray(x), np.asarray(y))
    plants["row"], plants["col"] = rows, cols
    plants = plants[grid.inside(rows, cols)]
    plants["kind"] = np.select([plants.op_mw_nuclear > 0, plants.op_mw_coal > 0], ["nuclear", "coal_operating"], "coal_retired")
    kern = {}
    for r in radii_m:
        k = int(np.ceil(r / grid.res))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        kern[r] = (((xx * grid.res) ** 2 + (yy * grid.res) ** 2) <= r ** 2)
    out = []
    for s in scenarios:
        with rasterio.open(scen_dir / f"status_{s}.tif") as src:
            st = src.read(1)
        for p in plants.to_dict("records"):
            rec = {"scenario": s, "plant_code": p["Plant Code"], "plant_name": p["Plant Name"], "state": p["State"], "kind": p["kind"],
                   "op_mw_total": p["op_mw_total"], "retired_mw_coal": p["retired_mw_coal"], "op_mw_coal": p["op_mw_coal"],
                   "op_mw_nuclear": p["op_mw_nuclear"]}
            prow, pcol = int(p["row"]), int(p["col"])
            for r, kk in kern.items():
                k = kk.shape[0] // 2
                r0, r1 = max(0, prow - k), min(grid.rows, prow + k + 1)
                c0, c1 = max(0, pcol - k), min(grid.cols, pcol + k + 1)
                win = st[r0:r1, c0:c1]
                km = kk[(r0 - (prow - k)):(r1 - (prow - k)), (c0 - (pcol - k)):(c1 - (pcol - k))]
                land = (win != 2) & km
                n_land = int(land.sum())
                rec[f"avail_share_{r}m"] = float(((win == 0) & km).sum() / n_land) if n_land else np.nan
                rec[f"land_cells_{r}m"] = n_land
            out.append(rec)
        del st
    return pd.DataFrame(out)


ORSAGE_SINGLE_ISSUE_REFERENCE = {
    # ORNL/TM-2012/403 chapter 6: share of CONUS excluded by that SMR criterion alone (the report's "yellow" areas).
    # The 2024 USGS landslide product is far more expansive than the 1982 national overview map OR-SAGE used.
    "X_LANDSLIDE_MODHIGH": 0.027,
    "X_WETLAND_NLCD": 0.041,
    "X_PADUS_STRICT|X_GAP12|X_NATIONAL_FOREST": 0.047,
    "X_SFHA": 0.005,
    "X_SLOPE18": 0.015,
    "X_WATER_LWRSMR_20MI": 0.233,
    "X_FAULT_STANDOFF": 0.006,
}


def orsage_single_issue_table(scen_dir: Path, scenario: str = "S4_orsage_lwr_smr") -> pd.DataFrame:
    j = json.loads((scen_dir / f"summary_{scenario}.json").read_text())
    land = j["land_km2"]
    rows = []
    for key, ref in ORSAGE_SINGLE_ISSUE_REFERENCE.items():
        ids = key.split("|")
        got = sum(r.get("single_issue_km2", 0.0) for r in j["exclusion_rules"] if r["id"] in ids)
        hit = sum(r.get("hit_km2", 0.0) for r in j["exclusion_rules"] if r["id"] in ids)
        rows.append({"scenario": scenario, "rules": key, "single_issue_share": got / land, "any_hit_share": hit / land, "orsage_2012_single_issue_share": ref})
    hist = j.get("cells_by_number_of_issues_km2", {})
    rows.append({"scenario": scenario, "rules": "(cells with exactly one issue, all rules)", "single_issue_share": hist.get("1", 0.0) / land,
                 "any_hit_share": np.nan, "orsage_2012_single_issue_share": 0.413})
    return pd.DataFrame(rows)

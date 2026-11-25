#!/usr/bin/env python3
"""Write summary CSVs (scenario totals, exclusion causes, state tables, archetype feasibility) and an Excel workbook."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import CONFIG_DIR, OUT_DIR
from smr_dc_learning.siting.grid import analysis_grid
from smr_dc_learning.siting.summary import (
    combine_scenarios,
    exclusion_table,
    orsage_comparison,
    patch_tables,
    plant_validation,
    site_screens,
    state_table,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    from smr_dc_learning.siting.compute import default_workers

    args.workers = args.workers or default_workers()
    grid = analysis_grid()
    scen_dir, patches_dir, layer_dir = OUT_DIR / "scenarios", OUT_DIR / "patches", OUT_DIR / "layers"
    out = OUT_DIR / "summary"
    out.mkdir(exist_ok=True)
    arche = yaml.safe_load((CONFIG_DIR / "archetypes.yaml").read_text())["archetypes"]
    tables = {"scenario_totals": combine_scenarios(scen_dir, args.scenarios), "exclusion_causes": exclusion_table(scen_dir, args.scenarios)}
    states, nat, by_state, sizes = [], [], [], []
    for s in args.scenarios:
        states.append(state_table(s, grid, layer_dir, scen_dir, workers=args.workers))
        if (patches_dir / f"patches_{s}.parquet").exists():
            t = patch_tables(s, patches_dir, arche)
            nat.append(t["national"])
            by_state.append(t["by_state"])
            sizes.append(t["size_classes"])
    tables["state_availability"] = pd.concat(states)
    if nat:
        tables["archetype_feasibility_national"] = pd.concat(nat)
        tables["archetype_feasibility_by_state"] = pd.concat(by_state)
        tables["patch_size_classes"] = pd.concat(sizes)
    tables["orsage_comparison"] = orsage_comparison(scen_dir, patches_dir, args.scenarios)
    if "S4_orsage_lwr_smr" in args.scenarios:
        from smr_dc_learning.siting.summary import orsage_single_issue_table

        tables["orsage_single_issue"] = orsage_single_issue_table(scen_dir)
    tables["existing_plant_validation"] = plant_validation(args.scenarios, grid, layer_dir, scen_dir)
    ss = site_screens(args.scenarios, grid, layer_dir, scen_dir)
    tables["site_screens_plants"] = ss
    agg = ss.groupby(["scenario", "kind"]).agg(plants=("plant_code", "size"), mean_avail_0p5mi=("avail_share_805m", "mean"),
                                                mean_avail_1mi=("avail_share_1609m", "mean"),
                                                share_plants_ge50pct_avail_1mi=("avail_share_1609m", lambda v: float((v >= 0.5).mean()))).reset_index()
    tables["site_screens_summary"] = agg
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    with pd.ExcelWriter(out / "SMR_siting_CONUS_summary_2026-09-09.xlsx", engine="openpyxl") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    print(json.dumps({k: len(v) for k, v in tables.items()}, indent=1))
    print(tables["scenario_totals"].to_string())


if __name__ == "__main__":
    main()

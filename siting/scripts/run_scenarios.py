#!/usr/bin/env python3
"""Evaluate screening scenarios -> data/processed/siting_conus_2026-09-09/scenarios/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import CONFIG_DIR, OUT_DIR
from smr_dc_learning.siting.grid import analysis_grid
from smr_dc_learning.siting.rules import load_rules
from smr_dc_learning.siting.scenarios import load_scenarios, run_scenario


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="*")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    from smr_dc_learning.siting.compute import default_workers

    args.workers = args.workers or default_workers()
    rules = load_rules(CONFIG_DIR / "rules.yaml")
    scen = load_scenarios(CONFIG_DIR / "scenarios.yaml")
    grid = analysis_grid()
    for name in args.scenarios or list(scen):
        res = run_scenario(name, scen[name], rules, grid, OUT_DIR / "layers", OUT_DIR / "scenarios", workers=args.workers)
        print(f"{name}: land {res['land_km2']:,.0f} km2, available {res['available_km2']:,.0f} km2 "
              f"({100 * res['available_km2'] / max(res['land_km2'], 1):.1f} %), missing layers: {res['missing_layers_for_rules']}", flush=True)


if __name__ == "__main__":
    main()

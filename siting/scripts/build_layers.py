#!/usr/bin/env python3
"""Build grid layers into data/processed/siting_conus_2026-09-09/layers/ and update layers_manifest.json.

Usage: build_layers.py <step> [<step> ...]   steps: jurisdiction landcover protected water population
       infrastructure seismic terrain flood wetlands habitat datacenters structures renewables geology network incentives wildfire
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import CONFIG_DIR, OUT_DIR, RAW_DIR
from smr_dc_learning.siting.grid import analysis_grid
from smr_dc_learning.siting.layers import update_manifest

LAYER_DIR = OUT_DIR / "layers"


def run(step: str, workers: int):
    grid = analysis_grid()
    LAYER_DIR.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if step == "jurisdiction":
        from smr_dc_learning.siting.layers import jurisdiction
        infos = jurisdiction.build(grid, RAW_DIR / "tiger", LAYER_DIR)
    elif step == "landcover":
        from smr_dc_learning.siting.layers import landcover
        infos = landcover.build(grid, RAW_DIR / "nlcd/Annual_NLCD_LndCov_2024_CU_C1V1.tif", LAYER_DIR, workers)
    elif step == "protected":
        from smr_dc_learning.siting.layers import protected
        infos = protected.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "water":
        from smr_dc_learning.siting.layers import water
        infos = water.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "population":
        from smr_dc_learning.siting.layers import population
        infos = population.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "infrastructure":
        from smr_dc_learning.siting.layers import infrastructure
        infos = infrastructure.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "seismic":
        from smr_dc_learning.siting.layers import seismic
        infos = seismic.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "terrain":
        from smr_dc_learning.siting.layers import terrain
        infos = terrain.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "flood":
        from smr_dc_learning.siting.layers import flood
        infos = flood.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "wetlands":
        from smr_dc_learning.siting.layers import wetlands
        infos = wetlands.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "developed":
        from smr_dc_learning.siting.layers import developed
        infos = developed.build(grid, LAYER_DIR, workers)
    elif step == "gates":
        from smr_dc_learning.siting.layers import gates
        infos = gates.build(grid, LAYER_DIR, CONFIG_DIR / "state_gates.yaml")
    elif step == "cooling":
        from smr_dc_learning.siting.layers import cooling
        infos = cooling.build(grid, LAYER_DIR, workers)
    elif step == "environment":
        from smr_dc_learning.siting.layers import environment
        infos = environment.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "datacenters":
        from smr_dc_learning.siting.layers import datacenters
        infos = datacenters.build(grid, LAYER_DIR, workers)
    elif step == "structures":
        from smr_dc_learning.siting.layers import structures
        infos = structures.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "renewables":
        from smr_dc_learning.siting.layers import renewables
        infos = renewables.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "geology":
        from smr_dc_learning.siting.layers import geology
        infos = geology.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "network":
        from smr_dc_learning.siting.layers import network
        infos = network.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "incentives":
        from smr_dc_learning.siting.layers import incentives
        infos = incentives.build(grid, RAW_DIR, LAYER_DIR, workers)
    elif step == "wildfire":
        from smr_dc_learning.siting.layers import wildfire
        infos = wildfire.build(grid, RAW_DIR, LAYER_DIR, workers)
    else:
        raise SystemExit(f"unknown step {step}")
    update_manifest(LAYER_DIR, infos)
    print(f"{step}: {len(infos)} layers in {time.time() - t:.0f}s -> {[i.name for i in infos]}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", nargs="+")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    from smr_dc_learning.siting.compute import default_workers

    workers = args.workers or default_workers()
    for step in args.steps:
        run(step, workers)


if __name__ == "__main__":
    main()

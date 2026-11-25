#!/usr/bin/env python3
"""Contiguous available-land patches and archetype feasibility per scenario."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import CONFIG_DIR, OUT_DIR
from smr_dc_learning.siting.grid import analysis_grid
from smr_dc_learning.siting.patches import build_patches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--polygon-min-ha", type=float, default=100.0)
    parser.add_argument("--polygons", action="store_true", help="also export GeoPackage polygons of patches >= --polygon-min-ha (slow)")
    args = parser.parse_args()
    from smr_dc_learning.siting.compute import default_workers

    args.workers = args.workers or default_workers()
    grid = analysis_grid()
    for s in args.scenarios:
        res = build_patches(s, grid, OUT_DIR / "layers", OUT_DIR / "scenarios", OUT_DIR / "patches", CONFIG_DIR / "archetypes.yaml",
                            workers=args.workers, polygon_min_ha=args.polygon_min_ha, export_polygons_gpkg=args.polygons)
        print(s, res["patches"], "patches;", f"{res['available_km2']:,.0f} km2;", res["feasible_counts"], flush=True)


if __name__ == "__main__":
    main()

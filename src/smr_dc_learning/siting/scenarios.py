"""Compose rules into scenario exclusion masks and constraint-state bitfields (window-parallel)."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rasterio
import yaml

from .grid import Grid
from .layers import load_manifest
from .rules import Rule, evaluate
from .vectors import read_window

EXCL_LAND = 0      # available
EXCL_EXCLUDED = 1  # excluded by at least one exclusion rule
EXCL_OUTSIDE = 2   # outside CONUS land mask / no land-cover data


def load_scenarios(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text())
    out = {}
    for name, s in raw["scenarios"].items():
        excl, flags = list(s.get("exclusions", [])), list(s.get("flags", []))
        base = s.get("extends")
        if base:
            excl = out[base]["exclusions"] + [e for e in excl if e not in out[base]["exclusions"]]
            flags = out[base]["flags"] + [f for f in flags if f not in out[base]["flags"]]
            for drop in s.get("remove", []):
                excl = [e for e in excl if e != drop]
                flags = [f for f in flags if f != drop]
            # a rule promoted to exclusion is no longer a flag
            flags = [f for f in flags if f not in excl]
        out[name] = {"description": s.get("description", ""), "exclusions": excl, "flags": flags, "extends": base}
    return out


def _window_scenario(args):
    window, grid_dict, manifest, rules_dict, excl_ids, flag_ids, land_layer = args
    grid = Grid(**grid_dict)
    rules = {k: Rule(**v) for k, v in rules_dict.items()}
    land = read_window(Path(manifest[land_layer]["path"]), window, grid) > 0
    valid_lc = read_window(Path(manifest["nlcd_valid_n"]["path"]), window, grid) > 0
    land &= valid_lc
    ex_bits = np.zeros(land.shape, dtype=np.uint64)
    fl_bits = np.zeros(land.shape, dtype=np.uint64)
    unk_bits = np.zeros(land.shape, dtype=np.uint64)
    for i, rid in enumerate(excl_ids):
        hit, unknown = evaluate(rules[rid], manifest, window, grid)
        ex_bits |= (hit.astype(np.uint64) << np.uint64(i))
        unk_bits |= (unknown.astype(np.uint64) << np.uint64(i))
    for j, rid in enumerate(flag_ids):
        hit, _ = evaluate(rules[rid], manifest, window, grid)
        fl_bits |= (hit.astype(np.uint64) << np.uint64(j))
    status = np.where(~land, EXCL_OUTSIDE, np.where(ex_bits > 0, EXCL_EXCLUDED, EXCL_LAND)).astype(np.uint8)
    ex_bits[~land] = 0
    fl_bits[~land] = 0
    unk_bits[~land] = 0
    # per-rule cell counts on land (for the summary): hits and first-cause attribution
    counts_hit = np.array([int(((ex_bits >> np.uint64(i)) & 1).sum()) for i in range(len(excl_ids))], dtype=np.int64)
    first = np.full(land.shape, -1, dtype=np.int16)
    for i in range(len(excl_ids) - 1, -1, -1):  # lowest index wins
        first[((ex_bits >> np.uint64(i)) & 1) > 0] = i
    counts_first = np.bincount(first[first >= 0], minlength=len(excl_ids)).astype(np.int64)
    # OR-SAGE "single siting issue" statistic: cells failing exactly one exclusion rule, attributed to that rule
    nbits = np.zeros(land.shape, dtype=np.uint8)
    for i in range(len(excl_ids)):
        nbits += ((ex_bits >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
    single = nbits == 1
    counts_single = np.array([int((((ex_bits >> np.uint64(i)) & np.uint64(1)) > 0)[single].sum()) for i in range(len(excl_ids))], dtype=np.int64)
    n_issue_hist = np.bincount(nbits[land], minlength=8)[:8].astype(np.int64)  # 0,1,2,... issues per land cell
    counts_flag = np.array([int(((fl_bits >> np.uint64(j)) & 1).sum()) for j in range(len(flag_ids))], dtype=np.int64)
    counts_unk = np.array([int(((unk_bits >> np.uint64(i)) & 1).sum()) for i in range(len(excl_ids))], dtype=np.int64)
    counts_flag_avail = np.array([int((((fl_bits >> np.uint64(j)) & 1) & (status == EXCL_LAND)).sum()) for j in range(len(flag_ids))], dtype=np.int64)
    totals = np.array([int(land.sum()), int((status == EXCL_LAND).sum()), int((status == EXCL_EXCLUDED).sum())], dtype=np.int64)
    return window, status, ex_bits, fl_bits, unk_bits, counts_hit, counts_first, counts_flag, counts_flag_avail, counts_unk, totals, counts_single, n_issue_hist


def run_scenario(name: str, scenario: dict, rules: dict[str, Rule], grid: Grid, layer_dir: Path, out_dir: Path,
                 workers: int = 32, land_layer: str = "mask_conus") -> dict:
    manifest = load_manifest(layer_dir)
    excl_ids, flag_ids = scenario["exclusions"], scenario["flags"]
    if len(excl_ids) > 64 or len(flag_ids) > 64:
        raise ValueError("at most 64 exclusion and 64 flag rules per scenario (uint64 bitfields)")
    missing = [r for r in excl_ids + flag_ids if rules[r].layer not in manifest]
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    rules_dict = {k: asdict(v) for k, v in rules.items() if k in excl_ids + flag_ids}
    paths = {"status": out_dir / f"status_{name}.tif", "excl": out_dir / f"exclbits_{name}.tif",
             "flags": out_dir / f"flagbits_{name}.tif", "unknown": out_dir / f"unknownbits_{name}.tif"}
    dsts = {"status": rasterio.open(paths["status"], "w", **grid.profile("uint8", None)),
            "excl": rasterio.open(paths["excl"], "w", **grid.profile("uint64", None)),
            "flags": rasterio.open(paths["flags"], "w", **grid.profile("uint64", None)),
            "unknown": rasterio.open(paths["unknown"], "w", **grid.profile("uint64", None))}
    agg = {"hit": np.zeros(len(excl_ids), np.int64), "first": np.zeros(len(excl_ids), np.int64),
           "flag": np.zeros(len(flag_ids), np.int64), "flag_avail": np.zeros(len(flag_ids), np.int64),
           "unknown": np.zeros(len(excl_ids), np.int64), "totals": np.zeros(3, np.int64),
           "single": np.zeros(len(excl_ids), np.int64), "n_issue_hist": np.zeros(8, np.int64)}
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_window_scenario, (w, grid_dict, manifest, rules_dict, excl_ids, flag_ids, land_layer))
                    for w in grid.windows(2048)]
            for i, fut in enumerate(as_completed(futs), 1):
                window, status, ex, fl, unk, c_hit, c_first, c_flag, c_flag_av, c_unk, totals, c_single, hist = fut.result()
                dsts["status"].write(status, 1, window=window)
                dsts["excl"].write(ex, 1, window=window)
                dsts["flags"].write(fl, 1, window=window)
                dsts["unknown"].write(unk, 1, window=window)
                for key, val in [("hit", c_hit), ("first", c_first), ("flag", c_flag), ("flag_avail", c_flag_av),
                                 ("unknown", c_unk), ("totals", totals), ("single", c_single), ("n_issue_hist", hist)]:
                    agg[key] += val
                if i % 50 == 0:
                    print(f"scenario {name} {i}/{len(futs)}", flush=True)
    finally:
        for d in dsts.values():
            d.close()
    a = grid.cell_area_km2
    result = {
        "scenario": name, "description": scenario["description"], "extends": scenario["extends"],
        "land_cells": int(agg["totals"][0]), "land_km2": float(agg["totals"][0] * a),
        "available_cells": int(agg["totals"][1]), "available_km2": float(agg["totals"][1] * a),
        "excluded_cells": int(agg["totals"][2]), "excluded_km2": float(agg["totals"][2] * a),
        "missing_layers_for_rules": missing,
        "exclusion_rules": [{"bit": i, "id": r, "label": rules[r].label, "rule_type": rules[r].rule_type, "layer": rules[r].layer,
                             "operator": rules[r].operator, "threshold": rules[r].threshold(), "unit": rules[r].unit,
                             "hit_km2": float(agg["hit"][i] * a), "first_cause_km2": float(agg["first"][i] * a),
                             "single_issue_km2": float(agg["single"][i] * a),
                             "unknown_km2": float(agg["unknown"][i] * a)} for i, r in enumerate(excl_ids)],
        "cells_by_number_of_issues_km2": {str(k): float(agg["n_issue_hist"][k] * a) for k in range(8)},
        "flag_rules": [{"bit": j, "id": r, "label": rules[r].label, "rule_type": rules[r].rule_type, "layer": rules[r].layer,
                        "operator": rules[r].operator, "threshold": rules[r].threshold(), "unit": rules[r].unit,
                        "hit_km2": float(agg["flag"][j] * a), "hit_on_available_km2": float(agg["flag_avail"][j] * a)}
                       for j, r in enumerate(flag_ids)],
        "files": {k: str(v) for k, v in paths.items()},
    }
    (out_dir / f"summary_{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result

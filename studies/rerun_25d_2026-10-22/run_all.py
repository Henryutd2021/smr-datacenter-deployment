"""Full run on 25d (2026-10-22): the 366 cases of the paper design (the 336 official runs of
config/commercialization/scenarios.yaml and 30 supplementary runs) plus 22 new ones, in dependent stages.

Stage 1, two concurrent batches (62 single-thread workers in all):
  stage1_l3    frontier_l3 (36), anchor_l3 (1), floor_absolute_l3 (3)                  --workers 40
  stage1_main  the 16 main grids (292), anchor_platform (2),
               anchor_market (1), floor_absolute_platform (3)                          --workers 22
Stage 2, after stage1_main (the platform deploy thresholds T1 = B1 P0, T2 = B2 P0 of 25d):
  stage2_fixed fixed_manufacturing (24: B1/B2 x {T + 20, 150} x growth 0.2/0.3/0.4 x cap x1/x2), and the new
               fixed-price cases on B1 at {T1 + 20, 150}: A' recontract open (2), B' siting S8 (2),
               C learning speed vs scope (4), E P1/P4/P4b (6), F delta curve B1 T1+10/30/40/50 and B2 75/100 (6)
                                                                                       --workers 22
Stage 3, after stage1_l3 and stage2_fixed (the L3 thresholds of 25d):
  stage3_l3    l3_min_support (4 cells, uplift = proven L3 frontier upper end + 5) and new D: the low/sys20 and
               low/sys15 sunset-2035 cells with a 10-year criterion (2)              --workers 4 (16 processes each)

Fixed-price and L3 settings: solver time limits 300 s, l3_workers 16. Every stage writes its
own results directory with plan.csv, summary.partial.jsonl, summary.csv and experiments_meta.json; this driver writes
driver.log, derived_prices.json and driver_status.json. Run with --dry-run to write and validate the stage files with
placeholder prices without solving.
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]   # this file: studies/rerun_25d_2026-10-22/run_all.py
OUT = ROOT / "results/rerun_25d_2026-10-22"
PY = ROOT / ".venv/bin/python"
SCRIPT = ROOT / "scripts/run_commercialization_experiments.py"
OFFICIAL = ROOT / "config/commercialization/scenarios.yaml"
FLOOR = Path(__file__).resolve().parent / "structural_sensitivity_2026-10-06.yaml"   # the two absolute-floor grids

B1 = {"tier": "mid", "learning": {"form": "component", "case": "base"}}
B2 = {"tier": "low", "learning": {"form": "system_lr", "system_lr": {"learning_rate": 0.20}}}
LOW15 = {"tier": "low", "learning": {"form": "system_lr", "system_lr": {"learning_rate": 0.15}}}
HIGH20 = {"tier": "high", "learning": {"form": "system_lr", "system_lr": {"learning_rate": 0.20}}}
CAP_X1 = {2030: 1500, 2035: 3000, 2040: 6000, 2050: 12000}
CAP_X2 = {2030: 3000, 2035: 6000, 2040: 12000, 2050: 24000}
MANU_GRID = {"manufacturing.growth": [0.20, 0.30, 0.40], "manufacturing.national_cap_mwe_per_yr": [CAP_X1, CAP_X2]}
FIXED_SOLVER = {"time_limit_s": 300}
L3_BASE = {"policy": {"case": "P1_no_support"}, "solver": {"l3_workers": 16, "time_limit_s": 300}}
# L3 cells of the official l3_min_support grid: name -> (cost cell, sunset year)
L3_CELLS = {"low20_s2035": (B2, 2035), "low20_s2040": (B2, 2040), "low15_s2035": (LOW15, 2035), "high20_s2035": (HIGH20, 2035)}

STAGE1_L3 = ["frontier_l3", "anchor_l3", "floor_absolute_l3"]
STAGE1_MAIN = ["null_table", "basis_mid", "value", "value_substitute", "carbon", "value_carbon", "frontier_platform_deploy",
               "frontier_market_deploy", "frontier_market_basis", "frontier_policy", "frontier_oat", "frontier_oat_learning",
               "frontier_components", "frontier_manufacturing", "frontier_windows", "frontier_substitute_timing",
               "anchor_platform", "anchor_market", "floor_absolute_platform"]


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def write_yaml(path: Path, experiments: dict, note: str) -> Path:
    path.write_text(f"# {note}\n" + yaml.safe_dump({"experiments": experiments}, sort_keys=False, allow_unicode=True))
    return path


def stage1_file(out: Path) -> Path:
    exps = copy.deepcopy(yaml.safe_load(OFFICIAL.read_text())["experiments"])
    floor = yaml.safe_load(FLOOR.read_text())["experiments"]
    exps.update(copy.deepcopy(floor))
    return write_yaml(out / "scenarios_stage1.yaml", exps,
                      "config/commercialization/scenarios.yaml (main 980ef80) + the two absolute-floor grids of 2026-10-06")


def stage2_experiments(t1: float, t2: float) -> dict:
    def fixed(cost, uplift):
        return {"lens": ["platform"], "base": {"cost": cost, "wtp": {"uplift_usd_per_mwh": uplift}, "solver": FIXED_SOLVER},
                "grid": copy.deepcopy(MANU_GRID)}

    near = t1 + 20.0
    pair = [{"wtp": {"uplift_usd_per_mwh": near}}, {"wtp": {"uplift_usd_per_mwh": 150.0}}]
    learn = [{"factory_lr_multiplier": 2.0, "onsite_lr_multiplier": 3.0},
             {"indirect_learning_rate": 0.03, "contingency_follows_learning": True}]
    curve_b1 = [t1 + d for d in (10.0, 30.0, 40.0, 50.0) if t1 + d < 150.0]
    return {
        "fixed_b1_threshold_plus20": fixed(B1, near),
        "fixed_b1_delta150": fixed(B1, 150.0),
        "fixed_b2_threshold_plus20": fixed(B2, t2 + 20.0),
        "fixed_b2_delta150": fixed(B2, 150.0),
        "new_a_window_open": {"lens": ["platform"], "base": {"cost": B1, "solver": FIXED_SOLVER,
                                                             "wtp": {"window": {"recontract": "open"}}}, "cells": pair},
        "new_b_siting_s8": {"lens": ["platform"], "base": {"cost": B1, "solver": FIXED_SOLVER,
                                                           "siting": {"scenario": "S8_all_constraints"}}, "cells": pair},
        "new_c_learning": {"lens": ["platform"], "base": {"cost": B1, "solver": FIXED_SOLVER},
                           "cells": [{"cost": {"learning": lv}, **p} for p in pair for lv in learn]},
        "new_e_policy_equal_delta": {"lens": ["platform"], "base": {"cost": B1, "solver": FIXED_SOLVER},
                                     "grid": {"policy.case": ["P1_no_support", "P4_carbon190", "P4b_48e_plus_carbon190"]},
                                     "cells": pair},
        "new_f_delta_curve_b1": {"lens": ["platform"], "base": {"cost": B1, "solver": FIXED_SOLVER},
                                 "cells": [{"wtp": {"uplift_usd_per_mwh": u}} for u in curve_b1]},
        "new_f_delta_curve_b2": {"lens": ["platform"], "base": {"cost": B2, "solver": FIXED_SOLVER},
                                 "cells": [{"wtp": {"uplift_usd_per_mwh": u}} for u in (75.0, 100.0)]},
    }


def stage3_experiments(l3: dict) -> dict:
    def cell(name):
        cost, sunset = L3_CELLS[name]
        return {"cost": cost, "public_support": {"sunset_year": sunset}, "wtp": {"uplift_usd_per_mwh": l3[name] + 5.0}}

    exps = {}
    cells = [cell(n) for n in L3_CELLS if l3.get(n) is not None]
    if cells:
        exps["l3_min_support"] = {"lens": ["public_min_support"], "base": copy.deepcopy(L3_BASE), "cells": cells}
    ten = [cell(n) for n in ("low20_s2035", "low15_s2035") if l3.get(n) is not None]
    if ten:
        exps["new_d_l3_ten_year"] = {"lens": ["public_min_support"],
                                     "base": {**copy.deepcopy(L3_BASE), "criterion": {"consecutive_years": 10}}, "cells": ten}
    return exps


def rows(stage: str) -> list[dict]:
    path = OUT / stage / "summary.partial.jsonl"
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def threshold(stage: str, experiment: str, lens: str, match) -> tuple[float | None, dict | None]:
    """The feasible upper end of a frontier cell's bracket (required_uplift_usd_per_mwh), with its row."""
    for r in rows(stage):
        if r.get("experiment") == experiment and r.get("lens") == lens and match(json.loads(r["overrides"])):
            v = r.get("required_uplift_usd_per_mwh")
            ok = v is not None and not (isinstance(v, float) and math.isnan(v)) and math.isfinite(float(v))
            return (float(v) if ok else None), r
    return None, None


def run_batch(stage: str, experiments: list[str], scenarios: Path, workers: int, status: dict) -> int:
    cmd = [str(PY), str(SCRIPT), *experiments, "--scenarios", str(scenarios), "--out-dir", str(OUT / stage),
           "--workers", str(workers)]
    log(f"start {stage}: {len(experiments)} grids, workers {workers}")
    t0 = time.time()
    with open(OUT / f"{stage}.log", "w") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    meta_path = OUT / stage / "experiments_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    status[stage] = dict(exit=rc, wall_s=round(time.time() - t0), n_runs=meta.get("n_runs"), n_done=meta.get("n_done"),
                         n_error=meta.get("n_error"), meta_status=meta.get("status"), workers=meta.get("workers"))
    log(f"end {stage}: exit {rc} {status[stage]}")
    return rc


def validate(scenarios: Path, names: list[str]) -> int:
    """Expand every run and resolve its config (no solve); the run count."""
    sys.path.insert(0, str(ROOT / "src"))
    from smr_dc_learning.commercialization.experiments import expand, load_scenarios, run_config
    scen = load_scenarios(scenarios)
    runs = [r for n in names for r in expand(n, scen[n])]
    for r in runs:
        run_config(r)
    return len(runs)


def main(dry: bool) -> None:
    out = OUT / "dryrun" if dry else OUT
    out.mkdir(parents=True, exist_ok=True)
    status: dict = {}
    s1 = stage1_file(out)
    if dry:
        n1 = validate(s1, STAGE1_L3 + STAGE1_MAIN)
        s2 = write_yaml(out / "scenarios_stage2.yaml", stage2_experiments(85.546875, 30.46875), "dry run")
        n2 = validate(s2, list(stage2_experiments(85.546875, 30.46875)))
        l3 = {n: 30.0 for n in L3_CELLS}
        s3 = write_yaml(out / "scenarios_stage3.yaml", stage3_experiments(l3), "dry run")
        n3 = validate(s3, list(stage3_experiments(l3)))
        log(f"dry run ok: stage1 {n1} runs, stage2 {n2} runs, stage3 {n3} runs, total {n1 + n2 + n3}")
        return
    log("25d rerun driver started")
    prices: dict = {}
    t_l3 = threading.Thread(target=run_batch, args=("stage1_l3", STAGE1_L3, s1, 40, status))
    t_l3.start()
    run_batch("stage1_main", STAGE1_MAIN, s1, 22, status)

    t1, r1 = threshold("stage1_main", "frontier_platform_deploy", "platform",
                       lambda o: o["cost"] == B1 and o["policy"]["case"] == "P0_48e")
    t2, r2 = threshold("stage1_main", "frontier_platform_deploy", "platform",
                       lambda o: o["cost"] == B2 and o["policy"]["case"] == "P0_48e")
    prices["platform_deploy_P0"] = dict(B1=t1, B1_proven=(r1 or {}).get("bracket_proven"), B2=t2, B2_proven=(r2 or {}).get("bracket_proven"))
    (OUT / "derived_prices.json").write_text(json.dumps(prices, indent=1))
    log(f"derived platform thresholds: {prices['platform_deploy_P0']}")
    if t1 is None or t2 is None:
        log("ERROR: a B1/B2 P0 platform threshold is missing; stage 2 skipped")
        status["stage2_fixed"] = dict(skipped="missing platform threshold")
    else:
        exps2 = stage2_experiments(t1, t2)
        s2 = write_yaml(OUT / "scenarios_stage2.yaml", exps2, f"derived on 25d: T1 = {t1}, T2 = {t2}")
        run_batch("stage2_fixed", list(exps2), s2, 22, status)

    t_l3.join()
    l3 = {}
    for name, (cost, sunset) in L3_CELLS.items():
        v, r = threshold("stage1_l3", "frontier_l3", "public_min_support",
                         lambda o, c=cost, s=sunset: o["cost"]["tier"] == c["tier"] and o["cost"]["learning"] == c["learning"]
                         and o["public_support"]["sunset_year"] == s)
        l3[name] = v
        prices.setdefault("l3_frontier", {})[name] = dict(required=v, proven=(r or {}).get("bracket_proven"),
                                                          uplift_used=None if v is None else v + 5.0)
    (OUT / "derived_prices.json").write_text(json.dumps(prices, indent=1))
    log(f"derived L3 thresholds: {prices['l3_frontier']}")
    exps3 = stage3_experiments(l3)
    if exps3:
        s3 = write_yaml(OUT / "scenarios_stage3.yaml", exps3, f"derived on 25d: L3 thresholds {l3}")
        run_batch("stage3_l3", list(exps3), s3, 4, status)
    else:
        log("ERROR: no L3 threshold is finite; stage 3 skipped")
        status["stage3_l3"] = dict(skipped="no finite L3 threshold")
    (OUT / "driver_status.json").write_text(json.dumps(dict(status=status, prices=prices,
                                                            finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    log("25d rerun driver finished")


if __name__ == "__main__":
    main(dry="--dry-run" in sys.argv)

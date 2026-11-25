#!/usr/bin/env python
"""Run the annual national central planner for individual IPWR77 modules.

    .venv/bin/python scripts/run_integrated_model.py --policy P0_48e --name central_p0
    .venv/bin/python scripts/run_integrated_model.py --no-smr --policy P0_48e --name no_smr_p0            # counterfactual baseline
    .venv/bin/python scripts/run_integrated_model.py --max-clusters 5 --decision-years 6     # annual rolling smoke run

Overrides of the model section use --set key=value (dotted keys, YAML-parsed values), e.g. --set learning_case=high
--set allowed_tiers=[T1,T2] --set participation.enabled=false (technical optimum without participation constraints).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from smr_dc_learning.integrated import ROOT, resources, runner
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated import policy as pol


def parse_sets(items: list[str]) -> dict:
    """``--set`` overrides; digit path segments become integer keys (see params.parse_set_overrides)."""
    return P.parse_set_overrides(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/integrated/national_demand.yaml")
    ap.add_argument("--policy", default=None, help="policy case id (default: policy_cases.yaml default_case)")
    ap.add_argument("--no-smr", action="store_true", help="no-SMR baseline: every cluster on its outside option / bridge assets")
    ap.add_argument("--name", default=None)
    ap.add_argument("--clusters", default=None, help="comma list of cluster ids")
    ap.add_argument("--max-clusters", type=int, default=None, help="largest N clusters by expected demand in the start year")
    ap.add_argument("--siting-scenario", default=None, help="restrict patch sites to those available in this siting scenario")
    ap.add_argument("--decision-years", type=int, default=None)
    ap.add_argument("--lookahead-years", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], help="model override key=value (dotted keys)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--checkpoint-dir", type=Path, default=None,
                    help="opt in to durable yearly state; first save waits for the complete parallel counterfactual")
    ap.add_argument("--resume", action="store_true",
                    help="resume the last committed year in --checkpoint-dir; identical inputs/configuration/source required")
    a = ap.parse_args()
    if a.resume and a.checkpoint_dir is None:
        ap.error("--resume requires --checkpoint-dir")
    from smr_dc_learning.integrated import solver as sv
    sv.suppress_core_dumps()
    from smr_dc_learning.integrated.demand import load_config
    cfg = load_config(ROOT / a.config)
    overrides = parse_sets(a.set)
    if a.decision_years:
        overrides["decision_years"] = a.decision_years
    if a.lookahead_years is not None:
        overrides["lookahead_years"] = a.lookahead_years
    if a.no_smr:
        overrides["smr_allowed"] = False
    if a.threads is not None:
        overrides.setdefault("solver", {})["threads"] = a.threads
    active = P._deep_update(copy.deepcopy(cfg["model"]), overrides)
    P.validate_active_model_config(active)
    policy_id = a.policy or pol.default_case(ROOT / "config/integrated/policy_cases.yaml")
    run_id = a.name or f"{'no_smr' if a.no_smr else 'central'}_{policy_id.lower()}"
    out = Path(a.out_dir) if a.out_dir else ROOT / "results" / f"integrated_{run_id}"
    with resources.run_guard(active.get("solver", {}), output_dir=out):
        settings = active.get("solver", {})
        requested_threads = settings.get("threads")
        _, threads = sv.size_fan_out(
            1, memory_gb_per_worker=settings.get("run_memory_gb"),
            threads=None if requested_threads in (None, 0) else requested_threads,
            memory_fraction=settings.get("memory_fraction", 0.8), reserve_gb=settings.get("memory_reserve_gb", 100.0),
            memory_limit_gb=settings.get("memory_limit_gb", 400.0),
            solves_per_worker=sv.concurrent_window_solves(active))
        overrides.setdefault("solver", {})["threads"] = threads
        tables = runner.load_tables(cfg)
        res = runner.run_case(cfg, tables, run_id=run_id, out_dir=out, policy_id=policy_id, overrides=overrides,
                              clusters=a.clusters.split(",") if a.clusters else None, max_clusters=a.max_clusters, siting_scenario=a.siting_scenario,
                              checkpoint_dir=a.checkpoint_dir, resume=a.resume,
                              log=lambda m: print(f"[{run_id}] {m}", flush=True))
    print(f"done in {res['wall_seconds']:.0f}s -> {out}")
    for k, v in res["headline"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

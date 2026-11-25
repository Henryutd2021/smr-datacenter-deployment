#!/usr/bin/env python
"""Monte Carlo / Latin-hypercube propagation of the uncertainty priors through the project evaluator (screening stage)
or the central planner (full stage), with common random numbers across policy cases.

    .venv/bin/python scripts/run_integrated_mc.py --stage screening --n-draws 500 --workers 2
    .venv/bin/python scripts/run_integrated_mc.py --stage full --n-draws 16 --workers 2 --set decision_years=5 --set lookahead_years=10

Execution is sequential by default. Explicit workers are capped by admission against the provisional
model.solver.run_memory_gb estimate (the screening stage included) and available host/cgroup memory, with a
reserve (at most 2 on the 64-core workstation at the default estimate; a wider screening fan-out needs
--set solver.run_memory_gb=<measured GiB>).
The run and its children are monitored throughout input loading and execution.
"""
from __future__ import annotations

import argparse
import copy

import yaml

from smr_dc_learning.integrated import ROOT, monte_carlo, runner
from smr_dc_learning.integrated.experiments import _guarded_outputs
from smr_dc_learning.integrated import params as P


def parse_sets(items):
    """``--set`` overrides; digit path segments become integer keys (see params.parse_set_overrides)."""
    return P.parse_set_overrides(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/integrated/national_demand.yaml")
    ap.add_argument("--mc-config", default="config/integrated/mc_national.yaml")
    ap.add_argument("--stage", default=None, choices=["screening", "full"])
    ap.add_argument("--n-draws", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--annual-checkpoints", action="store_true",
                    help="full stage: save committed years per draw/policy and automatically resume matching checkpoints")
    ap.add_argument("--policy-cases", default=None, help="comma list overriding the selected MC configuration")
    ap.add_argument("--name", default=None)
    ap.add_argument("--clusters", default=None, help="explicit optimization subset; national demand is rebuilt before filtering")
    ap.add_argument("--max-clusters", type=int, default=None, help="validation subset, not a national result")
    ap.add_argument("--set", action="append", default=[], help="model override key=value")
    a = ap.parse_args()
    from smr_dc_learning.integrated import solver as sv
    sv.suppress_core_dumps()
    from smr_dc_learning.integrated.demand import load_config
    cfg = load_config(ROOT / a.config)
    mc = P.load_yaml(ROOT / a.mc_config)
    if a.policy_cases:
        mc["policy_cases"] = a.policy_cases.split(",")
    monte_carlo.validate_policy_cases(mc)
    overrides = parse_sets(a.set)
    active = P._deep_update(copy.deepcopy(cfg["model"]), overrides)
    P.validate_active_model_config(active)
    stage = a.stage or mc.get("stage", "screening")
    if a.annual_checkpoints and stage != "full":
        ap.error("--annual-checkpoints requires --stage full")
    out = ROOT / "results" / f"integrated_mc_{a.name or stage}"
    with _guarded_outputs(active.get("solver", {}), out, monte_carlo.MC_GENERATED_OUTPUTS):
        tables = runner.load_tables(cfg)
        if a.clusters or a.max_clusters:
            tables["run_selection"] = dict(clusters=a.clusters.split(",") if a.clusters else None, max_clusters=a.max_clusters)
            mc["run_selection"] = tables["run_selection"]
        res = monte_carlo.run_monte_carlo(cfg, mc, tables, out, overrides=overrides, stage=stage,
                                         n_draws=a.n_draws, workers=a.workers, annual_checkpoints=a.annual_checkpoints)
    print(f"-> {out}")
    for name in ("policy_comparison_quantiles", "policy_success_probability", "sensitivity_rank", "policy_paired_comparison"):
        df = res[name]
        if len(df):
            print(f"\n{name}:")
            print(df.head(30).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Run the experiment matrix (A-Q) and / or the policy frontier (D) as central-planner runs.

    .venv/bin/python scripts/run_integrated_experiments.py --experiments B_planner_variants,C_learning_tiers --workers 2
    .venv/bin/python scripts/run_integrated_experiments.py --frontier --max-clusters 12 --set decision_years=10

Execution is sequential by default. Explicit workers are capped by admission against the provisional
model.solver.run_memory_gb estimate and available host/cgroup memory, with a reserve (at most 2 on the
64-core workstation at the default estimate); without --threads the admitted workers
share the physical cores.
"""
from __future__ import annotations

import argparse
import copy

import yaml

from smr_dc_learning.integrated import ROOT, experiments, runner
from smr_dc_learning.integrated import params as P


def parse_sets(items):
    """``--set`` overrides; digit path segments become integer keys (see params.parse_set_overrides)."""
    return P.parse_set_overrides(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/integrated/national_demand.yaml")
    ap.add_argument("--experiments-config", default="config/integrated/experiments_national.yaml")
    ap.add_argument("--experiments", default=None, help="comma list of experiment names (default: all)")
    ap.add_argument("--frontier", action="store_true", help="also run the policy frontier D")
    ap.add_argument("--policy", default="P0_48e")
    ap.add_argument("--name", default="matrix")
    ap.add_argument("--workers", type=int, default=1, help="default: sequential; explicit fan-out is capped by memory and physical cores")
    ap.add_argument("--threads", type=int, default=None, help="solver threads per worker (default: physical cores // workers)")
    ap.add_argument("--max-clusters", type=int, default=None)
    ap.add_argument("--clusters", default=None)
    ap.add_argument("--set", action="append", default=[], help="common model override key=value")
    a = ap.parse_args()
    from smr_dc_learning.integrated import solver as sv
    sv.suppress_core_dumps()
    from smr_dc_learning.integrated.demand import load_config
    cfg = load_config(ROOT / a.config)
    exps = experiments.load_experiments(ROOT / a.experiments_config)
    common = parse_sets(a.set)
    if a.max_clusters:
        common["_max_clusters"] = a.max_clusters
    if a.clusters:
        common["_clusters"] = a.clusters.split(",")
    active = P._deep_update(copy.deepcopy(cfg["model"]), common)
    P.validate_active_model_config(active)
    out = ROOT / "results" / f"integrated_{a.name}"
    with experiments._guarded_outputs(active.get("solver", {}), out, experiments.MATRIX_GENERATED_OUTPUTS):
        tables = runner.load_tables(cfg)
        df = experiments.run_matrix(cfg, tables, exps, out, names=a.experiments.split(",") if a.experiments else None, base_policy=a.policy,
                                    common_overrides=common, workers=a.workers, threads=a.threads, include_frontier=a.frontier)
    import pandas as pd
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = [c for c in ("experiment", "cell", "gwe_ordered", "gwe_operating_final", "realized_anchor_demand_gw_last", "public_support_cash_busd",
                        "commercialization_success_no_project_support", "buyer_bill_delta_busd", "resource_cost_net_of_service_value_busd", "wall_s") if c in df.columns]
    print(df[cols].to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

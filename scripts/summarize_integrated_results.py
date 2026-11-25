#!/usr/bin/env python
"""Summarise integrated central-planner runs: policy metrics per run, deployment by year / design / state / ISO and the
demand waterfall. Summary tables are written next to the runs under <results>/summary/.

    .venv/bin/python scripts/summarize_integrated_results.py results/integrated_central_p0 results/integrated_no_smr_p0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from smr_dc_learning.integrated import ROOT, summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories")
    ap.add_argument("--config", default="config/integrated/national_demand.yaml")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--year", type=int, default=2040)
    a = ap.parse_args()
    from smr_dc_learning.integrated.demand import load_config
    cfg = load_config(ROOT / a.config)
    d = ROOT / cfg["output"]["processed_dir"]
    sites = pd.read_parquet(d / "smr_candidate_sites.parquet")
    run_dirs = [Path(r) for r in a.runs]
    out = Path(a.out_dir) if a.out_dir else run_dirs[0].parent / "summary"
    out.mkdir(parents=True, exist_ok=True)
    comp = summaries.compare_runs(run_dirs, sites)
    for name, df in comp.items():
        df.to_csv(out / f"{name}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(comp["policy_summary"].to_string(index=False))
    for rd in run_dirs:
        run = summaries.load_run(rd)
        wf = summaries.demand_waterfall(run, a.year)
        wf.to_csv(out / f"demand_waterfall_{rd.name}.csv", index=False)
        for k, df in summaries.deployment_tables(run, sites).items():
            if len(df):
                df.to_csv(out / f"deployment_{k}_{rd.name}.csv", index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

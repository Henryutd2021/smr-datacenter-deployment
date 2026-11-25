"""Run named experiment grids in parallel (config/commercialization/scenarios.yaml).

Example: .venv/bin/python scripts/run_commercialization_experiments.py null_table value --out-dir results/commercialization/exp
Launch long batches detached (setsid nohup ... &); after an interruption, the same command with --resume runs only the
runs without a row in summary.partial.jsonl.
"""
from __future__ import annotations

import argparse
import signal
from pathlib import Path

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.experiments import run_experiments
from smr_dc_learning.integrated.solver import suppress_core_dumps


def _exit(signum, frame) -> None:
    raise SystemExit(128 + signum)          # so that run_experiments records the interruption


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=None, help="requested workers; capped to the physical cores and the memory budget")
    ap.add_argument("--scenarios", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="keep the finished rows of the same plan and run only the others")
    args = ap.parse_args(argv)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) is not signal.SIG_IGN:      # keep nohup's ignored SIGHUP
            signal.signal(sig, _exit)
    suppress_core_dumps()
    df = run_experiments(ROOT, args.experiments, args.out_dir, workers=args.workers, scenarios_path=args.scenarios, resume=args.resume)
    print(df.groupby(["experiment", "status"]).size().to_string())


if __name__ == "__main__":
    main()

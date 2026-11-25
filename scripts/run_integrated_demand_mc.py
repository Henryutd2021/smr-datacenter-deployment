#!/usr/bin/env python
"""Propagate national demand uncertainty only. This is NOT an SMR adoption run."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Set before importing NumPy/SciPy, including when this module is spawned.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS"):
    os.environ[_name] = "1"


def main() -> None:
    from smr_dc_learning.integrated.demand_monte_carlo import run_demand_monte_carlo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", default="config/integrated/national_demand.yaml")
    parser.add_argument("--n-draws", type=int, default=128, help="sampled draws, plus reference draw 0")
    parser.add_argument("--workers", type=int, default=None, help="default min(8, physical cores); capped to available physical cores")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/integrated_demand_mc"))
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--record-sample-size", type=int, default=0, help="fixed project audit sample per successful draw")
    args = parser.parse_args()
    result = run_demand_monte_carlo(
        args.root, args.config, n_draws=args.n_draws, workers=args.workers,
        out_dir=args.out_dir, seed=args.seed, record_sample_size=args.record_sample_size,
    )
    meta = result["metadata"]
    print(f"National demand uncertainty only, NOT SMR adoption. "
          f"Completed {meta['n_completed']}/{meta['n_total_draws']}; failed {meta['n_failed']}.")
    print(result["convergence"].to_string(index=False))
    print(f"Outputs: {(args.root / args.out_dir).resolve()}")


if __name__ == "__main__":
    main()

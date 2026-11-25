"""Report manufacturing use, regional grid delivery, LEU demand and recorded funding need.

Reads a saved commercialization run; writes annual_constraints.csv and diagnostics.json.
This is a post-run diagnostic and never solves a model or adds supply/financing constraints.

Example:
  .venv/bin/python scripts/analyze_commercialization_constraints.py \
      --run-dir results/commercialization/example --out-dir results/diagnostics/example
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.diagnostics import analyze_run


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root for the frozen inputs")
    args = parser.parse_args(argv)
    meta = analyze_run(args.root, args.run_dir, args.out_dir)
    print(json.dumps({k: meta[k] for k in ("status", "manufacturing", "fuel", "funding")}, indent=2))


if __name__ == "__main__":
    main()

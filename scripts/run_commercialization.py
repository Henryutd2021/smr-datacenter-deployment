"""Run the SMR commercialization model for one scenario.

Example:
  .venv/bin/python scripts/run_commercialization.py --out-dir results/commercialization/central
  ... --lens market --set policy.case=P1_no_support --set wtp.clean_value_usd_per_mwh.clean_buyer=30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.config import LENSES, load_config, parse_set
from smr_dc_learning.commercialization.runner import run
from smr_dc_learning.integrated.solver import suppress_core_dumps

HEADLINE = ("lens", "policy", "status", "objective_usd", "total_modules", "criterion_passed", "takeoff_year")   # the rest: summary.json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None, help="base config (default config/commercialization/base.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. cost.tier=low")
    ap.add_argument("--lens", choices=LENSES, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    overrides = parse_set(args.set)
    if args.lens:
        overrides["lens"] = args.lens
    cfg = load_config(args.config, overrides)
    suppress_core_dumps()
    summary = run(ROOT, cfg, args.out_dir)
    print(json.dumps({k: summary.get(k) for k in HEADLINE}, indent=1, default=str))


if __name__ == "__main__":
    main()

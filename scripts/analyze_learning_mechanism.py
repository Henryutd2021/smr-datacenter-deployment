"""Learning-mechanism analysis: cost decomposition, price vs volume, prices at scale and limits, required learning rates.

The learning cases (learning_analysis.DEFAULT_CASES) are absolute: each fixes every cost.learning key a
case varies, so --set cost.learning.* is rejected. cost.tier and the plant, delivery and manufacturing settings apply to
every table, and so do finance.tail_price_factor, the standby charge and finance.spend_profile; WACC and contract length
come from the four finance variants (finance.wacc, contract_years and max_merchant_share have no effect). Prices come on
three bases (plant_bus, delivered_grid, delivered_colo, on-time delivery); the delivered bases use the model's own tail
price unless --tail-price is given. The willingness-to-pay reference levels recorded in run_meta.json (wtp_levels) are
the model's MW-weighted p50 and p90 of the full willingness to pay at arrival (learning_analysis.wtp_reference_levels)
unless --wtp is given. The run writes the four tables, config.yaml and run_meta.json.

Example:
  .venv/bin/python scripts/analyze_learning_mechanism.py --out-dir results/commercialization/learning
"""
from __future__ import annotations

import argparse
from pathlib import Path

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.config import load_config, parse_set
from smr_dc_learning.commercialization.learning_analysis import HEADLINE_VARIANT, run_analysis


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="config overrides outside cost.learning (the cases fix the learning block)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--wtp", action="append", default=[], metavar="LABEL=USD_PER_MWH",
                    help="reference willingness-to-pay levels recorded in run_meta.json (delivered prices; default: the model's "
                         "p50/p90 willingness to pay at arrival)")
    ap.add_argument("--tail-price", type=float, default=None, metavar="USD_PER_MWH",
                    help="tail and merchant price of the delivered bases (default: the model's own, tail_price_factor x wholesale)")
    args = ap.parse_args(argv)
    cfg = load_config(overrides=parse_set(args.set))
    levels = {k: float(v) for k, _, v in (item.rpartition("=") for item in args.wtp)}
    res = run_analysis(ROOT, cfg, args.out_dir, wtp_levels=levels, tail_price=args.tail_price)
    scale = res["prices_at_scale"]
    sub = scale[(scale.variant == HEADLINE_VARIANT) & (scale.basis == "delivered_grid")].drop(columns=["basis", "variant"])
    print(f"delivered_grid (on-time delivery), {HEADLINE_VARIANT}, tail {res['tail_price']:.1f} USD/MWh "
          "(2024 USD/MWh; limit NaN = no capital-cost floor)")
    print(sub.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()

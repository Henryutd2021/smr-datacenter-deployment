#!/usr/bin/env python
"""Build analysis-ready inputs under data/processed (sites, price contract, mapping, design table)."""
from __future__ import annotations

import argparse
from pathlib import Path

from smr_dc_learning.data import site_inputs as inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--reference-lmp-parquet", default=None)
    a = ap.parse_args()
    paths = inputs.InputPaths.default(a.root, out_dir=a.out_dir, reference_lmp_parquet=a.reference_lmp_parquet)
    frames = inputs.build_all(paths)
    for k, v in frames.items():
        print(f"{k}: {len(v)} rows")
    s = frames["sites"]
    print(s.groupby("region").agg(n=("site_id", "size")).to_string())
    print(frames["design_cost_table"].round(4).to_string())


if __name__ == "__main__":
    main()

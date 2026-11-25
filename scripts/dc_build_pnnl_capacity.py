#!/usr/bin/env python3
"""Build capacity evidence and estimates for every PNNL IM3 atlas object.

Writes data/processed/datacenter_capacity_2026-09-25/ (default; --out for another release): pnnl_capacity.csv, pnnl_groups.csv, candidate and
ledger audit tables, estimation model/validation and checked source/output provenance.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smr_dc_learning.datacenters import pnnl_table, sources
from smr_dc_learning.integrated.schema import BuildMeta

OUT = ROOT / "data/processed/datacenter_capacity_2026-09-25"


def _rel(path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--no-prior", action="store_true", help="ignore the 2026-09-08 verified registry rows"
    )
    args = ap.parse_args()
    res = pnnl_table.build(include_prior=not args.no_prior)
    checks = pnnl_table.validate(res)
    pnnl_table.write_outputs(res, args.out, checks)
    if not checks["passed"]:
        raise ValueError(f"PNNL capacity validation failed: {checks}")
    output_names = (
        "pnnl_capacity.csv", "pnnl_groups.csv", "pnnl_match_candidates.csv",
        "pnnl_observation_ledger.csv", "estimation_training_pairs.csv",
        "estimation_validation.csv", "estimation_model.json", "validation.json",
    )
    BuildMeta(
        name="pnnl_capacity",
        inputs={**sources.ledger_input_paths(include_prior=not args.no_prior),
                "pnnl_atlas": sources.PNNL_GPKG, "iso_regions": sources.ISO_GEOJSON},
        outputs={name: args.out / name for name in output_names},
        source_files=["scripts/dc_build_pnnl_capacity.py", "src/smr_dc_learning/data/atlas.py",
                      "src/smr_dc_learning/integrated/schema.py", *[
            f"src/smr_dc_learning/datacenters/{name}.py"
            for name in ("sources", "geo", "text", "matching", "estimation", "pnnl_table")
        ]],
        parameters={"include_prior_verified_evidence": not args.no_prior},
        row_counts={"objects": len(res["table"]), "groups": len(res["groups"]),
                    "ledger": len(res["ledger"]), "training_pairs": len(res["pairs"])},
        rebuild_command=shlex.join([".venv/bin/python", "scripts/dc_build_pnnl_capacity.py", "--out", _rel(args.out)]
                                  + (["--no-prior"] if args.no_prior else [])),
    ).write(args.out / "build_meta.json", ROOT)
    t = res["table"]
    print("objects:", len(t))
    print("tiers:", t["capacity_tier"].value_counts().to_dict())
    print("confidence:", t["match_confidence"].value_counts(dropna=False).to_dict())
    print("sources:", t["match_source"].value_counts(dropna=False).to_dict())
    print("validation:", json.dumps(checks))
    print("density model:", json.dumps(res["meta"]["density_model"], default=float)[:600])
    print("loo:", json.dumps(res["meta"]["loo_summary"], default=float)[:600])
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

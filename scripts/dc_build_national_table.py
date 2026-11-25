#!/usr/bin/env python3
"""Build the national data-center inventory on the Cleanview backbone.

Requires a verified PNNL capacity build. Writes inventory and checked source/output provenance.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smr_dc_learning.datacenters import national, sources
from smr_dc_learning.integrated.schema import BuildMeta, validate_build_meta

OUT = ROOT / "data/processed/datacenter_national_2026-09-25b"
PNNL = ROOT / "data/processed/datacenter_capacity_2026-09-25/pnnl_capacity.csv"
CORRECTIONS = ROOT / "data/inputs/datacenters/evidence/national_table_corrections.csv"

COLUMNS = [
    "row_id",
    "source_record_id",
    "in_cleanview",
    "appended_from",
    "row_role",
    "name",
    "operator_canon",
    "operator_source",
    "operator_class",
    "facility_type",
    "state",
    "county",
    "city",
    "lat",
    "lon",
    "coord_source",
    "coord_kind",
    "coordinate_precision",
    "status",
    "status_group",
    "status_conflict",
    "linked_statuses",
    "year_operational",
    "year_expected",
    "capacity_mw",
    "capacity_basis",
    "capacity_source",
    "capacity_alternatives",
    "facility_mw_harmonised",
    "it_mw_harmonised",
    "harmonisation_rule",
    "sqft",
    "sqft_source",
    "campus_id",
    "campus_name",
    "campus_n_rows",
    "campus_capacity_mw",
    "campus_capacity_complete",
    "in_pnnl",
    "pnnl_keys",
    "linked_computeatlas",
    "linked_servercountry",
    "linked_aterio",
    "linked_epoch",
    "linked_primary",
    "merged_record_ids",
    "url",
    "notes",
]


def _rel(path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pnnl", type=Path, default=PNNL, help="verified pnnl_capacity.csv of the capacity build to use")
    ap.add_argument("--corrections", type=Path, default=CORRECTIONS,
                    help="curated corrections: duplicate / not-load / cancelled removals and capacity / status edits")
    args = ap.parse_args()
    pnnl_path = Path(args.pnnl)
    pnnl_meta = pnnl_path.parent / "build_meta.json"
    validate_build_meta(pnnl_meta, ROOT)
    ledger = sources.load_ledger(include_prior=False)
    pnnl = pd.read_csv(pnnl_path, low_memory=False)
    corrections = pd.read_csv(args.corrections, dtype=str, keep_default_na=False).replace("", None)
    corrections["new_capacity_mw"] = pd.to_numeric(corrections["new_capacity_mw"])
    res = national.build_national(ledger, pnnl, corrections)
    n_cv = int((ledger["source"] == "cleanview").sum())
    checks = national.validate_national(res, n_cv)
    if not checks["passed"]:
        raise ValueError(f"national capacity validation failed: {checks}")
    args.out.mkdir(parents=True, exist_ok=True)
    t = res["table"].reindex(columns=COLUMNS)
    t.to_csv(args.out / "us_datacenters_clean.csv", index=False, encoding="utf-8-sig")
    res["campus"].to_csv(args.out / "us_datacenter_campuses.csv", index=False, encoding="utf-8-sig")
    res["links"].to_csv(args.out / "national_links.csv", index=False, encoding="utf-8-sig")
    res["removed"][
        ["source_record_id", "name", "state", "status", "capacity_mw", "removal_reason"]
    ].to_csv(args.out / "national_removed_rows.csv", index=False, encoding="utf-8-sig")
    res["suppressed"].to_csv(args.out / "national_suppressed_rows.csv", index=False, encoding="utf-8-sig")
    national.cross_source_near_duplicates(res["table"]).to_csv(
        args.out / "national_residual_near_duplicates.csv", index=False, encoding="utf-8-sig")
    at = ledger[(ledger["source"] == "aterio") & (ledger["status"] == "operating")]
    linked = set(res["links"].loc[res["links"]["source"] == "aterio", "obs_id"])
    at[~at["obs_id"].isin(linked)][
        ["source_record_id", "name", "operator_canon", "state", "sqft", "capacity_mw", "quality"]
    ].to_csv(args.out / "aterio_unlinked_active.csv", index=False, encoding="utf-8-sig")
    (args.out / "validation.json").write_text(json.dumps(checks, indent=2))
    output_names = (
        "us_datacenters_clean.csv", "us_datacenter_campuses.csv", "national_links.csv",
        "national_removed_rows.csv", "national_suppressed_rows.csv", "national_residual_near_duplicates.csv",
        "aterio_unlinked_active.csv", "validation.json",
    )
    BuildMeta(
        name="national_capacity",
        inputs={**sources.ledger_input_paths(include_prior=False), "pnnl_capacity": pnnl_path,
                "national_table_corrections": args.corrections},
        dependencies={"pnnl_capacity": pnnl_meta},
        outputs={name: args.out / name for name in output_names},
        source_files=["scripts/dc_build_national_table.py", "src/smr_dc_learning/integrated/schema.py", *[
            f"src/smr_dc_learning/datacenters/{name}.py"
            for name in ("sources", "geo", "text", "matching", "national", "pnnl_table")
        ]],
        row_counts={"facilities": len(t), "campuses": len(res["campus"]),
                    "links": len(res["links"]), "suppressed_appended_rows": len(res["suppressed"]),
                    "curated_corrections_applied": res["curated_corrections"]},
        rebuild_command=shlex.join([".venv/bin/python", "scripts/dc_build_national_table.py", "--pnnl", _rel(pnnl_path),
                                    "--corrections", _rel(args.corrections), "--out", _rel(args.out)]),
    ).write(args.out / "build_meta.json", ROOT)
    print(
        "rows:",
        len(t),
        "cleanview kept:",
        int(t["in_cleanview"].sum()),
        "appended:",
        t["appended_from"].value_counts().to_dict(),
    )
    print(
        "removed:", res["removed"]["removal_reason"].str.split(":").str[0].value_counts().to_dict()
    )
    print("suppressed appended rows:", res["suppressed"]["reason"].value_counts().to_dict())
    print("status:", t["status_group"].value_counts().to_dict())
    print(
        "operator known:",
        round(t["operator_canon"].notna().mean(), 3),
        " capacity known:",
        round(t["capacity_mw"].notna().mean(), 3),
        " coords:",
        t["coordinate_precision"].value_counts().to_dict(),
    )
    print("links by source:", res["links"]["source"].value_counts().to_dict())
    print("in_pnnl:", int(t["in_pnnl"].sum()), " campuses:", t["campus_id"].nunique())
    print("validation:", json.dumps(checks))
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

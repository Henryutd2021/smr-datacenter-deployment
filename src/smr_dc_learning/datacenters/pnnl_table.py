"""Assemble the final PNNL capacity table: matching + estimates + harmonisation + validation."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import estimation, geo, matching, sources

# design PUE by operator class used only for the harmonised columns
CLASS_PUE = {
    "hyperscale": 1.2,
    "ai_campus": 1.2,
    "wholesale": 1.3,
    "retail_colo": 1.5,
    "enterprise": 1.5,
    "public": 1.5,
    "crypto": 1.1,
    "unknown": 1.4,
}
IT_BASES = {"critical_it", "critical_power"}

FINAL_COLUMNS = [
    "key",
    "layer",
    "id",
    "name",
    "operator",
    "operator_canon",
    "operator_class",
    "ref",
    "codes",
    "state_abb",
    "county",
    "iso",
    "lat",
    "lon",
    "sqft",
    "area_kind",
    "group_id",
    "group_role",
    "group_n_objects",
    "group_name",
    "group_footprint_sqft",
    "capacity_mw",
    "capacity_basis",
    "capacity_bound",
    "capacity_tier",
    "match_confidence",
    "match_source",
    "match_record_id",
    "match_obs_id",
    "match_name",
    "match_scope",
    "match_score",
    "match_distance_km",
    "match_operator_relation",
    "match_name_sim",
    "allocation_method",
    "group_capacity_mw",
    "group_capacity_tier",
    "group_capacity_source",
    "group_capacity_status",
    "group_reconciliation",
    "group_member_sum_mw",
    "group_inside_source_sum_mw",
    "group_inside_planned_sum_mw",
    "estimate_low_mw",
    "estimate_high_mw",
    "estimate_method",
    "density_pool",
    "density_mw_per_sqft",
    "peer_n",
    "area_used_sqft",
    "facility_mw_harmonised",
    "it_mw_harmonised",
    "harmonisation_rule",
    "capacity_it_mw_source",
    "status",
    "status_source",
    "status_note",
    "source_url",
    "exclude_from_analysis",
    "exclusion_reason",
    "parent_key",
    "notes",
]

NOT_DC_KEYS = {
    # identified as not a data center in the atlas (retained, capacity blank)
    "point:07578821329": "process service office (not a data center)",
    "point:10567817971": "university library computer lab (not a data center)",
}


def harmonise(row) -> tuple[float, float, str]:
    cap = row["capacity_mw"]
    if cap is None or (isinstance(cap, float) and math.isnan(cap)):
        return math.nan, math.nan, "no_capacity"
    cap = float(cap)
    pue = CLASS_PUE.get(row["operator_class"], 1.4)
    basis = row["capacity_basis"]
    if basis in IT_BASES:
        return cap * pue, cap, f"it_basis_x_pue_{pue}"
    return cap, cap / pue, f"facility_basis_div_pue_{pue}"


def build(cfg: matching.MatchConfig | None = None, include_prior: bool = True):
    """Run the whole task-1 pipeline. Returns dict of DataFrames / dicts ready to be written."""
    objects = sources.build_pnnl_groups(sources.load_pnnl_objects())
    ledger = sources.load_ledger(include_prior=include_prior)
    table, groups, cands = matching.run_matching(objects, ledger, cfg)

    # ISO region of every object
    iso = sources.load_iso()
    table["iso"] = geo.assign_polygon_attribute(
        table["lat"].to_numpy(), table["lon"].to_numpy(), iso, "iso"
    )

    # not-a-data-center objects keep their record and no capacity
    table["exclude_from_analysis"] = table["key"].isin(NOT_DC_KEYS)
    table["exclusion_reason"] = table["key"].map(NOT_DC_KEYS)
    for k in NOT_DC_KEYS:
        i = table.index[table["key"] == k]
        table.loc[i, ["capacity_mw", "capacity_tier", "match_source", "allocation_method"]] = [
            np.nan,
            "X_not_dc",
            None,
            None,
        ]

    # points inside a mapped building / campus polygon are duplicate references of that object
    dup = table[(table["group_role"] == "member_point") & ~table["exclude_from_analysis"]]
    parent_cap = table.set_index("key")["capacity_mw"]
    for i, r in dup.iterrows():
        pk = r["parent_key"] if isinstance(r["parent_key"], str) else None
        table.at[i, "exclude_from_analysis"] = True
        table.at[i, "exclusion_reason"] = (
            f"point inside {pk}: same facility, capacity carried by the polygon object"
        )
        table.at[i, "capacity_tier"] = "D_duplicate_of_parent"
        table.at[i, "allocation_method"] = "parent_object_value"
        table.at[i, "match_source"] = "parent_object"
        table.at[i, "capacity_mw"] = parent_cap.get(pk, np.nan)
    # tier C estimates for everything still empty
    table["capacity_mw"] = pd.to_numeric(table["capacity_mw"], errors="coerce")
    pairs = estimation.training_pairs(table)
    model = estimation.fit_density(pairs)
    loo = estimation.loo_validation(pairs)
    coverage = estimation.fit_campus_coverage(objects)
    peers = estimation.class_peers(table)
    unmatched = table[
        table["capacity_tier"].isna()
        | ((table["capacity_tier"] == "D_duplicate_of_parent") & table["capacity_mw"].isna())
    ]
    est = estimation.estimate_unmatched(unmatched, model, coverage, peers).set_index("key")
    for col in (
        "estimate_low_mw",
        "estimate_high_mw",
        "estimate_method",
        "density_pool",
        "density_mw_per_sqft",
        "peer_n",
        "area_used_sqft",
    ):
        table[col] = np.nan if col not in ("estimate_method", "density_pool") else None
    for k, r in est.iterrows():
        i = table.index[table["key"] == k][0]
        table.at[i, "capacity_mw"] = r["estimate_mw"]
        table.at[i, "capacity_basis"] = (
            "estimate_area" if r["capacity_tier"] == "C_area" else "estimate_peer"
        )
        table.at[i, "capacity_bound"] = "scenario_estimate"
        table.at[i, "capacity_tier"] = r["capacity_tier"]
        table.at[i, "match_source"] = "area_or_peer_estimate"
        table.at[i, "allocation_method"] = r["estimate_method"]
        for col in (
            "estimate_low_mw",
            "estimate_high_mw",
            "estimate_method",
            "density_pool",
            "density_mw_per_sqft",
            "peer_n",
            "area_used_sqft",
        ):
            table.at[i, col] = r[col]

    parent_cap = table.set_index("key")["capacity_mw"]
    for i, r in table[table["capacity_tier"] == "D_duplicate_of_parent"].iterrows():
        if pd.isna(r["capacity_mw"]) and isinstance(r["parent_key"], str):
            table.at[i, "capacity_mw"] = parent_cap.get(r["parent_key"], np.nan)
            table.at[i, "capacity_basis"] = table.set_index("key")["capacity_basis"].get(
                r["parent_key"]
            )
    # status defaults and notes
    table["status_note"] = None
    no_status = table["status"].isna() | (table["status"] == "unknown")
    table.loc[no_status, "status"] = "existing_mapped_status_unverified"
    table.loc[no_status, "status_source"] = "pnnl_atlas_mapped_object"
    flagged = table["status"].isin(["planned", "under_construction", "cancelled", "on_hold"])
    table.loc[flagged, "status_note"] = (
        "source status refers to the matched record; the object itself is mapped in the 2026-02 atlas"
    )

    # harmonised columns
    harm = table.apply(harmonise, axis=1, result_type="expand")
    table["facility_mw_harmonised"], table["it_mw_harmonised"], table["harmonisation_rule"] = (
        harm[0],
        harm[1],
        harm[2],
    )
    table.loc[table["exclude_from_analysis"], ["facility_mw_harmonised", "it_mw_harmonised"]] = (
        np.nan
    )

    table["codes"] = table["codes"].map(
        lambda c: "|".join(c) if isinstance(c, (list, tuple)) else c
    )
    table["notes"] = table["match_notes"]
    out = table.reindex(columns=FINAL_COLUMNS)
    meta = {
        "density_model": model,
        "campus_coverage": coverage,
        "class_peers": peers,
        "loo_summary": _loo_summary(loo),
        "n_training_pairs": len(pairs),
        "n_training_outliers": int(pairs["ratio_outlier"].sum()) if len(pairs) else 0,
    }
    return {
        "table": out,
        "groups": groups,
        "candidates": cands,
        "ledger": ledger,
        "pairs": pairs,
        "loo": loo,
        "meta": meta,
        "objects": objects,
    }


def _loo_summary(loo: pd.DataFrame) -> dict:
    if loo.empty:
        return {}
    out = {
        "all": {
            "n": len(loo),
            "mape_median": float(loo["abs_pct_error"].median()),
            "mape_mean": float(loo["abs_pct_error"].mean()),
            "within_50pct": float((loo["abs_pct_error"] <= 0.5).mean()),
        }
    }
    for cls, sub in loo.groupby("operator_class"):
        out[cls] = {
            "n": len(sub),
            "mape_median": float(sub["abs_pct_error"].median()),
            "within_50pct": float((sub["abs_pct_error"] <= 0.5).mean()),
        }
    return out


def validate(res: dict) -> dict:
    t, g = res["table"], res["groups"]
    checks = {}
    checks["row_count_1474"] = len(t) == 1474
    checks["keys_unique"] = bool(t["key"].is_unique)
    checks["every_object_has_tier"] = bool(t["capacity_tier"].notna().all())
    dc = t[~t["exclude_from_analysis"]]
    checks["every_dc_object_has_positive_capacity"] = bool(
        (pd.to_numeric(dc["capacity_mw"]) > 0).all()
    )
    checks["no_capacity_on_not_dc"] = bool(
        t.loc[t["capacity_tier"] == "X_not_dc", "capacity_mw"].isna().all()
    )
    checks["duplicate_points_excluded"] = bool(
        t.loc[t["capacity_tier"] == "D_duplicate_of_parent", "exclude_from_analysis"].all()
    )
    ab = t[t["capacity_tier"].str.startswith(("A_", "B_"), na=False)]
    checks["ab_rows_have_source"] = bool(ab["match_source"].notna().all())
    est = t[t["capacity_tier"].str.startswith("C_", na=False)]
    checks["estimate_bounds_ordered"] = bool(
        (
            (est["estimate_low_mw"] <= est["capacity_mw"] + 1e-9)
            & (est["capacity_mw"] <= est["estimate_high_mw"] + 1e-9)
        ).all()
    )
    # allocation shares add up to the group total where every member is an allocated share
    ok = True
    for gid, sub in t[t["capacity_tier"] == "B_campus_alloc"].groupby("group_id"):
        members = t[
            (t["group_id"] == gid)
            & (t["layer"] != "campus")
            & ~t["exclude_from_analysis"].astype(bool)
        ]
        tot = float(members["group_capacity_mw"].iloc[0])
        own = members[members["capacity_tier"] != "B_campus_alloc"]["capacity_mw"].sum()
        share = sub["capacity_mw"].sum()
        if tot > own and abs((own + share) - tot) > 1e-3 * max(tot, 1):
            ok = False
    checks["allocation_shares_sum_to_group_total"] = ok
    checks["group_ids_cover_all_objects"] = bool(set(t["group_id"]) == set(g["group_id"]))
    checks["harmonised_positive"] = bool((dc["facility_mw_harmonised"] > 0).all())
    checks["passed"] = all(v for k, v in checks.items())
    return checks


def write_outputs(res: dict, out_dir, checks: dict):
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res["table"].to_csv(out / "pnnl_capacity.csv", index=False, encoding="utf-8-sig")
    res["groups"].to_csv(out / "pnnl_groups.csv", index=False, encoding="utf-8-sig")
    res["candidates"].to_csv(out / "pnnl_match_candidates.csv", index=False, encoding="utf-8-sig")
    res["ledger"].drop(columns=[c for c in ("obs_index",) if c in res["ledger"].columns]).to_csv(
        out / "pnnl_observation_ledger.csv", index=False, encoding="utf-8-sig"
    )
    res["pairs"].to_csv(out / "estimation_training_pairs.csv", index=False, encoding="utf-8-sig")
    res["loo"].to_csv(out / "estimation_validation.csv", index=False, encoding="utf-8-sig")
    (out / "estimation_model.json").write_text(json.dumps(res["meta"], indent=2, default=float))
    (out / "validation.json").write_text(json.dumps(checks, indent=2))

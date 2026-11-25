#!/usr/bin/env python
"""Reproduce demand-group geometry, screening and fixed-delivery diagnostics.

Usage: .venv/bin/python scripts/audit_demand_groups.py
The radius variants rebuild demand membership and accounting only. They do not
rebuild candidate sites, delivery graphs or solve the national investment model.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from smr_dc_learning.integrated.demand_groups import (
    _unlocked_existing,
    aggregate_grouped_demand,
    build_demand_groups,
    load_reachability_universe,
)
from smr_dc_learning.integrated.group_validation import (
    disaggregate_fixed_deliveries,
    synthetic_price_comparison,
)

ROOT = Path(__file__).resolve().parents[1]


def _coverage(groups, subloads, group_years, year, candidates=None):
    """Screening coverage at ``year``; 'physical' = every located unit that may hold SMR edges."""
    physical = groups[
        groups.model_eligible.astype(bool) & ~groups.group_kind.eq("regional_residual")
    ]
    ids = (
        set(physical.loc[physical.is_smr_candidate, "demand_group_id"])
        if candidates is None
        else set(candidates)
    )
    snapshot = group_years[group_years.year.eq(year)]
    physical_load = float(
        snapshot.loc[
            snapshot.demand_group_id.isin(physical.demand_group_id), "serviceable_expected_mw"
        ].sum()
    )
    covered = float(
        snapshot.loc[snapshot.demand_group_id.isin(ids), "serviceable_expected_mw"].sum()
    )
    by_kind = groups[groups.demand_group_id.isin(ids)].group_kind.value_counts().to_dict()
    return dict(
        year=year,
        n_groups=len(groups),
        n_physical_groups=len(physical),
        n_subloads=len(subloads),
        n_candidate_groups=len(ids),
        n_candidate_subloads=int(subloads.demand_group_id.isin(ids).sum()),
        candidate_groups_by_evidence_class=by_kind,
        max_enclosing_radius_km=float(physical.enclosing_radius_km.max()),
        max_pairwise_distance_km=float(physical.max_pairwise_distance_km.max()),
        national_demand_expected_mw=float(snapshot.demand_expected_mw.sum()),
        physical_serviceable_expected_mw=physical_load,
        candidate_serviceable_expected_mw=covered,
        candidate_share_of_physical_serviceable_load=covered / physical_load
        if physical_load
        else 0.0,
    )


def _snapshot_disaggregation(
    folder, cfg, ledger, cohorts, mapping, groups, subloads, panel, year, fraction, out
):
    edge_file = folder / "delivery_edges.parquet"
    scope = dict(
        scope="fixed_delivery_back_allocation_to_original_receiving_nodes",
        source_demand_year=year,
        requested_fraction_of_serviceable_load=fraction,
        limitations=[
            "No within-source-node facility allocation is inferred.",
            "No site generation, actual substation capacity, shared network capacity "
            "or investment timing is validated.",
            "Deliveries are hypothetical audit inputs, "
            "not the result of a national optimal investment plan.",
        ],
    )
    if not edge_file.exists():
        return dict(status="not_run_delivery_edges_missing", **scope)
    edges = pd.read_parquet(edge_file)
    if not {"center_distance_km", "member_radius_km", "distance_km"} <= set(edges):
        raise ValueError(
            "Fixed-delivery audit requires rebuilt edges with conservative all-member bounds"
        )
    candidates = set(groups.loc[groups.is_smr_candidate, "demand_group_id"])
    wanted = set(subloads.loc[subloads.demand_group_id.isin(candidates), "cluster_id"])
    eligible = edges[
        edges.eligible_main_case.astype(bool)
        & edges.cluster_id.isin(wanted)
        & ~edges.delivery_tier.eq("T4")
    ].copy()
    # Coverage is certified either by the exact distance to the farthest member (distance_basis farthest_member,
    # never above the circle bound) or by centre distance + member radius.
    bound = eligible.center_distance_km + eligible.member_radius_km
    basis = eligible["distance_basis"] if "distance_basis" in eligible else pd.Series("center_plus_radius", index=eligible.index)
    exact = basis.eq("farthest_member")
    if ((~exact & ((bound - eligible.distance_km).abs() > 1e-6))
            | (exact & (eligible.distance_km > bound + 1e-6))).any():
        raise ValueError("Edge distance does not certify full group-member coverage")
    tiers = cfg["edges"]["tiers"]
    for row in eligible.itertuples():
        if row.distance_km > float(tiers[row.delivery_tier]["max_distance_km"]) + 1e-6:
            raise ValueError("Selected edge exceeds the physical tier's all-member distance bound")
    # A single graph edge is a reproducible witness per subload, not a claim of
    # independent site/network capacity across all requested deliveries.
    chosen = eligible.sort_values(["cluster_id", "distance_km", "edge_id"]).drop_duplicates(
        "cluster_id"
    )
    source = ledger[ledger.year.eq(year)].copy()
    source["existing_unlocked_mw"] = _unlocked_existing(source, cohorts, cfg)
    source = source.rename(columns={"cluster_id": "source_cluster_id"})
    snapshot = panel[panel.year.eq(year)].set_index("cluster_id")
    candidate_target = fraction * float(
        snapshot.loc[snapshot.index.isin(wanted), "serviceable_expected_mw"].sum()
    )
    edge_supported_target = fraction * float(
        snapshot.loc[snapshot.index.isin(chosen.cluster_id), "serviceable_expected_mw"].sum()
    )
    records = []
    for edge in chosen.itertuples():
        desired = fraction * float(snapshot.loc[edge.cluster_id, "serviceable_expected_mw"])
        # edge_capacity_mw is an input proxy upper bound; it is not measured
        # hosting capacity. The haircut is applied once to delivered power.
        proxy_cap = float(edge.edge_capacity_mw) * float(edge.deliverability_haircut)
        amount = min(desired, proxy_cap)
        if amount > 1e-9:
            records.append(
                dict(
                    edge_id=edge.edge_id, cluster_id=edge.cluster_id, year=year, delivery_mw=amount
                )
            )
    deliveries = pd.DataFrame(records, columns=["edge_id", "cluster_id", "year", "delivery_mw"])
    support = chosen[["edge_id", "cluster_id"]].merge(
        mapping[["source_cluster_id", "cluster_id"]], on="cluster_id", validate="one_to_many"
    )[["edge_id", "source_cluster_id"]]
    result = disaggregate_fixed_deliveries(deliveries, source, mapping, support)
    result.pop("allocations").to_csv(out / "fixed_delivery_allocations.csv", index=False)
    deliveries.to_csv(out / "fixed_delivery_requests.csv", index=False)
    return dict(
        **result,
        **scope,
        n_physical_edges=len(eligible),
        n_candidate_subloads=len(wanted),
        n_candidate_subloads_with_edge=len(chosen),
        n_positive_requested_subloads=len(deliveries),
        candidate_target_before_edge_coverage_or_proxy_caps_mw=candidate_target,
        target_with_at_least_one_edge_before_proxy_caps_mw=edge_supported_target,
        reduction_due_to_selected_edge_proxy_cap_mw=edge_supported_target - result["requested_mw"],
        unlocked_existing_source_mw=float(source.existing_unlocked_mw.sum()),
        support_basis="existing_conservative_all_group_members_edge_geometry_and_electrical_partition",
    )


def audit(folder, out, *, year=2050, delivery_fraction=0.75):
    if not 0 <= delivery_fraction <= 1:
        raise ValueError("Delivery fraction must lie between zero and one")
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((folder / "build_config.yaml").read_text())
    names = [
        "full_demand_ledger",
        "full_supply_cohorts",
        "full_outside_price_paths",
        "demand_inventory_members",
        "demand_group_mapping",
        "demand_groups",
        "demand_subloads",
        "demand_group_years",
        "demand_group_reconciliation",
        "anchor_demand",
    ]
    frames = {name: pd.read_parquet(folder / f"{name}.parquet") for name in names}
    ledger, cohorts, prices = (
        frames[name]
        for name in ("full_demand_ledger", "full_supply_cohorts", "full_outside_price_paths")
    )
    groups, subloads, gy = (
        frames[name] for name in ("demand_groups", "demand_subloads", "demand_group_years")
    )
    if year not in set(ledger.year):
        raise ValueError(f"Audit year {year} is absent from the full demand ledger")
    mapping = frames["demand_group_mapping"]
    if mapping.source_cluster_id.duplicated().any() or set(mapping.source_cluster_id) != set(
        ledger.cluster_id
    ):
        raise ValueError("Demand-group mapping is not exhaustive and unique")
    if frames["demand_group_reconciliation"].absolute_error_mw.max() > 1e-6:
        raise ValueError("Saved group reconciliation exceeds tolerance")
    components = [column for column in gy if column.endswith("_mw")]
    grouped_years = gy.merge(
        groups[["demand_group_id", "group_kind"]], on="demand_group_id", validate="many_to_one"
    )
    annual_components = grouped_years.groupby(["year", "group_kind"], as_index=False)[
        components
    ].sum()
    annual_components.to_csv(out / "demand_components_by_year.csv", index=False)
    market_file = folder / "demand_smr_market_by_evidence.parquet"
    if market_file.exists():
        market = pd.read_parquet(market_file)
        market[market.year.isin([2030, 2040, 2050])].to_csv(
            out / "smr_market_by_evidence_class.csv", index=False
        )
    threshold_rows = []
    for threshold in (50, 75, 100, 150):
        # Same gates as the default screen except the threshold (allowed class, effective tier).
        candidates = groups.loc[
            groups.evidence_class_allowed.astype(bool)
            & groups.effective_delivery_tier.astype(bool)
            & groups.sustained_expected_mw.ge(threshold),
            "demand_group_id",
        ]
        threshold_rows.append(
            dict(
                threshold_mw=threshold,
                policy="uniform_physical_group_sustained_expected_threshold_fixed_membership",
                **_coverage(groups, subloads, gy, year, candidates),
            )
        )
    pd.DataFrame(threshold_rows).to_csv(out / "threshold_sensitivity.csv", index=False)
    radius_rows = []
    # The radius variants keep the build's merge reachability rule (same universe, same reach).
    reach = load_reachability_universe(ROOT, cfg)
    for radius in (50, 75, 100):
        variant = copy.deepcopy(cfg)
        variant["demand"]["grouping"].update(
            core_radius_km=min(50, radius), max_radius_km=radius, max_pairwise_km=2 * radius
        )
        built = build_demand_groups(ledger, frames["demand_inventory_members"], cohorts, variant, reach=reach)
        aggregated = aggregate_grouped_demand(
            ledger, cohorts, prices, built["mapping"], built["subloads"], built["groups"], variant
        )
        radius_rows.append(
            dict(
                max_radius_setting_km=radius,
                max_pairwise_setting_km=2 * radius,
                policy="rebuild_membership_original_electrical_partition_default_candidate_thresholds",
                max_conservation_error_mw=float(
                    aggregated["reconciliation"].absolute_error_mw.max()
                ),
                n_nonzero_subloads_any_year=int(
                    aggregated["panel"]
                    .groupby("cluster_id")
                    .demand_expected_mw.max()
                    .gt(1e-9)
                    .sum()
                ),
                **_coverage(
                    aggregated["groups"], built["subloads"], aggregated["group_years"], year
                ),
            )
        )
        print(
            f"radius={radius} km: {len(built['groups'])} groups, {len(built['subloads'])} subloads",
            flush=True,
        )
    pd.DataFrame(radius_rows).to_csv(out / "radius_sensitivity.csv", index=False)
    synthetic = synthetic_price_comparison()
    (out / "synthetic_price_assignment.json").write_text(json.dumps(synthetic, indent=2) + "\n")
    fixed = _snapshot_disaggregation(
        folder,
        cfg,
        ledger,
        cohorts,
        mapping,
        groups,
        subloads,
        frames["anchor_demand"],
        year,
        delivery_fraction,
        out,
    )
    paths = [folder / "build_config.yaml", *(folder / f"{name}.parquet" for name in names)]
    if (folder / "delivery_edges.parquet").exists():
        paths.append(folder / "delivery_edges.parquet")
    hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    summary = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        input_directory=str(folder.resolve()),
        baseline=dict(
            n_original_receiving_nodes=int(ledger.cluster_id.nunique()),
            group_kind_counts=groups.group_kind.value_counts().to_dict(),
            candidate_tier_counts=groups.candidate_tier.value_counts().to_dict(),
            mapping_exhaustive_and_unique=True,
            n_nonzero_subloads_any_year=int(
                frames["anchor_demand"]
                .groupby("cluster_id")
                .demand_expected_mw.max()
                .gt(1e-9)
                .sum()
            ),
            max_conservation_error_mw=float(
                frames["demand_group_reconciliation"].absolute_error_mw.max()
            ),
            **_coverage(groups, subloads, gy, year),
        ),
        fixed_delivery_disaggregation=fixed,
        selected_year_coverage=[
            _coverage(groups, subloads, gy, selected)
            for selected in (2026, 2030, 2040, 2050, 2070)
            if selected in set(gy.year)
        ],
        synthetic_price_assignment_artifact="synthetic_price_assignment.json",
        sensitivity_scope={
            "thresholds": "50/75/100/150 MW uniform sustained expected thresholds, "
            "same physical membership; distinct from the default standalone 150 MW rule.",
            "radii": "50/75/100 km re-groupings with original electrical partitions "
            "and default screening. Candidate sites and edges are not rebuilt for variants.",
            "excluded_radius": "150 km is not enabled because stronger electrical "
            "evidence is absent.",
        },
        interpretation="Conservation and fixed-delivery source-node witnesses do not establish "
        "full national optimization equivalence or measured interconnection feasibility.",
        input_sha256=hashes,
        reproduce_command=f".venv/bin/python scripts/audit_demand_groups.py --input-dir {folder} "
        f"--out-dir {out} --year {year} --delivery-fraction {delivery_fraction}",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {"baseline": summary["baseline"], "fixed_delivery_disaggregation": fixed}, indent=2
        )
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "data/processed/integrated_grouped_2026-09-25d"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="default: results/demand_grouping_audit/<input build name>",
    )
    parser.add_argument("--year", type=int, default=2050)
    parser.add_argument("--delivery-fraction", type=float, default=0.75)
    args = parser.parse_args()
    out_dir = args.out_dir or ROOT / "results/demand_grouping_audit" / args.input_dir.name
    audit(args.input_dir, out_dir, year=args.year, delivery_fraction=args.delivery_fraction)


if __name__ == "__main__":
    main()

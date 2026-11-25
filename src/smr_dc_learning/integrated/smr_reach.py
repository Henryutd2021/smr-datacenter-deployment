"""SMR-reachable demand of one run, weighted by MW.

``reachable_waterfall`` follows the national new load of one year (announced expected load plus the unannounced
residual) through every step that keeps it away from an SMR edge, so that a result can say whether real conditions
or the data treatment limited the SMR market. ``candidate_edge_diagnostics`` lists the SMR candidate subloads and,
for those without a usable edge, the reason. Both read the candidate labels of the grouped demand screening
(``demand_groups.aggregate_grouped_demand``) and the edges a run actually passes to the planner.
"""
from __future__ import annotations

import pandas as pd

from smr_dc_learning.integrated.demand_groups import ORGANISED_MARKETS

CANDIDATE_TIERS = ("priority_candidate", "explicit_candidate", "regional_scenario_candidate")
POOL_TIERS = ("unresolved_electrical_evidence", "background_pool")
STAGES = (
    ("national_new_load", "announced expected load plus the unannounced residual, national"),
    ("unannounced_not_serviceable", "unannounced residual outside model.smr_eligibility.regional_residual_share"),
    ("accounting_pools", "units pooled for accounting: unresolved identity or below the screening reach"),
    ("evidence_class_not_admitted", "evidence class outside model.smr_eligibility.evidence_classes"),
    ("no_effective_delivery_tier", "admitted class, but no delivery tier the unit can hold (e.g. T3 outside a market)"),
    ("below_screening_threshold", "admitted units whose sustained load stays below the candidate threshold"),
    ("candidate_without_usable_edge", "SMR candidates without any edge to a site the run keeps"),
    ("smr_reachable_candidate_load", "SMR candidates with at least one usable edge"),
)


def _year_frame(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    frame = panel[panel.year.eq(int(year))].drop_duplicates("cluster_id").copy()
    if frame.empty:
        raise ValueError(f"no demand rows for {year}")
    frame["unannounced"] = frame.get("demand_unannounced_mw", pd.Series(0.0, index=frame.index)).fillna(0.0)
    return frame


def reachable_waterfall(panel: pd.DataFrame, edges: pd.DataFrame, *, year: int, residual_share: float) -> pd.DataFrame:
    """Sequential MW waterfall of one year's national new load down to the SMR-reachable candidate load."""
    frame = _year_frame(panel, year)
    share = float(residual_share)
    pipeline = frame.demand_pipeline_expected_mw.fillna(0.0)
    addressable = pipeline + share * frame.unannounced          # the new load an SMR edge may serve
    label = frame.candidate_tier.fillna("")
    candidate = frame.is_smr_candidate.fillna(False).astype(bool)
    reached = frame.cluster_id.isin(set(edges.cluster_id))
    masks = dict(
        accounting_pools=label.isin(POOL_TIERS),
        evidence_class_not_admitted=label.eq("evidence_class_excluded"),
        no_effective_delivery_tier=label.eq("no_effective_delivery_tier"),
        candidate_without_usable_edge=candidate & ~reached,
        smr_reachable_candidate_load=candidate & reached,
    )
    masks["below_screening_threshold"] = ~candidate & ~masks["accounting_pools"] & ~masks["evidence_class_not_admitted"] \
        & ~masks["no_effective_delivery_tier"]
    values = dict(national_new_load=float((pipeline + frame.unannounced).sum()),
                  unannounced_not_serviceable=float(((1.0 - share) * frame.unannounced).sum()))
    values.update({stage: float(addressable[mask].sum()) for stage, mask in masks.items()})
    total = values["national_new_load"]
    return pd.DataFrame([dict(year=int(year), stage=stage, mw=values[stage], share_of_national_new_load=values[stage] / total if total else 0.0,
                              note=note) for stage, note in STAGES])


def candidate_edge_diagnostics(panel: pd.DataFrame, edges: pd.DataFrame, *, year: int, run_clusters=None) -> pd.DataFrame:
    """One row per SMR candidate subload with SMR-serviceable load in ``year``: its load, usable edges and, without any, the reason:
    ``data`` (identity unresolved, only a private wire is allowed), ``model_scope`` (outside an organised market,
    where the model has no same-ISO path) or ``siting`` (no site the run keeps lies within any tier's reach).
    ``run_clusters``: the subloads a cluster-subset run keeps; a candidate outside them lacks edges because the run
    left it out (``run_scope``), whatever its own situation."""
    in_run = None if run_clusters is None else set(run_clusters)
    frame = _year_frame(panel, year)
    # SMR-serviceable load of the year (announced + unlocked stock + residual share, the screening basis); a candidate
    # group's subload without any (e.g. only unknown-capacity or locked-stock members) cannot lack an edge.
    serviceable = (frame.serviceable_expected_mw if "serviceable_expected_mw" in frame
                   else frame.demand_pipeline_expected_mw).fillna(0.0)
    frame = frame.assign(serviceable=serviceable)[frame.is_smr_candidate.fillna(False).astype(bool) & serviceable.gt(0)]
    count = edges.groupby("cluster_id").size()
    tiers = edges.groupby("cluster_id").delivery_tier.agg(lambda s: "|".join(sorted(set(s))))
    rows = []
    for r in frame.itertuples(index=False):
        n = int(count.get(r.cluster_id, 0))
        own = str(r.smr_tiers_deterministic or "") if pd.notna(r.smr_tiers_deterministic) else ""
        if n:
            reason, klass = "has_usable_edge", "reachable"
        elif in_run is not None and r.cluster_id not in in_run:
            reason, klass = "outside_run_cluster_subset", "run_scope"
        elif own == "T1":
            reason, klass = "identity_limited_private_wire_only", "data"
        elif str(r.iso) not in ORGANISED_MARKETS:
            reason, klass = "outside_organised_market_no_same_iso_path", "model_scope"
        else:
            reason, klass = "no_available_site_within_tier_reach", "siting"
        rows.append(dict(year=int(year), cluster_id=r.cluster_id, demand_group_id=getattr(r, "demand_group_id", None),
                         group_kind=r.group_kind, candidate_tier=r.candidate_tier, iso=r.iso, smr_tiers_deterministic=own,
                         pipeline_expected_mw=float(r.demand_pipeline_expected_mw or 0.0), serviceable_expected_mw=float(r.serviceable),
                         usable_edges=n,
                         usable_edge_tiers=tiers.get(r.cluster_id, ""), reason=reason, reason_class=klass))
    columns = ["year", "cluster_id", "demand_group_id", "group_kind", "candidate_tier", "iso", "smr_tiers_deterministic",
               "pipeline_expected_mw", "serviceable_expected_mw", "usable_edges", "usable_edge_tiers", "reason", "reason_class"]
    return pd.DataFrame(rows, columns=columns)

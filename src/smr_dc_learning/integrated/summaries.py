"""Summary tables from central-planner run ledgers (planner result tables RQ1-RQ3).

Kept separate from the raw model outputs: everything here is derived from the CSV ledgers of one or more runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from smr_dc_learning.integrated.ledgers import APPLICABILITY_FIELDS, CAPITAL_CASH_HEADLINE_FIELDS, SOLVER_QUALITY_FIELDS

LEDGERS = ("anchor_demand_by_cluster_year", "deployment_by_site_design_year", "policy_ledger", "buyer_bill_ledger", "manufacturer_orderbook",
           "grid_delivery_constraints", "unserved_or_latent_demand", "coalition_ledger", "solves", "learning_clock", "demand_reconciliation")

# Preserve accounting bases and observation flags alongside the values they qualify.
# Missing fields in archived runs stay unknown rather than becoming false or zero.
POLICY_HEADLINE_FIELDS = (
    "supply_resource_cost_excluding_penalties_busd", "supply_resource_cost_excluding_penalties_pv_busd",
    "unserved_energy_penalty_busd", "unserved_energy_penalty_pv_busd",
    "peak_shortfall_penalty_busd", "peak_shortfall_penalty_pv_busd",
    "migration_penalty_busd", "migration_penalty_pv_busd", "cost_scope", "cost_years", "cost_pv_base_year",
    "cost_accounting_basis", "resource_cost_includes_penalties", "success_windows", "success_window_basis",
    "success_windows_observed", "post_sunset_success_windows", "post_sunset_success_windows_observed",
    "post_sunset_commercialization_success_no_project_support",
    "post_sunset_commercialization_success_no_policy_dependence",
    "cap_bound_years_observed", "cap_bound_basis", "prescreen_truncated_any", "prescreen_observed", "optimization_scope",
    "buyer_counterfactual_complete", "buyer_counterfactual_service_complete",
    "buyer_bill_delta_net_of_service_value_busd", "resource_cost_net_of_service_value_busd",
    "commercialization_success_no_project_support", "commercialization_success_no_policy_dependence",
    "public_support_usd_per_kw_ordered", "public_support_cash_usd_per_kw_ordered", "public_support_cash_scope",
    "public_support_order_cohort", "public_support_commitment_basis", "public_support_commitment_pv_busd",
    "public_support_commitment_usd_per_kw_ordered", "public_support_committed_beyond_horizon_pv_busd",
    "public_support_committed_beyond_horizon_cash_busd",
    *(f"{instrument}_{field}" for instrument in ("itc", "ptc", "grant")
      for field in ("commitment_pv_busd", "committed_beyond_horizon_pv_busd", "committed_beyond_horizon_cash_busd")),
) + tuple(sorted(APPLICABILITY_FIELDS | SOLVER_QUALITY_FIELDS)) + CAPITAL_CASH_HEADLINE_FIELDS


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    out = {name: pd.read_csv(run_dir / f"{name}.csv") for name in LEDGERS if (run_dir / f"{name}.csv").exists()}
    out["summary"] = json.load(open(run_dir / "summary.json")) if (run_dir / "summary.json").exists() else {}
    out["meta"] = json.load(open(run_dir / "run_meta.json")) if (run_dir / "run_meta.json").exists() else {}
    out["run_id"] = run_dir.name
    return out


def demand_waterfall(run: dict, year: int, static_waterfall: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run-year national accounting and model-subset service, with explicit scopes."""
    ad = run["anchor_demand_by_cluster_year"]
    requested_year = year
    if year not in set(ad.year):
        year = int(ad.year.max())                     # short runs: report the last executed year instead
    y = ad[ad.year == year]
    rows = []
    reconciliation = run.get("demand_reconciliation", pd.DataFrame())
    if len(reconciliation):
        match = reconciliation[reconciliation.year == year]
        if len(match) != 1:
            raise ValueError(f"Expected one national reconciliation for run year {year}")
        r = match.iloc[0]
        for stage, field in (("national_total", "total_avg_mw"), ("national_stock", "stock_mw"),
                             ("national_announced", "announced_modelled_mw"),
                             ("national_unannounced_unresolved", "unannounced_unresolved_mw")):
            rows.append(dict(stage=f"{stage}_{year}", mw=float(r[field]), scope="national",
                             note="run-specific national accounting; components are not sequential filters"))
    # Undated build waterfalls cannot be safely combined with run-specific years or subsets.
    rows.append(dict(stage=f"envelope_in_model_{year}", mw=float(y.demand_envelope_mw.sum()), scope="modelled_clusters", note="demand basis of the run"))
    rows.append(dict(stage=f"realized_anchor_demand_{year}", mw=float(y.demand_realized_smr_mw.sum()), scope="modelled_clusters", note="served by SMR projects in the run (endogenous)"))
    rows.append(dict(stage=f"outside_option_{year}", mw=float(y.demand_outside_mw.sum()), scope="modelled_clusters", note="latent / outside-served demand"))
    return pd.DataFrame(rows).assign(year=year, requested_year=requested_year)


def deployment_tables(run: dict, sites: pd.DataFrame | None = None, final_year: int = 2050) -> dict[str, pd.DataFrame]:
    dep = run["deployment_by_site_design_year"]
    out = {}
    if dep.empty:
        return dict(by_year_design=pd.DataFrame(), by_state=pd.DataFrame(), by_iso=pd.DataFrame(), by_site_type=pd.DataFrame())
    out["by_year_design"] = dep.groupby(["order_year", "design"], as_index=False).agg(packs=("packs", "sum"), mwe=("mwe", "sum"), n_sites=("site_id", "nunique"))
    # Only current, explicitly tagged module ledgers receive module labels;
    # archived results may still count historical multi-module packs.
    if "modules" in dep and "capacity_unit" in dep and dep.capacity_unit.eq("reactor_module").all():
        out["by_year_design"]["modules"] = out["by_year_design"].packs
        out["by_year_design"]["capacity_unit"] = "reactor_module"
    if sites is not None:
        m = dep.merge(sites[["site_id", "site_type", "state", "iso"]], on="site_id", how="left")
        out["by_state"] = m.groupby("state", as_index=False).agg(mwe=("mwe", "sum"), n_sites=("site_id", "nunique")).sort_values("mwe", ascending=False)
        out["by_iso"] = m.groupby("iso", as_index=False).agg(mwe=("mwe", "sum"), n_sites=("site_id", "nunique")).sort_values("mwe", ascending=False)
        out["by_site_type"] = m.groupby("site_type", as_index=False).agg(mwe=("mwe", "sum"), n_sites=("site_id", "nunique"))
    return out


def policy_summary(runs: list[dict]) -> pd.DataFrame:
    """One row per run with the RQ3 metrics: support, post-sunset orders, bills, cost, bottlenecks."""
    rows = []
    for r in runs:
        s, gd = r["summary"], r.get("grid_delivery_constraints", pd.DataFrame())
        rows.append(dict(run_id=r["run_id"], planner=r["meta"].get("planner"), policy=r["meta"].get("policy", {}).get("case_id"),
                         gwe_ordered=s.get("gwe_ordered"), gwe_operating_final=s.get("gwe_operating_final"),
                         realized_anchor_demand_gw_2040=s.get("realized_anchor_demand_gw_2040"), realized_share_last=s.get("realized_share_last"),
                         public_support_cash_busd=s.get("public_support_cash_busd"), public_support_usd_per_kw=s.get("public_support_usd_per_kw_ordered"),
                         loan_guarantee_borrower_saving_busd=s.get("loan_guarantee_borrower_saving_busd"),
                         success_no_project_support=s.get("commercialization_success_no_project_support"),
                         success_no_policy_dependence=s.get("commercialization_success_no_policy_dependence"),
                         fresh_unsupported_2040_2049_gwe=s.get("fresh_unsupported_orders_2040_2049_gwe"), objective=s.get("objective"),
                         buyer_bill_delta_busd=s.get("buyer_bill_delta_busd"), private_cost_busd=s.get("private_cost_busd"), resource_cost_busd=s.get("resource_cost_busd"),
                         binding_edge_years=int(gd.binding.sum()) if len(gd) else 0, upgrades_built=int(gd.upgrade_built.sum()) if len(gd) else 0,
                         cap_bound_years=s.get("cap_bound_years"), first_order_year=s.get("first_order_year"), last_order_year=s.get("last_order_year")))
        rows[-1].update(modules_ordered=s.get("modules_ordered"), capacity_unit=s.get("capacity_unit"))
        rows[-1].update({field: s.get(field) for field in POLICY_HEADLINE_FIELDS})
    return pd.DataFrame(rows)


def compare_runs(run_dirs: list[Path], sites: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    runs = [load_run(d) for d in run_dirs]
    out = dict(policy_summary=policy_summary(runs))
    dep = []
    for r in runs:
        t = deployment_tables(r, sites).get("by_year_design", pd.DataFrame())
        if len(t):
            dep.append(t.assign(run_id=r["run_id"]))
    out["deployment_by_year_design"] = pd.concat(dep, ignore_index=True) if dep else pd.DataFrame()
    ad = pd.concat([r["anchor_demand_by_cluster_year"].groupby("year", as_index=False)[["demand_envelope_mw", "demand_realized_smr_mw", "demand_outside_mw"]].sum().assign(run_id=r["run_id"])
                    for r in runs], ignore_index=True)
    out["anchor_demand_by_year"] = ad
    return out

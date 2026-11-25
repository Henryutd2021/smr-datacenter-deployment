"""Site-edge project evaluator.

For every (edge, design) at an order year, policy case and uncertainty draw the evaluator builds one order-batch
cash flow (``finance.BatchSpec``) and reports: full-life levelised cost per delivered MWh, the cost-recovery PPA
price under the contract tenor and merchant tail, the buyer cap (outside price + incremental service value + policy
premium), the batch NPV at that cap, public support, delivery timing (generation COD and the edge delivery start),
the feasible pack range and reason codes. Two eligibility flags are kept apart:

* ``price_eligible``: full-life levelised cost <= buyer cap (a necessary screen);
* ``finance_eligible``: batch NPV >= 0 at the buyer cap, i.e. cost-recovery PPA <= cap (the finance test).

Feasibility for the MILP candidate set is checked against the maximum demand inside the planning window
(``window_demand_mw``) so that plants needed for future load are not screened out; the minimum-stable-load
test is left to the MILP, which can pool several clusters. The same vectorised table is the screening stage of the
Monte Carlo runner.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import uncertainty_inputs as ui
from smr_dc_learning.integrated.params import CENTRAL_HEADROOM, OBJECTIVES, ModelParams

HOURS = 8760.0
REASONS = ("tier_not_allowed", "edge_not_eligible", "site_not_available", "state_gate_blocked", "design_not_commercial",
           "no_footprint", "demand_below_msl", "edge_cap_below_pack", "no_demand", "price_above_cap", "npv_negative_at_cap")
ASSET_BY_TIER = {"T1": "new_private_wire", "T2": "grid_access", "T3": "grid_access", "T4": "financial"}


def annuity(rate: float, years: int) -> float:
    return fin.annuity(rate, years)


def crf(rate: float, years: int) -> float:
    return fin.crf(rate, years)


def edge_delivery_asset(edges: pd.DataFrame) -> pd.Series:
    if "delivery_asset" in edges.columns:
        return edges.delivery_asset.fillna(edges.delivery_tier.map(ASSET_BY_TIER))
    return edges.delivery_tier.map(ASSET_BY_TIER)


def cluster_year_frame(demand: pd.DataFrame, year: int, params: ModelParams) -> pd.DataFrame:
    """One row per cluster at ``year`` from a demand panel: demand basis, outside option, requirement, attributes.
    References use the objective's clean-service value and prefer currently available options.
    (The coordinator builds this frame from its draw-specific panel; this helper serves stand-alone screening.)"""
    d = demand[demand.year == int(year)].copy()
    basis = "demand_expected_mw" if params.cfg.get("demand_basis", "expected") == "expected" else "demand_nominal_mw"
    d["demand_mw"] = d[basis].astype(float)
    opts = []
    for row in d.itertuples():
        options = params.outside_options(row.outside_price_usd_per_mwh, row.clean_firm_requirement, row.state)
        if not options:
            raise ValueError("no admissible outside option: check outside_options and the clean-firm requirement")
        available = [o for o in options if o.available_from_year <= int(year)]
        clean_value = params.clean_service_value(row.tier) if params.objective == "resource_net_of_service_value" else 0.0
        opts.append(min(available or options, key=lambda o: o.price_usd_per_mwh - (clean_value if o.clean_firm else 0.0)))
    d["outside_price"] = [o.price_usd_per_mwh for o in opts]
    d["outside_option_id"] = [o.option_id for o in opts]
    d["outside_clean_firm"] = [o.clean_firm for o in opts]
    d["outside_available_year"] = [o.available_from_year for o in opts]
    d["window_demand_mw"] = d.demand_mw
    return d[["cluster_id", "demand_mw", "window_demand_mw", "outside_price", "outside_option_id", "outside_clean_firm", "outside_available_year",
              "clean_firm_requirement", "tier", "state", "iso", "latency_class", "migration_elasticity_case", "demand_flexible_mw",
              "demand_training_like_mw"]].reset_index(drop=True)


def batch_spec(params: ModelParams, design: str, order_year: int, capex_usd_per_kw: float, *, adder: float, haircut: float,
               upgrade_usd_per_kw: float, tail_price: float, delivery_delay_years: int = 0) -> fin.BatchSpec:
    """The order-batch cash-flow spec of one pack under the policy case (private view)."""
    d = params.designs[design]
    pol = params.policy
    return fin.BatchSpec(delivery_delay_years=int(delivery_delay_years),
        capex_usd_per_kw=float(capex_usd_per_kw) - pol.capex_pass_through_usd_per_kw(), cap_mw=float(d.cap_mwe),
        construction_years=int(d.construction_years), lifetime_years=int(d.lifetime_years), wacc=pol.wacc(params.wacc, order_year),
        capacity_factor=float(d.availability), fom_usd_per_kw_yr=float(d.fom_usd_per_kwe_yr), vc_usd_per_mwh=float(d.vc_usd_per_mwh),
        adder_usd_per_mwh=float(adder), haircut=float(haircut), itc=pol.itc(order_year), grant_usd_per_kw=pol.grant(order_year),
        ptc_usd_per_mwh=pol.ptc_value(order_year), ptc_years=int(pol.ptc_years),
        upgrade_usd_per_kw=float(upgrade_usd_per_kw), tenor_years=min(params.ppa_tenor_years, int(d.lifetime_years)),
        tail_price_usd_per_mwh=float(tail_price), spend_profile=params.spend_profile)


SCREENING_DEMAND_SCOPES = ("smr_serviceable", "envelope")


def screening_demand_column(frame: pd.DataFrame, params: ModelParams, demand_basis: str) -> str:
    """Cluster-frame column the screening reads: window maximum or single year, SMR-serviceable or full envelope.

    ``model.screening_demand_scope`` (default ``smr_serviceable``) screens on the demand the planner may actually
    deliver with SMR (``ModelData.smr_serviceable``: gated new load plus convertible stock), not on locked stock or
    residual load no edge may serve. In the planner's window screening this decides only
    which subloads have any SMR-servable load in the window (packs follow the site there and the minimum-stable-load
    test is skipped); single-year screening (MC screening, stand-alone use) also sizes packs and the minimum-stable-
    load test on it. Financial (T4) rows keep the full demand, as the planner caps them. ``envelope`` keeps the full
    demand everywhere (convergence checks); frames without serviceable columns fall back to the envelope."""
    scope = str(params.cfg.get("screening_demand_scope", "smr_serviceable"))
    if scope not in SCREENING_DEMAND_SCOPES:
        raise ValueError(f"unknown screening_demand_scope {scope!r}; choose from {SCREENING_DEMAND_SCOPES}")
    window = demand_basis == "window"
    # With allow_export a module may be built for export alone, so the serviceable demand does not bound packs.
    if scope == "smr_serviceable" and not params.cfg.get("allow_export", False):
        column = "window_smr_serviceable_mw" if window else "smr_serviceable_mw"
        if column in frame.columns:
            return column
    return "window_demand_mw" if window and "window_demand_mw" in frame.columns else "demand_mw"


def evaluate_projects(sites: pd.DataFrame, edges: pd.DataFrame, cluster_year: pd.DataFrame, params: ModelParams,
                      factory_cost: dict[str, float], onsite_cost: dict, order_year: int, design_keys: list[str] | None = None,
                      demand_basis: str = "delivery_year") -> pd.DataFrame:
    """Vectorised project table: one row per (edge, design). Costs are in cost-basis dollars per kWe.
    ``onsite_cost`` maps design -> USD/kWe or design -> {site_id: USD/kWe}. ``demand_basis``: ``delivery_year`` uses
    the single-year demand (single-edge screening); ``window`` uses the window maximum (MILP candidate screening);
    ``screening_demand_column`` decides whether the SMR-serviceable or the envelope columns are read."""
    from smr_dc_learning.integrated import site_admission

    # Stand-alone screening can receive raw tables without runner.select_sites.
    # Keep its geographic admission identical even when policy delays are removed.
    if site_admission.scenario(params.cfg) != site_admission.BASELINE:
        sites = site_admission.filter_sites(sites, params.cfg)
        edges = edges[edges.site_id.isin(sites.site_id)]
    designs = {k: v for k, v in params.designs.items() if design_keys is None or k in design_keys}
    pol = params.policy
    if not edges.attrs.get("hierarchical_edge_inputs_resolved"):
        edges = ui.resolve_edge_inputs(edges, params.draw, sites=sites,
            default_headroom_factor=CENTRAL_HEADROOM[params.cfg.get("headroom_case", "central")],
            policy_lead_time_factor=pol.lead_time_factor, deadline_constraints=params.deadline_constraints)
    e = edges.merge(cluster_year, on="cluster_id", how="inner")
    e["delivery_asset"] = edge_delivery_asset(e)
    s = sites.set_index("site_id")
    site_cols = ["earliest_order_year", "state_gate_blocked", "state_gate_class", "max_modules_by_archetype"] + ([] if "site_type" in e.columns else ["site_type"])
    e = e.merge(s[site_cols], left_on="site_id", right_index=True, how="left")
    if pol.state_gate_delay_years:
        base_delay = params.cfg.get("state_gate_delay_years_table", {1: 6, 2: 2, 3: 0})
        shift = e.state_gate_class.map(lambda c: int(pol.state_gate_delay_years.get(int(c), 0)) - int(base_delay.get(int(c), 0)))
        e["earliest_order_year"] = e.earliest_order_year + shift
    demand_col = screening_demand_column(e, params, demand_basis)
    envelope_col = "window_demand_mw" if demand_basis == "window" and "window_demand_mw" in e.columns else "demand_mw"
    t4_allowed = "T4" in params.allowed_tiers
    frames = []
    for name, d in designs.items():
        f = e.copy()
        f["design"] = name
        cap = float(d.cap_mwe)
        cf = float(d.availability)
        mods = f.max_modules_by_archetype.map(lambda js, name=name: int(json.loads(js).get(name, 0)))
        ct = int(d.construction_years)
        int(d.lifetime_years)
        lead = f.interconnection_lead_years.values
        earliest = np.maximum(f.earliest_order_year.values, int(params.start_year)) if params.deadline_constraints else np.full(len(f), int(params.start_year))
        fcy = int(params.first_commercial_year.get(name, params.start_year))
        gate = params.cfg.get("first_commercial_gate", "cod")
        earliest = np.maximum(earliest, fcy - ct if gate == "cod" else (fcy if gate == "order" else 0))
        f["earliest_order_year_effective"] = earliest.astype(int)
        f["order_year"] = int(order_year)
        f["lead_years"] = np.round(lead, 2)
        f["cod_year"] = int(order_year) + ct                                        # generation COD
        f["delivery_year"] = int(order_year) + np.maximum(ct, np.ceil(lead)).astype(int)   # first year energy reaches the buyer on this edge
        # ---- feasibility -------------------------------------------------------------------------------------
        tier_ok = f.delivery_tier.isin(params.allowed_tiers).values if params.spatial_constraints else np.ones(len(f), bool)
        elig = f.eligible_main_case.values.astype(bool) | ((f.delivery_tier.values == "T4") & t4_allowed)
        elig_ok = elig | (not params.spatial_constraints)
        avail_ok = int(order_year) >= earliest
        gate_ok = ~f.state_gate_blocked.values.astype(bool)
        comm_ok = np.full(len(f), (int(order_year) + (ct if gate == "cod" else 0)) >= fcy if gate != "off" else True, dtype=bool)
        foot_ok = mods.values >= 1
        demand = f[demand_col].values.astype(float)
        if demand_col != envelope_col:
            # A financial (T4) match is capped by the full demand in the planner, not by SMR-serviceable load.
            demand = np.where(f.delivery_asset.values == "financial", f[envelope_col].values.astype(float), demand)
        msl_ok = (demand >= float(d.msl_frac) * cap) if (not params.cfg.get("allow_export", False) and demand_basis != "window") else np.ones(len(f), bool)
        existing = f.existing_tx_cap_mw_proxy.values
        existing = np.where(f.delivery_asset.values == "new_private_wire", 0.0, existing)             # a private wire has to be built
        upgrade_room = f.upgrade_cap_mw_max.values if params.cfg.get("allow_tx_upgrades", True) else np.zeros(len(f))
        edge_cap = (existing + upgrade_room) if params.spatial_constraints else np.full(len(f), 1e6)
        edge_cap = np.where(f.delivery_asset.values == "financial", 1e6, edge_cap)
        cap_ok = edge_cap > 0 if demand_basis == "window" else edge_cap >= cap * cf
        packs_site = mods.values
        packs_demand = np.floor(demand / (cap * cf)).astype(int)
        packs_edge = np.floor(edge_cap / (cap * cf)).astype(int)
        packs = np.minimum(np.minimum(packs_site, np.maximum(packs_demand, (demand >= float(d.msl_frac) * cap).astype(int))), packs_edge)
        if demand_basis == "window":
            # A single edge need not carry a whole pack: the coordinator pools buyers.
            packs = np.where((demand > 0) & (edge_cap > 0), packs_site, 0)
        feasible = tier_ok & elig_ok & avail_ok & gate_ok & comm_ok & foot_ok & msl_ok & cap_ok & (packs >= 1)
        # ---- batch economics (one pack) ---------------------------------------------------------------------
        oc = onsite_cost[name]
        onsite_kw = f.site_id.map(oc).astype(float).values if isinstance(oc, dict) else np.full(len(f), float(oc))
        capex = float(factory_cost[name]) + onsite_kw
        adder = f.delivery_adder_usd_per_mwh.values
        haircut = np.where(f.delivery_asset.values == "financial", 1.0, f.deliverability_haircut.values)
        upgrade_share = np.clip((np.maximum(packs, 1) * cap * cf - existing) / np.maximum(np.maximum(packs, 1) * cap * cf, 1e-9), 0.0, 1.0)
        upgrade_share = np.where(f.delivery_asset.values == "financial", 0.0, upgrade_share)
        upgrade_kw = f.network_upgrade_cost_usd_per_kw.values * upgrade_share
        outside_price = f.outside_price.values.astype(float)
        outside_cf = f.outside_clean_firm.values.astype(bool)
        outside_avail = f.outside_available_year.values.astype(int)
        tail = outside_price * params.merchant_tail_factor
        w = params.cfg["wtp"]
        cfe_table = dict(w["cfe_premium_usd_per_mwh_by_tier"])
        cfe_prem = f.tier.map(lambda t, tab=cfe_table: float(tab.get(str(t), tab.get("default", 0.0)))).values
        service = (np.where(outside_cf, 0.0, cfe_prem) + np.where(f.delivery_year.values < outside_avail, float(w["speed_premium_usd_per_mwh"]), 0.0)) * params.wtp_scale
        service = np.where(f.delivery_asset.values == "financial", 0.0, service)           # a certificate delivers no physical service
        buyer_cap = outside_price + service + float(pol.clean_firm_premium_usd_per_mwh)
        n = len(f)
        lcoe_c, lcoe_f, lcoe_v, lcoe_a, lcoe_p, lcoe_t = (np.zeros(n) for _ in range(6))
        ppa_cr, npv_cap, support, guarantee, resource_lcoe = (np.zeros(n) for _ in range(5))
        for k in range(n):
            spec = batch_spec(params, name, order_year, capex[k], adder=float(adder[k]), haircut=float(haircut[k]),
                              upgrade_usd_per_kw=float(upgrade_kw[k]), tail_price=float(tail[k]),
                              delivery_delay_years=int(f.delivery_year.values[k]) - int(f.cod_year.values[k]))
            lc = spec.lcoe()
            lcoe_c[k], lcoe_f[k], lcoe_v[k], lcoe_a[k], lcoe_p[k], lcoe_t[k] = lc["capital"], lc["fom"], lc["vc"], lc["adder"], lc["ptc"], lc["total"]
            ppa_cr[k] = spec.cost_recovery_ppa()
            npv_cap[k] = spec.npv(float(buyer_cap[k]))
            support[k] = spec.pv_itc() + spec.pv_grant() + spec.pv_ptc()
            if spec.wacc < params.wacc:
                guarantee[k] = fin.BatchSpec(**{**spec.__dict__, "wacc": params.wacc}).equivalent_annual_capital() - spec.equivalent_annual_capital()
            resource_lcoe[k] = spec.resource_view(params.social_rate).lcoe()["total"]
        price_ok = lcoe_t <= buyer_cap
        finance_ok = npv_cap >= 0.0
        checks = [("tier_not_allowed", ~tier_ok), ("edge_not_eligible", ~np.asarray(elig_ok, bool)), ("site_not_available", ~avail_ok),
                  ("state_gate_blocked", ~gate_ok), ("design_not_commercial", ~comm_ok), ("no_footprint", ~foot_ok),
                  ("demand_below_msl", ~np.asarray(msl_ok, bool)), ("edge_cap_below_pack", ~cap_ok),
                  # No screened demand (SMR-serviceable, or the full demand for financial rows) in the screening
                  # window. Named so that the later-availability relaxation in the coordinator cannot re-admit the row.
                  ("no_demand", ~feasible & ~(demand > 0)),
                  ("price_above_cap", feasible & ~price_ok), ("npv_negative_at_cap", feasible & ~finance_ok)]
        reasons = np.array([""] * n, dtype=object)
        for rname, mask in checks:
            mask = np.asarray(mask, dtype=bool)
            reasons[mask] = np.where(reasons[mask] == "", rname, reasons[mask] + ";" + rname)
        f["packs_max_site"] = packs_site; f["packs_demand"] = packs_demand; f["packs_edge"] = packs_edge; f["packs"] = packs
        f["pack_mwe"] = cap; f["pack_mw_delivered"] = cap * cf * haircut
        f["feasible"] = feasible
        f["price_eligible"] = feasible & price_ok
        f["finance_eligible"] = feasible & finance_ok
        f["reason_codes"] = reasons
        f["capex_usd_per_kwe"] = capex; f["itc"] = pol.itc(order_year); f["grant_usd_per_kw"] = pol.grant(order_year)
        f["wacc_effective"] = pol.wacc(params.wacc, order_year)
        f["upgrade_share"] = np.round(upgrade_share, 3); f["upgrade_usd_per_kw"] = upgrade_kw
        f["existing_cap_mw_effective"] = existing; f["edge_cap_mw_effective"] = edge_cap
        f["lcoe_capital"] = lcoe_c; f["lcoe_fom"] = lcoe_f; f["lcoe_vc"] = lcoe_v; f["lcoe_delivery_adder"] = lcoe_a; f["lcoe_ptc"] = lcoe_p
        f["lcoe_delivered_usd_per_mwh"] = lcoe_t; f["lcoe_usd_per_mwh"] = lcoe_t * haircut
        f["resource_lcoe_delivered_usd_per_mwh"] = resource_lcoe
        f["ppa_cost_recovery_usd_per_mwh"] = ppa_cr
        f["outside_price_usd_per_mwh"] = outside_price; f["service_value_usd_per_mwh"] = service
        f["policy_premium_usd_per_mwh"] = float(pol.clean_firm_premium_usd_per_mwh)
        f["buyer_cap_usd_per_mwh"] = buyer_cap
        f["buyer_margin_usd_per_mwh"] = buyer_cap - lcoe_t
        f["buyer_bill_delta_usd_per_mwh"] = ppa_cr - outside_price
        f["npv_at_cap_usd_per_pack"] = npv_cap
        f["public_support_pv_usd_per_pack"] = support
        f["loan_guarantee_saving_usd_per_pack_yr"] = guarantee
        f["tail_price_usd_per_mwh"] = tail
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    keep = ["edge_id", "site_id", "cluster_id", "design", "delivery_tier", "delivery_asset", "site_type", "order_year", "earliest_order_year_effective",
            "lead_years", "cod_year", "delivery_year", "feasible", "price_eligible", "finance_eligible", "reason_codes", "packs_max_site", "packs_demand",
            "packs_edge", "packs", "pack_mwe", "pack_mw_delivered", "demand_mw", "existing_cap_mw_effective", "edge_cap_mw_effective", "upgrade_share",
            "upgrade_usd_per_kw", "capex_usd_per_kwe", "itc", "grant_usd_per_kw", "wacc_effective", "lcoe_capital", "lcoe_fom", "lcoe_vc",
            "lcoe_delivery_adder", "lcoe_ptc", "lcoe_usd_per_mwh", "lcoe_delivered_usd_per_mwh", "resource_lcoe_delivered_usd_per_mwh",
            "ppa_cost_recovery_usd_per_mwh", "outside_price_usd_per_mwh", "outside_option_id", "outside_clean_firm", "service_value_usd_per_mwh",
            "policy_premium_usd_per_mwh", "buyer_cap_usd_per_mwh", "buyer_margin_usd_per_mwh", "buyer_bill_delta_usd_per_mwh", "npv_at_cap_usd_per_pack",
            "public_support_pv_usd_per_pack", "loan_guarantee_saving_usd_per_pack_yr", "tail_price_usd_per_mwh", "deliverability_haircut",
            "grid_access_score", "fibre_access_score"]
    return out[keep]


def screening_waterfall(projects: pd.DataFrame, cluster_year: pd.DataFrame, column: str = "demand_mw") -> pd.DataFrame:
    """Delivery-, price- and finance-eligible demand stages from a project table: the demand of
    clusters with at least one qualifying project (an opportunity range, not deployable capacity). ``column`` is the
    demand the eligibility stages count (the screening column); the envelope stage always reports ``demand_mw``."""
    frame = cluster_year.set_index("cluster_id")
    d = frame[column]
    rows = [dict(stage="envelope_at_year", mw=float(frame.demand_mw.sum()), note="demand basis of the cluster-year frame")]
    if "smr_serviceable_mw" in frame.columns:
        rows.append(dict(stage="smr_serviceable_at_year", mw=float(frame.smr_serviceable_mw.sum()),
                         note="gated new load plus convertible stock: the planner's SMR delivery cap"))
    for stage, col, note in (("delivery_eligible", "feasible", "clusters with >= 1 feasible site-edge-design project"),
                             ("price_eligible", "price_eligible", "clusters with >= 1 project whose full-life LCOE <= buyer cap"),
                             ("finance_eligible", "finance_eligible", "clusters with >= 1 project with batch NPV >= 0 at the buyer cap")):
        ids = projects[projects[col]].cluster_id.unique()
        rows.append(dict(stage=stage, mw=float(d[d.index.isin(ids)].sum()), note=note))
    return pd.DataFrame(rows)


def prescreen(projects: pd.DataFrame, top_edges_per_site: int, top_sites_per_cluster: int, *,
              objective: str, export_price_factor: float = 0.8) -> pd.DataFrame:
    """Bounded heuristic ranking by the chosen objective's approximate benefit/MWh.

    Physical supply avoids the outside energy price; only the resource-net view
    also credits service value. Financial edges earn merchant revenue without
    avoiding physical outside supply. Policy premiums are buyer transfers, not
    objective benefits. Private LCOE includes eligible project support; resource
    LCOE uses social cash costs without those transfers.

    Static full-output LCOE omits backup, pooled network investment and future
    learning/dispatch effects. This is not a safe dominance filter or a claim
    of full-candidate optimality: check convergence with wider limits or disabled
    prescreening.

    Two caps apply in sequence: the best ``top_edges_per_site`` edges of every
    site, then the best ``top_sites_per_cluster`` of those per cluster. A cluster
    whose feasible edges all fell outside their sites' top lists would lose every
    candidate; such clusters are rescued with their best ``top_sites_per_cluster``
    feasible rows, so the per-cluster cap always holds and the per-site cap can be exceeded only
    by rescued rows.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown prescreen objective {objective!r}")
    p = projects[projects.feasible].copy()
    financial = p.delivery_asset == "financial"
    benefit = p.outside_price_usd_per_mwh.where(~financial, p.outside_price_usd_per_mwh * export_price_factor)
    if objective == "resource_net_of_service_value":
        benefit = benefit + p.service_value_usd_per_mwh.where(~financial, 0.0)
    cost = p.lcoe_delivered_usd_per_mwh if objective == "private_cost" else p.resource_lcoe_delivered_usd_per_mwh
    p["prescreen_score_usd_per_mwh"] = benefit - cost
    p["prescreen_objective"] = objective
    p = p.sort_values(["prescreen_score_usd_per_mwh", "edge_id"], ascending=[False, True], kind="stable")
    best_edge = p.groupby(["site_id", "design"]).head(top_edges_per_site)
    kept = best_edge.groupby(["cluster_id", "design"]).head(top_sites_per_cluster)
    lost = set(zip(p.cluster_id, p.design, strict=False)) - set(zip(kept.cluster_id, kept.design, strict=False))
    if lost:
        orphan = p[[key in lost for key in zip(p.cluster_id, p.design, strict=False)]]
        rescue = orphan.groupby(["cluster_id", "design"]).head(top_sites_per_cluster)
        kept = p.loc[p.index.isin(kept.index.union(rescue.index))]
    return kept


def infeasibility_summary(projects: pd.DataFrame) -> pd.DataFrame:
    rows = [dict(reason=r, n_projects=int(projects.reason_codes.str.contains(r).sum())) for r in REASONS]
    for col in ("feasible", "price_eligible", "finance_eligible"):
        rows.append(dict(reason=col, n_projects=int(projects[col].sum())))
    return pd.DataFrame(rows)

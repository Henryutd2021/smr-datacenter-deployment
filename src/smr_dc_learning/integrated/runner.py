"""Assemble and execute one central-planner run from configuration, tables, policy case, draw and overrides.

Shared by the CLI, the experiment matrix and the Monte Carlo runner so that every run goes through the same assembly
(identical information and assumptions across policy cases and planner variants; one demand path).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import ROOT, outputs
from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated import solver as sv


def load_tables(cfg: dict, processed_dir: Path | None = None) -> dict:
    from smr_dc_learning.integrated.input_provenance import GROUPING_TABLES, validate_integrated_inputs

    d = Path(processed_dir) if processed_dir else ROOT / cfg["output"]["processed_dir"]
    validate_integrated_inputs(ROOT, cfg, d)
    provenance = outputs.capture_provenance(ROOT, outputs.input_files_for_run(d), phase="before_table_load")
    rec = pd.read_parquet(d / "anchor_demand_pipeline_records.parquet")
    result = dict(demand=pd.read_parquet(d / "anchor_demand.parquet"), sites=pd.read_parquet(d / "smr_candidate_sites.parquet"),
                  edges=pd.read_parquet(d / "delivery_edges.parquet"), records=rec, dir=d, config=cfg)
    for name in ("demand_clusters", "supply_cohorts", "outside_price_paths"):
        path = d / f"{name}.parquet"
        result[name] = pd.read_parquet(path)
    if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
        for name in GROUPING_TABLES:
            path = d / f"{name}.parquet"
            if not path.is_file():
                raise ValueError(f"grouped demand input {path.name} missing; rebuild national demand inputs")
            result[name] = pd.read_parquet(path)
    outputs.validate_provenance(ROOT, provenance)
    result["_loaded_provenance"] = provenance
    return result


PLANT_LAND_RULES = ("relaxed_rules", "brownfield_scenario")


def select_sites(cfg: dict, sites: pd.DataFrame, params: P.ModelParams, siting_scenario: str | None) -> pd.DataFrame:
    """Resolve target-scenario land and keep one representative per connected patch.

    Earliest order year, plant preference, native-scenario point, then site ID
    break ties deterministically. This deliberately conservative truncation shares
    one land budget across plant/greenfield aliases without extra MILP variables.
    """
    import json

    from smr_dc_learning.integrated import candidates, site_admission

    scen = siting_scenario or params.cfg.get("siting_scenario") or cfg.get("candidates", {}).get("patches", {}).get("scenario")
    out = candidates.normalize_module_capacities(sites)
    out = site_admission.filter_sites(out, params.cfg)
    if "scenario_land_attributes" in out.columns:
        if not scen:
            raise ValueError("a siting scenario is required for scenario-specific land metadata")
        # The same plant-land rule the candidate build used (candidates.plant_land_scenario; null = plants use the run
        # scenario's own record only). model.plant_land_rule: relaxed_rules (default: only the built-land and own-
        # infrastructure exclusions are waived) or brownfield_scenario (the plant is judged on that scenario alone).
        plant_land = cfg.get("candidates", {}).get("plant_land_scenario", candidates.PLANT_LAND_SCENARIO)
        rule = str(params.cfg.get("plant_land_rule", "relaxed_rules"))
        if rule not in PLANT_LAND_RULES:
            raise ValueError(f"model.plant_land_rule must be one of {PLANT_LAND_RULES}, got {rule!r}")
        out = candidates.resolve_scenario_land(out, scen, plant_land, require_brownfield_flag=rule == "relaxed_rules")
        capacity = out.max_modules_by_archetype.map(lambda v: any(json.loads(v).get(d, 0) > 0 for d in params.designs))
        out = out[out.land_available & capacity]
    elif any(c.startswith("available__") for c in out.columns):
        raise ValueError("candidate table lacks scenario-specific land metadata; rebuild candidate sites and delivery edges")
    elif "site_class" in out.columns and not any(d.startswith("micro") for d in params.designs):
        out = out[out.site_class != "micro"]
    if params.cfg.get("state_gate_class1_blocked"):
        out = out[out.state_gate_class != 1]
    if "scenario_land_attributes" in out.columns:
        out = out.assign(_plant_order=(out.site_type == "siting_patch").astype(int),
                         _source_order=(out.source_scenario != scen).astype(int))
        out = out.sort_values(["earliest_order_year", "_plant_order", "_source_order", "site_id"])
        out = out.drop_duplicates("physical_land_id").drop(columns=["_plant_order", "_source_order"])
    return out


def usable_edges(cfg: dict, params, demand: pd.DataFrame, sites: pd.DataFrame, edges: pd.DataFrame, *,
                 siting_scenario: str | None = None, draw: dict | None = None):
    """Sites and edges a run passes to the planner: the run scenario's land (``select_sites``), the SMR candidate
    subloads of grouped demand and the evidence gate (``apply_smr_eligibility``); sites left without an admitted edge
    are dropped. Returns (sites, edges, identity draws)."""
    sites = select_sites(cfg, sites, params, siting_scenario)
    edges = edges[edges.cluster_id.isin(demand.cluster_id) & edges.site_id.isin(sites.site_id)]
    if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
        if "is_smr_candidate" not in demand:
            raise ValueError("grouped demand lacks refreshed is_smr_candidate; rebuild national demand inputs")
        candidate_ids = demand.loc[demand.is_smr_candidate.fillna(False).astype(bool), "cluster_id"].unique()
        edges = edges[edges.cluster_id.isin(candidate_ids)]
    edges, identity_draws = apply_smr_eligibility(edges, demand, cfg, params.cfg, draw, sites=sites)
    return sites[sites.site_id.isin(edges.site_id)], edges, identity_draws


def sample_identities(demand: pd.DataFrame, draw_id: int, seed: int) -> pd.DataFrame:
    """One candidate electrical identity per ambiguous unit, fixed for the whole run.

    The joint ``utility::ba::iso`` record is drawn uniformly (an uncalibrated
    scenario, not a posterior) from the unit's candidate set with a stream keyed
    by seed, draw and unit, so every site, year and re-solve of one run sees the
    same identity and different draws differ. Draw 0 never samples.
    """
    columns = ["cluster_id", "draw_id", "n_candidates", "sampled_utility", "sampled_ba", "sampled_iso"]
    if "identity_candidates" not in demand or draw_id == 0:
        return pd.DataFrame(columns=columns)
    rows = []
    for cid, value in demand.drop_duplicates("cluster_id").set_index("cluster_id").identity_candidates.items():
        if not isinstance(value, str) or not value:
            continue
        records = sorted({record for record in value.split("|") if record})
        digest = hashlib.sha256(f"{int(seed)}:{int(draw_id)}:{cid}".encode()).digest()
        chosen = records[int(np.random.default_rng(int.from_bytes(digest[:8], "little")).integers(len(records)))]
        utility, ba, iso = [*chosen.split("::"), "", "", ""][:3]
        rows.append(dict(cluster_id=cid, draw_id=int(draw_id), n_candidates=len(records),
                         sampled_utility=utility or None, sampled_ba=ba or None, sampled_iso=iso or None))
    return pd.DataFrame(rows, columns=columns)


def _upper(series: pd.Series) -> pd.Series:
    return series.map(lambda v: str(v).strip().upper() if isinstance(v, str) and v.strip() else None)


def apply_smr_eligibility(edges: pd.DataFrame, demand: pd.DataFrame, cfg: dict, model_cfg: dict, draw: dict | None,
                          sites: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Keep the delivery edges the run's evidence gate admits (model.smr_eligibility).

    Deterministic edges need their evidence class admitted; identity-scenario
    edges additionally need ``identity_scenarios: sample``, a nonzero draw and a
    sampled identity whose BA / ISO supports the edge. Legacy edge tables without
    an evidence basis are kept unchanged.

    The build writes identity-scenario edges with ``eligible_main_case = False`` so
    that no main-case run uses them. An edge admitted by the sampled identity is a
    main-case edge of this draw: its flag is re-derived exactly as the build derives
    it for a deterministic edge (the tier's ``eligible_main_case``, a site that is not
    state-gate blocked, a model-eligible demand unit). Without this the evaluator
    would reject every admitted scenario edge as ``edge_not_eligible``.

    The build also gives scenario edges the cross-BA capacity proxy, because the unit
    has no single BA. When the sampled identity's BA is the site's BA the connection
    is a same-BA connection of this draw: the edge takes the proxy without the
    cross-BA factor (``existing_tx_cap_mw_proxy_same_ba``), the matching total
    capacity, flag and grid-access score. An admitted same-BA scenario edge (T2)
    always qualifies; a same-ISO scenario edge (T3) only when the BAs coincide.
    """
    from smr_dc_learning.integrated.demand_groups import eligibility_options

    elig = eligibility_options({"model": model_cfg})
    if "evidence_basis" not in edges:
        return edges, None
    basis = edges.evidence_basis.fillna("unclassified").astype(str)
    admitted = basis.isin(elig["classes"]) | basis.eq("unclassified")
    scenario = edges.identity_scenario.fillna(False).astype(bool) if "identity_scenario" in edges else pd.Series(False, index=edges.index)
    keep = admitted & ~scenario
    draw_id = int((draw or {}).get("_draw_id", 0) or 0)
    sampled = None
    if elig["identity_scenarios"] == "sample" and draw_id != 0 and scenario.any():
        sampled = sample_identities(demand, draw_id, int(cfg.get("demand", {}).get("projection", {}).get("seed", 20260916)))
        chosen = sampled.set_index("cluster_id")
        ba, iso = _upper(edges.cluster_id.map(chosen.sampled_ba)), _upper(edges.cluster_id.map(chosen.sampled_iso))
        support_ba = _upper(edges.get("identity_support_ba", pd.Series(None, index=edges.index)))
        support_iso = _upper(edges.get("identity_support_iso", pd.Series(None, index=edges.index)))
        match = (support_ba.notna() & support_ba.eq(ba)) | (support_iso.notna() & support_iso.eq(iso))
        sampled_in = admitted & scenario & match
        keep |= sampled_in
        if sampled_in.any():
            edges = edges.copy()
            tiers = cfg.get("edges", {}).get("tiers", {})
            main = edges.delivery_tier.map(lambda t: bool(tiers.get(t, {}).get("eligible_main_case", False)))
            if sites is not None and "state_gate_blocked" in sites:
                blocked = edges.site_id.map(sites.set_index("site_id").state_gate_blocked).fillna(True).astype(bool)
            else:
                blocked = pd.Series(False, index=edges.index)
            if "model_eligible" in demand:
                unit_ok = edges.cluster_id.map(demand.drop_duplicates("cluster_id").set_index("cluster_id").model_eligible).fillna(False).astype(bool)
            else:
                unit_ok = pd.Series(True, index=edges.index)
            edges.loc[sampled_in, "eligible_main_case"] = (main & ~blocked & unit_ok)[sampled_in]
            edges["identity_scenario_admitted"] = sampled_in
            if sites is not None and "balancing_authority" in sites and "existing_tx_cap_mw_proxy_same_ba" in edges:
                from smr_dc_learning.integrated.edges import MISSING_ID_TOKENS

                site_ba = _upper(edges.site_id.map(sites.set_index("site_id").balancing_authority))
                site_ba = site_ba.where(~site_ba.isin(MISSING_ID_TOKENS))
                same = sampled_in & ba.notna() & site_ba.notna() & ba.eq(site_ba) & ~edges.same_balancing_authority.fillna(False).astype(bool)
                if same.any():
                    weight = float(cfg.get("edges", {}).get("grid_access_score", {}).get("same_ba_weight", 0.0))
                    edges.loc[same, "existing_tx_cap_mw_proxy"] = edges.loc[same, "existing_tx_cap_mw_proxy_same_ba"]
                    edges.loc[same, "edge_capacity_mw"] = (edges.loc[same, "existing_tx_cap_mw_proxy"] + edges.loc[same, "upgrade_cap_mw_max"]).round(1)
                    if "grid_access_score" in edges:
                        edges.loc[same, "grid_access_score"] = (edges.loc[same, "grid_access_score"] + weight).round(3)
                    edges.loc[same, "same_balancing_authority"] = True
    return edges[keep.to_numpy(dtype=bool)], sampled


def build_run(cfg: dict, tables: dict, *, policy_id: str, overrides: dict | None = None, draw: dict | None = None,
              clusters: list[str] | None = None, max_clusters: int | None = None, siting_scenario: str | None = None,
              policy_cases: dict | None = None) -> tuple[co.ModelData, ls.LearningState]:
    cases = policy_cases or pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    mig = P.load_yaml(ROOT / "config/integrated/migration_cases.yaml")
    policy = cases[policy_id]
    if draw:
        policy = policy.with_draw(draw)
    params = P.build_params(ROOT, cfg, policy, draw=draw, overrides=overrides, migration_cases=mig)
    solver_cfg = sv.planner_solver_settings(params.cfg.get("solver"))
    if solver_cfg["license_min_days_remaining"] is not None:
        # Fail before projection/assembly; the cached check refreshes on date or licence-file changes.
        sv.ensure_license_horizon(float(solver_cfg["license_min_days_remaining"]))
    demand, sites, edges = tables["demand"], tables["sites"], tables["edges"]
    retained = cfg.get("edges", {}).get("retained_tiers")
    if retained is not None and not params.allowed_tiers <= set(retained):
        raise ValueError("requested delivery tiers were omitted from this input build; enable retained_tiers and rebuild edges")
    cohorts = tables.get("supply_cohorts")
    price_paths = tables.get("outside_price_paths")
    from smr_dc_learning.integrated.national_inputs import rebuild_projection
    # Candidate demand includes only stock unlocked by the actual run's contract
    # case, including overrides; materialized group membership stays fixed.
    projection_cfg = dict(cfg, model=params.cfg)
    projection = rebuild_projection(ROOT, projection_cfg, tables, draw=draw)
    demand, cohorts = projection["panel"], projection["supply_cohorts"]
    price_paths = projection["outside_price_paths"]
    for label, frame, column in (("anchor_demand", demand, "outside_price_dollar_year"), ("outside_price_paths", price_paths, "dollar_year")):
        years = set() if frame is None or column not in frame else set(frame[column].dropna().astype(int))
        if years and years != {int(params.cost_basis_year)}:
            raise ValueError(f"{label}.{column} = {sorted(years)} but model.cost_basis_year = {params.cost_basis_year}; "
                             "rebuild the inputs with the current price_index and cost basis")
    if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
        from smr_dc_learning.integrated.demand_groups import validate_group_model_overrides

        validate_group_model_overrides(params.cfg, tables["full_demand_ledger"], tables["demand_subloads"])
    sp = params.cfg.get("supply_paths", {})
    if sp.get("enabled") and sp.get("capacity_allocation") is not None:
        from smr_dc_learning.integrated.supply_paths import budget_allocation_weights

        # Level shares, growth shares, or an explicit normalized blend:
        # the national annual build budgets are split per cluster before cluster filtering.
        reference_year = min(2050, int(demand.year.max()))
        weights = budget_allocation_weights(demand, str(sp["capacity_allocation"]), start_year=int(params.start_year),
                                            reference_year=reference_year,
                                            level_weight=sp.get("capacity_allocation_level_weight"))
        shared = sp.setdefault("new_capacity_mw_by_cluster_by_kind", {})
        for kind, limit in sp.get("national_new_capacity_mw_by_kind", {}).items():
            supplied = shared.setdefault(kind, {})
            for cid, share in weights.items():
                supplied.setdefault(cid, {int(y): float(v) * share for y, v in limit.items()} if isinstance(limit, dict) else float(limit) * share)
        # Per-technology scalar limits must not bind differently just because
        # the inventory was split into more electrical demand nodes.
        for tech in sp.get("technologies", {}).values():
            tech["max_new_capacity_mw_by_cluster"] = dict(shared.get(tech["kind"], {}), **tech.get("max_new_capacity_mw_by_cluster", {}))
    if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
        # Entirely empty subloads remain in the saved membership/audit ledgers;
        # both annual envelopes must be zero before omitting solver variables.
        positive = demand.groupby("cluster_id")[["demand_expected_mw", "demand_nominal_mw"]].max().gt(0).any(axis=1)
        demand = demand[demand.cluster_id.isin(positive.index[positive])]
    if clusters:
        demand = demand[demand.cluster_id.isin(clusters)]
    elif max_clusters:
        top = demand[demand.year == params.start_year].sort_values("demand_expected_mw", ascending=False).cluster_id.head(max_clusters)
        demand = demand[demand.cluster_id.isin(top)]
    sites, edges, identity_draws = usable_edges(cfg, params, demand, sites, edges, siting_scenario=siting_scenario, draw=draw)
    data = co.ModelData(demand=demand.reset_index(drop=True), sites=sites.reset_index(drop=True), edges=edges.reset_index(drop=True), params=params,
                        supply_cohorts=cohorts, outside_price_paths=price_paths)
    data.identity_draws = identity_draws
    data.demand_reconciliation = projection["reconciliation"]
    data.demand_project_audit = projection["projects"]
    if "groups" in projection:
        data.demand_groups = projection["groups"]
        data.demand_group_years = projection["group_years"]
        data.demand_group_reconciliation = projection["group_reconciliation"]
        data.full_demand_ledger = projection["full_demand_ledger"]
    data.national_projection_scope = "US accounting before optional optimization subset"
    grouped = cfg.get("demand", {}).get("grouping", {}).get("enabled", False)
    if grouped and "groups" in projection and "candidate_tier" in projection["panel"]:
        # MW-weighted reach of this run: national new load down to candidates with a usable edge, and why the rest is not.
        from smr_dc_learning.integrated.demand_groups import candidate_deferral_summary, eligibility_options
        from smr_dc_learning.integrated.smr_reach import candidate_edge_diagnostics, reachable_waterfall

        national = projection["panel"]
        year = min(int(cfg["demand"]["grouping"].get("screening_end_year", 2050)), int(national.year.max()))
        share = eligibility_options({"model": params.cfg})["regional_residual_share"]
        scope = "national" if not (clusters or max_clusters) else "national_panel_run_cluster_subset"
        # Match evaluator.tier_ok, including the explicit spatial-relaxation case.
        # Keep the planner's original edge universe unchanged.
        report_edges = edges[edges.delivery_tier.isin(params.allowed_tiers)] if params.spatial_constraints else edges
        # In a subset run the waterfall's candidate_without_usable_edge also holds the candidates the run left out.
        data.smr_reach_waterfall = reachable_waterfall(national, report_edges, year=year, residual_share=share).assign(scope=scope)
        subset = None if scope == "national" else demand.cluster_id.unique()
        diagnostics = candidate_edge_diagnostics(national, report_edges, year=year, run_clusters=subset).assign(scope=scope)
        tier_excluded = diagnostics.usable_edges.eq(0) & diagnostics.cluster_id.isin(edges.cluster_id)
        diagnostics.loc[tier_excluded, "reason"] = "delivery_tiers_disabled_for_run"
        diagnostics.loc[tier_excluded, "reason_class"] = "run_scope"
        data.candidate_edge_diagnostics = diagnostics
        projects = projection.get("projects")
        if projects is not None and {"deferral_years", "service_year_used"} <= set(projects.columns) and "demand_group_mapping" in tables:
            data.demand_deferral_summary = candidate_deferral_summary(projects, tables["demand_group_mapping"], projection["groups"], year)
    case = params.cfg.get("learning_case", "base")
    sets = ls.build_component_sets(ROOT, list(params.designs), case,
                                   foak_escalation=float(params.draw.get("foak_escalation", params.cfg.get("foak_escalation", 0.0))),
                                   factory_lr_multiplier=float(params.draw.get("factory_learning_rate_multiplier", 1.0)),
                                   onsite_lr_multiplier=float(params.draw.get("onsite_learning_rate_multiplier", 1.0)))
    state = ls.LearningState(sets, clock=params.cfg.get("learning_clock", "order"))
    return data, state


def run_case(cfg: dict, tables: dict, *, run_id: str, out_dir: Path, policy_id: str, overrides: dict | None = None,
             draw: dict | None = None, clusters: list[str] | None = None, max_clusters: int | None = None, siting_scenario: str | None = None,
             log=None, write: bool = True, policy_cases: dict | None = None,
             checkpoint_dir: Path | None = None, resume: bool = False) -> dict:
    if resume and checkpoint_dir is None:
        raise ValueError("resume requires checkpoint_dir")
    t0 = time.time()
    input_files = outputs.input_files_for_run(tables["dir"]) if "dir" in tables else {}
    provenance = tables.get("_loaded_provenance")
    if provenance is None:
        provenance = outputs.capture_provenance(ROOT, input_files, phase="before_run_assembly")
    else:
        outputs.validate_provenance(ROOT, provenance)
    data, state = build_run(cfg, tables, policy_id=policy_id, overrides=overrides, draw=draw, clusters=clusters,
                            max_clusters=max_clusters, siting_scenario=siting_scenario, policy_cases=policy_cases)
    coord = co.Coordinator(data, state, smr_allowed=data.params.smr_allowed, log=log)
    projection_keys = ("years", "macro", "projection")
    reference_demand = tables.get("config", cfg).get("demand", {})
    projection_meta = dict(
        build_reference_projection={key: reference_demand.get(key) for key in projection_keys},
        run_projection={key: cfg.get("demand", {}).get(key) for key in projection_keys})
    if checkpoint_dir is None:
        records = coord.run()
    else:
        context = dict(run_id=run_id, config=cfg, provenance=provenance, **projection_meta)
        records = coord.run(checkpoint_dir=checkpoint_dir, resume=resume, checkpoint_context=context)
    if not write:
        outputs.validate_provenance(ROOT, provenance)
        from smr_dc_learning.integrated import ledgers as lg
        ledgers = lg.build_ledgers(records, data, run_id)
        return dict(ledgers=ledgers, headline=lg.headline(ledgers, data), records=records, data=data, wall_seconds=time.time() - t0)
    res = outputs.write_run(Path(out_dir), run_id, records, data, root=ROOT, inputs=input_files,
                            config=dict(policy=policy_id, planner=coord.mode, overrides=overrides or {}, draw=draw or {}, clusters=clusters,
                                        max_clusters=max_clusters, siting_scenario=siting_scenario,
                                        resolved_input_config=cfg),
                            extra_meta={"resolved_input_config": cfg, **projection_meta,
                                        **({"checkpoint": coord.checkpoint_info} if checkpoint_dir is not None else {})},
                            provenance=provenance,
                            wall_seconds=time.time() - t0)
    res["records"] = records
    res["data"] = data
    res["wall_seconds"] = time.time() - t0
    return res

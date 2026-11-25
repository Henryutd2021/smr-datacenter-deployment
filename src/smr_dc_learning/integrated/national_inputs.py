"""Build and re-evaluate the evidence-labelled national demand input contract."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.integrated import demand as dm
from smr_dc_learning.integrated import geo, schema
from smr_dc_learning.integrated.demand_projection import project_demand
from smr_dc_learning.integrated.macro_demand import load_forecast, select_price_index
from smr_dc_learning.integrated import price_stack as ps


def build_supply_cohorts(root, cfg, panel):
    vintage = int(cfg["demand"]["data_vintage_year"])
    stock = panel[panel.year == vintage].set_index("cluster_id").demand_existing_mw
    path = cfg.get("inputs", {}).get("supply_cohorts")
    if path:
        cohorts = pd.read_csv(Path(root) / path)
        actual = cohorts.groupby("cluster_id").load_mw.sum()
        if not actual.index.isin(stock.index).all() or not np.allclose(actual.reindex(stock.index, fill_value=0), stock, atol=1e-6, rtol=0):
            raise ValueError("external supply cohorts must reconcile all base-year existing demand")
        cohorts["base_load_year"] = vintage
        return cohorts
    # No expiry or incumbent supply mix is observed in the inventory. Unknown
    # contracts stay unknown; ModelData selects the labelled structural case.
    cohorts = stock[stock > 0].rename("load_mw").reset_index()
    cohorts["cohort_id"] = "unknown_incumbent_contract"
    cohorts["base_load_year"] = vintage
    cohorts["available_from_year"] = vintage
    cohorts["contract_end_year"] = np.nan
    cohorts["current_supply"] = "grid"
    cohorts["exit_cost_usd_per_kw"] = 0.0
    cohorts["conversion_cost_usd_per_kw"] = 0.0
    cohorts["evidence_status"] = "unknown_contract_grid_counterfactual_zero_switch_cost_lower_bound"
    return cohorts


def build_price_paths(attrs, index, years, *, base_year, index_base_year=None):
    index = index.sort_values("year")
    reference = base_year if index_base_year is None else int(index_base_year)
    if index.year.duplicated().any() or reference not in set(index.year):
        raise ValueError("price index must contain a unique observed base year")
    values = index.price_index.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("price index must be finite and positive")
    years = np.asarray(list(years), dtype=int)
    if min(years) < index.year.min():
        raise ValueError("price path predates the source index")
    factors = np.interp(years, index.year, values) / float(index.loc[index.year == reference, "price_index"].iloc[0])
    rows = []
    for r in attrs.itertuples():
        for year, factor in zip(years, factors):
            rows.append(dict(cluster_id=r.cluster_id, region=r.region, option_id="grid", year=int(year),
                price_usd_per_mwh=float(r.outside_price_usd_per_mwh) * factor, price_basis="base_energy_delivery",
                dollar_year=base_year, source_id="|".join(sorted(set(index.source_id.astype(str)))),
                price_level_year=base_year, index_reference_year=reference,
                level_alignment="same_year" if reference == base_year else f"constant_real_level_{base_year}_to_{reference}_assumption",
                provenance_status="regional_level_national_real_trend_proxy" + ("_terminal_hold" if year > index.year.max() else "")))
    return pd.DataFrame(rows)


def projected_prices(root, cfg, attrs, years, draw=None):
    """Retain local price levels; link the EIA high-demand real trend explicitly."""
    pcfg = cfg["demand"]["price_projection"]
    inputs = dict(cfg["inputs"], electricity_price_case=pcfg["source_case"], electricity_price_sector=pcfg["sector"])
    index = select_price_index(root, dict(cfg, inputs=inputs))
    draw = draw or {}
    scenario = draw.get("macro_scenario", cfg["demand"]["macro"]["scenario"])
    weight = max(0., 2. * float(draw["macro_demand_quantile"]) - 1.) if "macro_demand_quantile" in draw else float(scenario in {"high", "epri_high"})
    weight = weight if pcfg.get("link_macro_high_case", False) else 0.
    if weight > 0:
        high = select_price_index(root, dict(cfg, inputs=dict(inputs, electricity_price_case="high_electricity_demand")))
        if not index.year.equals(high.year):
            raise ValueError("coupled price scenarios require identical annual source years")
        index["price_index"] = (1 - weight) * index.price_index + weight * high.price_index
    price_year = int(attrs.outside_price_dollar_year.iloc[0]) if "outside_price_dollar_year" in attrs else 2024
    if int(pcfg["index_base_year"]) != price_year and pcfg.get("level_alignment") != f"hold_{price_year}_real_level_to_{pcfg['index_base_year']}":
        raise ValueError("different price-level and index-base years require an explicit constant-real-level alignment assumption")
    prices = build_price_paths(attrs, index, years, base_year=price_year, index_base_year=pcfg["index_base_year"])
    prices["macro_high_price_weight"] = weight
    prices["price_trend_interpretation"] = "coupled_EIA_demand_price_scenario_interpolation" if weight else "EIA_reference_national_real_trend"
    return prices


def capacity_price_case(root, cfg, ledger):
    """The demand ledger under the run's capacity price case (demand.price_projection.capacity_price_case).

    The input build records the case its outside prices use; a run that selects another case swaps the capacity
    adder of LMP-priced rows (``price_stack.with_capacity_case``) before price paths and groups are rebuilt.
    """
    case = cfg["demand"].get("price_projection", {}).get("capacity_price_case")
    if case is None:
        return ledger
    built = set(ledger["capacity_price_case"].dropna()) if "capacity_price_case" in ledger else set()
    if not built:
        raise ValueError("the input build records no capacity_price_case; rebuild with scripts/build_integrated_inputs.py --only demand")
    if built == {case}:
        return ledger
    stack = ps.PriceStackConfig(**dm.load_config(Path(root) / cfg["inputs"]["scenario_base"])["price_stack"])
    return ps.with_capacity_case(ledger, stack, case, basis_year=int(cfg["model"].get("cost_basis_year", 2024)),
                                 price_index=cfg["price_index"])


def rebuild_projection(root, cfg, tables, draw=None):
    """Apply draws on detailed national IDs, then aggregate fixed model groups.

    Call before geographic filtering. Otherwise a two-cluster test would receive
    the entire US residual, silently changing the question being optimized.
    """
    grouped = bool(cfg["demand"].get("grouping", {}).get("enabled", False))
    if grouped:
        from smr_dc_learning.integrated.input_provenance import GROUPING_TABLES

        missing = [name for name in GROUPING_TABLES if name not in tables]
        if missing:
            raise ValueError(f"grouped demand inputs missing {missing}; rebuild national demand inputs")
    cl = tables["demand_clusters"]
    old = capacity_price_case(root, cfg, tables["full_demand_ledger"] if grouped else tables["demand"])
    bounds = cfg["demand"].get("years", [int(old.year.min()), int(old.year.max())])
    years = range(int(bounds[0]), int(bounds[1]) + 1)
    macro = load_forecast(root, cfg, years, draw=draw)
    result = project_demand(tables["records"], cl, macro, cfg["demand"], draw=draw)
    panel = result["panel"]
    columns = [c for c in old if c not in panel and c != "existing_load_base_mw"]
    attrs = old.drop_duplicates("cluster_id")[["cluster_id", *columns]]
    panel = panel.merge(attrs, on="cluster_id", how="left", validate="many_to_one")
    vintage = int(cfg["demand"]["data_vintage_year"])
    base = panel[panel.year == vintage].set_index("cluster_id").demand_existing_mw
    panel["existing_load_base_mw"] = panel.cluster_id.map(base)
    result["panel"] = schema.ANCHOR_DEMAND.validate(panel)
    cohorts = tables.get("full_supply_cohorts" if grouped else "supply_cohorts")
    if cohorts is not None:
        cohorts = cohorts.copy()
        prior = old[old.year == vintage].set_index("cluster_id").demand_existing_mw
        scale = base.div(prior.replace(0, np.nan)).fillna(0)
        cohorts["load_mw"] *= cohorts.cluster_id.map(scale)
    result["supply_cohorts"] = cohorts
    result["outside_price_paths"] = projected_prices(root, cfg, old.drop_duplicates("cluster_id"), years, draw)
    if grouped:
        from smr_dc_learning.integrated.demand_groups import aggregate_grouped_demand

        aggregated = aggregate_grouped_demand(
            panel, cohorts, result["outside_price_paths"], tables["demand_group_mapping"],
            tables["demand_subloads"], tables["demand_groups"], cfg,
        )
        # National/project uncertainty is resolved on the unchanged detailed IDs;
        # fixed membership only changes the representation passed to the model.
        result["full_demand_ledger"] = panel
        result["panel"] = schema.ANCHOR_DEMAND.validate(aggregated["panel"])
        result["supply_cohorts"] = aggregated["supply_cohorts"]
        result["outside_price_paths"] = aggregated["outside_price_paths"]
        result["group_years"] = aggregated["group_years"]
        result["group_reconciliation"] = aggregated["reconciliation"]
        result["groups"] = aggregated["groups"]
    return result


def build_national_demand(root, cfg, out_dir=None):
    from smr_dc_learning.integrated.demand_history import audit_project_history
    from smr_dc_learning.integrated.demand_inventory import build_inventory, build_regional_nodes
    from smr_dc_learning.integrated.input_provenance import bind_stage_provenance, validate_upstream_inputs

    root = Path(root)
    out = Path(out_dir) if out_dir else root / cfg["output"]["processed_dir"]
    icfg, dcfg = cfg["inputs"], cfg["demand"]
    if dcfg["inventory"].get("geography", "us") != "us":
        raise ValueError("national US macro reconciliation requires geography=us; filter physical eligibility downstream")
    validate_upstream_inputs(root, cfg)
    inv = build_inventory(root, cfg, dm._tier_params(root))
    cl, members = inv["clusters"], inv["members"]
    allocation = dcfg.get("future_allocation", {})
    method = allocation.get("method", "regional_fibre")
    if method == "regional_fibre":
        if not allocation.get("regional_nodes", True):
            raise ValueError("regional_fibre allocation requires regional_nodes")
        future = build_regional_nodes(root, cfg, dm._tier_params(root), members=members)
        cl = cl.assign(future_weight=0.0)
        cl = pd.concat([cl, future], ignore_index=True)
    elif method == "existing_share":
        cl = cl.assign(future_weight=cl.avg_load_mw)
    else:
        raise ValueError(f"unknown future allocation method: {method}")
    pipeline, counts, audit = dm.assign_pipeline(inv["national"], cl, dcfg, dm._tier_params(root))
    history = audit_project_history(root, cfg, pipeline)
    years = range(int(dcfg["years"][0]), int(dcfg["years"][1]) + 1)
    macro = load_forecast(root, cfg, years)
    result = project_demand(pipeline, cl, macro, dcfg)
    panel = result["panel"]
    from smr_dc_learning.integrated.demand_inventory import IDENTITY_COLUMNS

    columns = ["site_id", "state_abb", "iso", "region", "utility_name", "balancing_authority", "lat_load_weighted", "lon_load_weighted",
               "tier", "operator_class", "operator", "hyperscale_share", "series_id", "is_proxy", "retail_industrial_usd_per_mwh",
               "evidence_tier", "member_radius_km", "geographic_evidence", "model_eligible", "receiving_node_id", "spatial_cluster_id", "is_synthetic",
               *[c for c in IDENTITY_COLUMNS if c in cl]]
    attrs = cl[columns].rename(columns={"site_id": "cluster_id", "state_abb": "state", "utility_name": "utility",
                                         "lat_load_weighted": "lat", "lon_load_weighted": "lon"})
    facilities = pd.read_csv(root / icfg["siting_dir"] / "layers/peeringdb_facilities_us.csv")
    cx, cy = geo.to_albers(attrs.lon.to_numpy(), attrs.lat.to_numpy())
    fibre = cfg["edges"]["fibre_access_score"]
    attrs = pd.concat([attrs.reset_index(drop=True), dm.fibre_access_score(cx, cy, facilities, float(fibre["dist_ix_km_scale"]), float(fibre["net_count_scale"]))], axis=1)
    attrs["x_albers"], attrs["y_albers"] = cx, cy
    attrs["grid_node_id"] = attrs.receiving_node_id
    scen = dm.load_config(root / icfg["scenario_base"])
    price_year = int(scen.get("price_year", 2024))
    attrs = attrs.merge(dm.outside_price(cl, root / icfg["price_contract"], price_year, ps.PriceStackConfig(**scen["price_stack"]),
                                         basis_year=int(cfg["model"].get("cost_basis_year", 2024)), price_index=cfg["price_index"],
                                         capacity_case=dcfg["price_projection"].get("capacity_price_case")),
                        on="cluster_id", validate="one_to_one")
    attrs = attrs.merge(dm.willingness(cl, members, pipeline, dcfg["clean_firm_willingness"]), on="cluster_id", validate="one_to_one")
    attrs["uncertainty_distribution_id"] = "macro_demand_quantile;project_events;service_year_shift_years;existing_load_growth_rate;demand_ramp_years_multiplier"
    base = panel[panel.year == int(dcfg["data_vintage_year"])].set_index("cluster_id").demand_existing_mw
    attrs["existing_load_base_mw"] = attrs.cluster_id.map(base)
    panel = schema.ANCHOR_DEMAND.validate(panel.merge(attrs, on="cluster_id", validate="many_to_one"))
    cohorts = build_supply_cohorts(root, cfg, panel)
    price_path = icfg.get("electricity_price_index", "data/inputs/datacenter_forecasts/price_index.csv")
    prices = projected_prices(root, cfg, attrs, years)
    ref = result["reconciliation"].set_index("year").loc[int(dcfg.get("waterfall_year", 2040))]
    waterfall = pd.DataFrame([
        dict(stage="national_consumption", mw=ref.total_avg_mw, note="macro consumption scenario; no extra realization multiplier"),
        dict(stage="surviving_stock", mw=ref.stock_mw, note="macro-calibrated vintage stock, survival and efficiency"),
        dict(stage="announced_projects", mw=ref.announced_modelled_mw, note="conditional project priors and ramp-up"),
        dict(stage="unannounced_and_unresolved", mw=ref.unannounced_unresolved_mw, note="includes inventory gaps; explicitly hypothetical regional allocation"),
    ])
    tables = dict(anchor_demand=panel, anchor_demand_pipeline_records=pipeline, demand_clusters=cl,
                  demand_inventory_members=members, demand_macro_path=macro, demand_reconciliation=result["reconciliation"],
                  demand_project_audit=result["projects"], demand_source_coverage=inv["coverage"],
                  demand_spatial_clusters=inv["spatial_summary"], demand_excluded_geography=inv["excluded_geography"],
                  pipeline_coverage_audit=audit, demand_waterfall_static=waterfall, supply_cohorts=cohorts,
                  outside_price_paths=prices, demand_history_probabilities=history["probabilities"])
    grouped = bool(dcfg.get("grouping", {}).get("enabled", False))
    reach = None
    if grouped:
        from smr_dc_learning.integrated.demand_groups import (aggregate_grouped_demand, build_demand_groups,
                                                              candidate_deferral_summary, load_reachability_universe)

        reach = load_reachability_universe(root, cfg)
        grouping = build_demand_groups(panel, members, cohorts, cfg, reach=reach)
        aggregated = aggregate_grouped_demand(
            panel, cohorts, prices, grouping["mapping"], grouping["subloads"], grouping["groups"], cfg,
        )
        flags = ["is_smr_candidate", "candidate_tier", "nominal_watchlist", "large_group_audit_flag"]
        classified_members = grouping["members"].drop(columns=flags, errors="ignore").merge(
            aggregated["groups"][["demand_group_id", *flags]], on="demand_group_id", how="left", validate="many_to_one",
        )
        tables.update(
            full_demand_ledger=panel, full_supply_cohorts=cohorts, full_outside_price_paths=prices,
            demand_group_mapping=grouping["mapping"], demand_groups=aggregated["groups"],
            demand_group_members=classified_members, demand_subloads=grouping["subloads"],
            demand_group_years=aggregated["group_years"], demand_group_reconciliation=aggregated["reconciliation"],
            demand_smr_market_by_evidence=aggregated["market_by_evidence"],
            # How much of the announced load (nationally and in the SMR candidate groups) rests on deferred records.
            demand_deferral_summary=candidate_deferral_summary(
                result["projects"], grouping["mapping"], aggregated["groups"],
                year=int(dcfg["grouping"].get("screening_end_year", 2050))),
        )
        panel = schema.ANCHOR_DEMAND.validate(aggregated["panel"])
        tables.update(anchor_demand=panel, supply_cohorts=aggregated["supply_cohorts"],
                      outside_price_paths=aggregated["outside_price_paths"])
    out.mkdir(parents=True, exist_ok=True)
    resolved_cfg = dict(cfg, output=dict(cfg["output"], processed_dir=str(out.resolve())))
    (out / "build_config.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False))
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        table.to_parquet(out / f"{name}.parquet", index=False)
    five = result["reconciliation"][result["reconciliation"].year.between(2030, 2060) & result["reconciliation"].year.mod(5).eq(0)].copy()
    five["net_change_mw_since_previous_report"] = five.total_avg_mw.diff()
    five.to_csv(out / "demand_five_year_states.csv", index=False)
    (out / "demand_history_audit.json").write_text(json.dumps(history["summary"], indent=2, default=str))
    meta = schema.BuildMeta("anchor_demand_national",
        inputs={"national": f"{icfg['national_dir']}/us_datacenters_clean.csv", "pnnl_capacity": f"{icfg['capacity_dir']}/pnnl_capacity.csv",
                "national_links": f"{icfg['national_dir']}/national_links.csv", "production_sites": icfg["production_sites"],
                "peeringdb": f"{icfg['siting_dir']}/layers/peeringdb_facilities_us.csv", "scenario_base": icfg["scenario_base"],
                "state_boundaries": "data/raw/geo/cb_2023_us_state_5m.zip", "iso_boundaries": "data/raw/iso_regions/dc_demand_by_region_iso_layer.geojson",
                "retail_tariffs": icfg.get("eia861_zip", "data/raw/eia861/f8612024.zip"),
                "utility_boundaries": f"{icfg.get('geo_dir', 'data/raw/geo')}/hifld_electric_retail_service_territories.gpkg",
                "forecasts_config": dcfg["macro"]["forecasts_config"], "forecast_manifest": "data/inputs/datacenter_forecasts/manifest.json",
                "electricity_price_index": price_path, "price_contract": icfg["price_contract"]},
        row_counts=dict(anchor_demand=len(panel), clusters=len(cl), pipeline_records=len(pipeline), **counts),
        parameters=dict(demand=dcfg, price_year=price_year, history_summary=history["summary"]), assumptions=[
            "National facility electricity consumption scenarios, fixed 8760-hour model years; forecast uncertainty is not a second realization discount.",
            "2026 vintage stock is calibrated to an interpolated macro scenario, not a measured 2026 national total; source inventories supply spatial shares.",
            "Project priors, completion timing, ramps and spatial future weights are explicitly uncalibrated scenario assumptions when history is unavailable.",
            "Unannounced/unresolved residual closes total demand exactly; it is not a claim to know future facility locations or missing capacities.",
            "Unknown contracts remain undated; locked/open/turnover are structural bounds, not estimated adoption probabilities. Default zero switch cost is a lower bound, not a measurement.",
            "Grid price levels retain local LMP/tariff variation; future real trend is a sourced national proxy, held constant beyond its horizon.",
            "Detailed receiving nodes preserve inventory identities; grouped model subloads retain price/service distinctions and member-level delivery evidence.",
            "When grouping is enabled, each national project/stock draw is projected on the original detailed ledger and then aggregated through fixed group membership; threshold screening never removes accounting demand.",
            "Electrical identity is a candidate set: utility::BA::ISO records of every service territory a member may lie in (precise point containment, or a plausible-location circle around a city centroid). A shared BA or ISO is adopted only when every candidate agrees; a utility is never adopted from an ambiguous set.",
            "Evidence classes (demand_groups.EVIDENCE_CLASSES) decide which delivery tiers a unit may hold; model.smr_eligibility decides at run time which classes may become SMR candidates, whether identity scenarios are sampled and what share of the regional residual is serviceable. Accounting pools remain accounting only.",
            "Regional residual units are state x BA allocation units (future_allocation.regional_units); their points are load-weighted member centroids, an allocation scenario, never an observed facility or a private-wire location.",
        ])
    if grouped:
        meta.row_counts.update(demand_groups=len(tables["demand_groups"]),
                               demand_subloads=int(panel.cluster_id.nunique()),
                               full_demand_ledger=len(tables["full_demand_ledger"]),
                               demand_group_members=len(tables["demand_group_members"]))
        if reach is not None:
            # The merge reachability universe is a build input: its patch tables and plant list are hashed.
            meta.inputs.update(reach.inputs)
            meta.row_counts["reachability_universe_points"] = len(reach)
    filenames = [f"{name}.{extension}" for name in tables for extension in ("csv", "parquet")]
    filenames += ["demand_five_year_states.csv", "demand_history_audit.json"]
    bind_stage_provenance(meta, "demand", root, cfg, out, output_names=filenames)
    meta.write(out / "build_meta_anchor_demand.json", root)
    return dict(panel=panel, pipeline=pipeline, waterfall=waterfall, audit=audit, meta=meta,
                group_members=tables.get("demand_group_members"))

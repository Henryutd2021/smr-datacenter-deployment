"""National demand input preparation.

Capacity inventories supply operating-stock weights and announced project records.
The sole annual demand builder is ``national_inputs.build_national_demand``;
``demand_projection.project_demand`` reconciles stock, project ramps and unresolved
future demand to the national consumption path before optimization.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.data import dc_load, lmp
from smr_dc_learning.integrated import geo
from smr_dc_learning.integrated import price_stack as ps
from smr_dc_learning.data.dc_load import CLASS_TO_TIER

PIPELINE_LATENCY_FLEXIBLE = ("mixed", "ai_training", "flexible", "unknown")


def load_config(path: Path | str) -> dict:
    def merge(base, override):
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merge(base[key], value)
            else:
                base[key] = value
        return base

    def read(current, visited):
        current = Path(current).resolve()
        if current in visited:
            raise ValueError(f"configuration inheritance cycle at {current}")
        with current.open() as handle:
            cfg = yaml.safe_load(handle)
        if not isinstance(cfg, dict):
            raise ValueError(f"configuration must be a mapping: {current}")
        parent = cfg.pop("extends", None)
        if not parent:
            return cfg
        parents = parent if isinstance(parent, list) else [parent]
        inherited = {}
        for item in parents:
            inherited = merge(inherited, read(current.parent / item, visited | {current}))
        return merge(inherited, cfg)

    cfg = read(path, set())
    dcfg = cfg.get("demand", {})
    for key in ("cluster_radius_km", "service_year_spread_years", "existing_load_eligible"):
        if key in dcfg:
            raise ValueError(f"removed demand setting {key!r}; use national inventory, central service dates and supply turnover")
    for section in ("inventory", "macro"):
        if "enabled" in dcfg.get(section, {}):
            raise ValueError(f"demand.{section}.enabled was removed; national inventory and macro accounting are mandatory")
    for key in ("existing_load_eligible", "terminal_demand_extension"):
        if key in cfg.get("model", {}):
            raise ValueError(f"removed model setting {key!r}; stock stays in demand and the last demand year extends through the model tail")
    return cfg


def _tier_params(root: Path) -> dc_load.TierParams:
    cfg = yaml.safe_load(open(root / "config/data_layer.yaml")).get("load_tiers")
    return dc_load.TierParams.from_dict(cfg) if cfg else dc_load.TierParams.default()


def fibre_access_score(x: np.ndarray, y: np.ndarray, facilities: pd.DataFrame, dist_scale_km: float, net_scale: float) -> pd.DataFrame:
    """PeeringDB proximity / density proxy in [0, 1]; a fibre-rich proxy, not a fibre route."""
    fx, fy = geo.to_albers(facilities.lon.values, facilities.lat.values)
    txy = np.column_stack([fx, fy])
    pxy = np.column_stack([x, y])
    d, _i = geo.nearest(pxy, txy)
    within = geo.within_radius(pxy, txy, 50_000.0)
    net = np.array([float(facilities.net_count.values[ix].sum()) if len(ix) else 0.0 for ix in within])
    d_km = d[:, 0] / 1000.0
    score = 0.5 * np.exp(-d_km / dist_scale_km) + 0.5 * np.minimum(1.0, net / net_scale)
    return pd.DataFrame(dict(dist_ix_facility_km=d_km, ix_net_count_50km=net, fibre_access_score=score))


def outside_price(clusters: pd.DataFrame, contract: Path, price_year: int, stack: ps.PriceStackConfig, *,
                  basis_year: int, price_index: dict[int, float], capacity_case: str | None = None) -> pd.DataFrame:
    """Delivered grid price level per cluster in ``basis_year`` real dollars: mean zonal LMP + delivery + capacity adders
    in organised markets, the EIA-861 industrial retail level outside them. LMP and retail
    levels are ``price_year`` dollars; the adders carry their own dollar years and the capacity adder follows
    ``capacity_case`` (``PriceStackConfig.in_dollars_of``). Premia are buyer value."""
    level = float(price_index[int(basis_year)]) / float(price_index[int(price_year)])
    stack = stack.in_dollars_of(int(basis_year), price_index, capacity_case=capacity_case)
    rows = []
    cache: dict[str, float] = {}
    for r in clusters.itertuples(index=False):
        sid = r.series_id
        adder = ps.flat_adder(pd.Series(r._asdict()), stack)
        iso = str(r.iso or "")
        retail = getattr(r, "retail_industrial_usd_per_mwh", np.nan)
        if sid not in cache:     # every row reports its series' mean LMP, retail-priced rows included
            cache[sid] = float(np.mean(lmp.load_price_series(contract, sid, price_year))) * level
        if iso.startswith("NONISO") and retail == retail:
            price, basis, delivery, capacity = float(retail) * level, "retail_eia861", 0.0, 0.0
        else:
            delivery, capacity = adder["delivery"], adder["capacity"]
            price, basis = cache[sid] + delivery + capacity, "lmp_plus_adders"
        rows.append(dict(cluster_id=r.site_id, lmp_mean_usd_per_mwh=cache.get(sid, np.nan), delivery_adder_usd_per_mwh=delivery, capacity_adder_usd_per_mwh=capacity,
                         outside_price_usd_per_mwh=price, outside_price_basis=basis, outside_price_dollar_year=int(basis_year),
                         capacity_price_case=capacity_case, retail_price_usd_per_mwh=float(retail) * level if retail == retail else np.nan))
    return pd.DataFrame(rows)


def assign_pipeline(national: pd.DataFrame, clusters: pd.DataFrame, dcfg: dict, tier_params: dc_load.TierParams) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Prepare announced projects using the inventory's fixed demand-node membership.

    Spatial grouping and electrical-node separation happen once in build_inventory.
    This step converts capacity to average load and selects the central service year;
    annual ramps and macro-conditioned probabilities are applied by project_demand.
    """
    statuses = list(dcfg["pipeline_statuses"])
    pipe = national[(national.status_group.isin(statuses)) & (national.row_role == "facility_row")].copy()
    n_all = len(pipe)
    # Records without coordinates cannot join a demand node. They stay in this frame until the load
    # conversion so that the coverage audit reports their load by state instead of dropping them silently.
    if "cluster_id" not in pipe:
        raise ValueError("national inventory membership cluster_id is required; rebuild demand inventory")
    has_xy = pipe.lat.notna() & pipe.lon.notna()
    pipe.loc[~has_xy, "cluster_id"] = None
    px, py = geo.to_albers(pipe.lon.values, pipe.lat.values)
    cx, cy = geo.to_albers(clusters.lon_load_weighted.values, clusters.lat_load_weighted.values)
    centers = pd.DataFrame(dict(x=cx, y=cy), index=clusters.site_id)
    if not pipe.cluster_id.dropna().isin(centers.index).all():
        raise ValueError("national facility membership references an unknown demand node")
    assigned_centers = centers.reindex(pipe.cluster_id)
    pipe["cluster_distance_km"] = np.hypot(px - assigned_centers.x.to_numpy(), py - assigned_centers.y.to_numpy()) / 1000.0
    tier = pipe.operator_class.map(lambda c: CLASS_TO_TIER.get(str(c), "W"))
    occ = tier.map(lambda t: tier_params.tiers.get(t, tier_params.tiers["W"]).occupancy)
    util = tier.map(lambda t: tier_params.tiers.get(t, tier_params.tiers["W"]).utilization)
    pue = tier.map(lambda t: tier_params.tiers.get(t, tier_params.tiers["W"]).pue)
    excluded = tier.map(lambda t: bool(tier_params.tiers.get(t, tier_params.tiers["W"]).excluded))
    it = pd.to_numeric(pipe.it_mw_harmonised, errors="coerce")
    pipe["tier"] = tier
    pipe["capacity_known"] = it.notna()
    imput = str(dcfg.get("unknown_capacity_imputation", "none"))
    it_used = it.copy()
    pipe["capacity_imputed"] = False
    if imput == "class_median":
        med = it.groupby(pipe.operator_class).median()
        fill = pipe.operator_class.map(med)
        if "capacity_source" in pipe:
            fill = fill.mask(pipe.capacity_source.eq("curated_invalid_scope"))
        pipe["capacity_imputed"] = it.isna() & fill.notna()
        it_used = it.fillna(fill)
    elif imput != "none":
        raise ValueError(f"unknown unknown_capacity_imputation {imput!r}")
    pipe["avg_load_uncalibrated_mw"] = np.where(excluded | it_used.isna(), 0.0, it_used * occ * util * pue)
    factor = float(dcfg.get("pipeline_calibration_factor", 1.0))
    pipe["calibration_factor"] = factor
    pipe["avg_load_nominal_mw"] = pipe.avg_load_uncalibrated_mw * factor
    thr = float(dcfg["gw_scale_threshold_mw"])
    cap = pd.to_numeric(pipe.capacity_mw, errors="coerce")
    campus_cap = pd.to_numeric(pipe.campus_capacity_mw, errors="coerce")
    pipe["gw_scale_announcement"] = (cap >= thr) | (campus_cap >= thr)
    pipe["realization_category"] = np.where(pipe.gw_scale_announcement, "gw_scale_announcement", pipe.status_group)
    prob = dcfg["realization_probability"]
    pipe["realization_probability"] = pipe.realization_category.map(lambda k: float(prob[k]))
    pipe["avg_load_expected_mw"] = pipe.avg_load_nominal_mw * pipe.realization_probability
    vintage = int(dcfg["data_vintage_year"])
    lag = dcfg["service_year_lag_years"]
    for status in statuses:
        if not isinstance(lag[status], dict) or set(lag[status]) != {"minimum", "central"}:
            raise ValueError(f"service_year_lag_years.{status} requires minimum and central")
        if not 0 < lag[status]["minimum"] <= lag[status]["central"]:
            raise ValueError(f"invalid service-year lags for {status}")
    ye = pd.to_numeric(pipe.year_expected, errors="coerce")
    minimum_lag = pipe.status_group.map(lambda status: lag[status]["minimum"])
    central_lag = pipe.status_group.map(lambda status: lag[status]["central"])
    reported = ye.notna()
    central = np.where(reported, np.maximum(ye, vintage + minimum_lag), vintage + central_lag)
    pipe["service_year_central"] = central.astype(int)
    pipe["service_year_source"] = np.where(reported, "year_expected", "status_lag")
    lat_map = dcfg["latency_class_by_operator_class"]
    pipe["latency_class"] = pipe.operator_class.map(lambda c: lat_map.get(str(c), "unknown"))
    pipe["training_like"] = pipe.operator_class.astype(str).eq("ai_campus")
    pipe["flexible_class"] = pipe.latency_class.isin(PIPELINE_LATENCY_FLEXIBLE)
    assigned = pipe[pipe.cluster_id.notna()].copy()
    unassigned = pipe[pipe.cluster_id.isna()].copy()
    unassigned["reason"] = np.where(has_xy.reindex(unassigned.index), "no_demand_node", "no_coordinates")
    unassigned["nameplate_mw"] = pd.to_numeric(unassigned.capacity_mw, errors="coerce")
    audit = unassigned.groupby(["reason", "state"], dropna=False).agg(
        n_records=("row_id", "size"), nominal_mw=("avg_load_nominal_mw", "sum"), expected_mw=("avg_load_expected_mw", "sum"),
        nameplate_mw=("nameplate_mw", "sum"), n_unknown_capacity=("capacity_known", lambda s: int((~s).sum())),
        row_ids=("row_id", lambda s: "|".join(map(str, s)))).reset_index()
    located = unassigned[unassigned.reason == "no_demand_node"]
    unlocated = unassigned[unassigned.reason == "no_coordinates"]
    counts = dict(n_pipeline_rows=n_all, n_with_coordinates=int(has_xy.sum()), n_assigned=int(len(assigned)), n_unassigned_with_coordinates=int(len(located)),
                  n_without_coordinates=int(len(unlocated)),
                  n_assigned_unknown_capacity=int((~assigned.capacity_known).sum()), n_imputed=int(assigned.capacity_imputed.sum()),
                  mw_assigned_nominal=float(assigned.avg_load_nominal_mw.sum()), mw_assigned_expected=float(assigned.avg_load_expected_mw.sum()),
                  mw_unassigned_nominal=float(located.avg_load_nominal_mw.sum()),
                  mw_without_coordinates_nominal=float(unlocated.avg_load_nominal_mw.sum()),
                  mw_without_coordinates_expected=float(unlocated.avg_load_expected_mw.sum()),
                  n_gw_scale=int(assigned.gw_scale_announcement.sum()), pipeline_calibration_factor=factor)
    keep = ["row_id", "cluster_id", "cluster_distance_km", "name", "operator_canon", "operator_class", "status_group", "state", "lat", "lon", "capacity_mw",
            "it_mw_harmonised", "tier", "capacity_known", "capacity_imputed", "avg_load_uncalibrated_mw", "calibration_factor", "avg_load_nominal_mw",
            "realization_category", "realization_probability", "avg_load_expected_mw", "gw_scale_announcement", "service_year_central",
            "service_year_source", "latency_class", "flexible_class", "training_like", "year_expected", "in_pnnl"]
    keep += [c for c in ("campus_id", "coordinate_precision", "source_ids", "capacity_source", "inventory_source") if c in assigned]
    return assigned[keep].reset_index(drop=True), counts, audit


def willingness(clusters: pd.DataFrame, members: pd.DataFrame, pipeline: pd.DataFrame, wcfg: dict) -> pd.DataFrame:
    """Clean-firm procurement willingness proxy in [0, 1] from operator classes (expected-MW weighted) with a bonus for
    operators with public 24/7 CFE / nuclear statements; the *requirement* follows ``requirement_mode``:
    proxy_preferred_only never sets ``required``; evidence requires a listed operator; proxy_thresholds uses the score."""
    w = wcfg["operator_class_weight"]
    known = {k.lower() for k in wcfg["known_cfe_operators"]}
    evidence = {k.lower() for k in wcfg.get("evidence_required_operators", []) or []}
    mode = str(wcfg.get("requirement_mode", "proxy_preferred_only"))
    op = members[(members.status_group == "operating") & (~members.excluded.astype(bool))]
    rows = []
    for r in clusters.itertuples(index=False):
        g = op[op.cluster_id == r.site_id]
        p = pipeline[pipeline.cluster_id == r.site_id]
        wt = pd.concat([g.avg_mw.fillna(0), p.avg_load_expected_mw.fillna(0)])
        cls = pd.concat([g.operator_class.astype(str), p.operator_class.astype(str)])
        score = float((cls.map(lambda c: w.get(c, w["unknown"])) * wt).sum() / wt.sum()) if wt.sum() > 0 else w["unknown"]
        top = str(r.operator or "")
        if any(k in top.lower() for k in known):
            score = min(1.0, score + float(wcfg["known_cfe_bonus"]))
        preferred = score >= float(wcfg["clean_firm_preferred_threshold"])
        if mode == "proxy_preferred_only":
            req = "preferred" if preferred else "none"
        elif mode == "proxy_thresholds":
            req = "required" if score >= float(wcfg["clean_firm_required_threshold"]) else ("preferred" if preferred else "none")
        elif mode == "evidence":
            req = "required" if any(k in top.lower() for k in evidence) else ("preferred" if preferred else "none")
        else:
            raise ValueError(f"unknown requirement_mode {mode!r}")
        rows.append(dict(cluster_id=r.site_id, clean_firm_willingness_score=round(score, 3), clean_firm_requirement=req, requirement_mode=mode))
    return pd.DataFrame(rows)



def build_anchor_demand(root: Path | str, cfg: dict, out_dir: Path | str | None = None) -> dict:
    """Build the national inventory-to-macro demand package."""
    from smr_dc_learning.integrated.national_inputs import build_national_demand
    return build_national_demand(root, cfg, out_dir)

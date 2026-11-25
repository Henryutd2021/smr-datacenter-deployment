"""Result ledgers of a central-planner run.

Built from the executed records without double counting: PPA payments are a transfer inside the coalition (buyer and
project ledgers, not the resource cost); ITC / PTC / grants are public cash (ITC at placed-in-service, PTC on actual
eligible generation, grant at order); the loan-guarantee benefit is the borrower's financing saving, reported apart from
public cash with the guaranteed principal as exposure; the clean-firm premium is a willingness-to-pay ceiling. Flows are priced at the
frozen contract prices. Every headline metric carries an observation flag and is NA outside the simulated years.

Bridge ownership and cohort-switching cash are paid at year start; lease, fixed
O&M and energy are paid at year end. Bridge variable costs are already recorded
in ``outside`` and are not charged again from ``bridge_dispatch``. Modern buyer
comparisons require executed ``buyer_counterfactual`` records with cluster_id,
year, start_year_cost_usd and end_year_cost_usd (full baseline buyer cash,
including retained contracts); missing baselines yield NA comparisons. Net service
comparisons also require baseline service_value_usd, so already-clean baseline
supply does not grant an extra clean benefit to SMR. Optional
decision_year/executed fields distinguish rolling forecasts from executed rows.
State supply snapshots are MW observations at five-year intervals, never MW-years.
Deployment and manufacturing counts are individual reactor modules. Historical
``packs`` column names remain compatibility aliases, never six-module groups.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated.coordination import HOURS, ModelData, RunRecords

EMPTY = dict(flows=["edge_id", "site_id", "cluster_id", "design", "year", "mw", "mw_generated", "ppa_price_usd_per_mwh", "contract_id", "batch_id"],
             outside=["cluster_id", "year", "mw", "price", "option"], backup=["site_id", "year", "mw"], export=["site_id", "design", "year", "mw"],
             migration=["from_cluster", "to_cluster", "year", "mw"], upgrades=["asset", "key", "year_started", "year_available", "mw", "cost_usd_per_kw"],
             annual=["year", "design", "cap_packs", "requested_packs", "deployed_packs", "cumulative_packs", "capex_factory_usd_per_kwe"],
             states=["cluster_id", "year", "seasonal_peak_backup_mw"])

SUPPLY_RECORD_COLUMNS = {
    "bridge_investments": ["asset_id", "cluster_id", "technology", "kind", "year_started", "year_available", "retire_year", "mw", "sunk", "capital_cost_usd"],
    "bridge_dispatch": ["asset_id", "cluster_id", "technology", "kind", "year", "mw", "capacity_mw", "firm_capacity_mw", "price", "variable_cost_usd", "fixed_om_cost_usd", "lease_cost_usd"],
    "bridge_exits": ["asset_id", "cluster_id", "technology", "kind", "year", "mw", "cost_usd", "early_exit_cost_usd", "lease_buyout_usd", "retirement_cost_usd", "residual_value_usd"],
    "cohort_conversions": ["cluster_id", "cohort_id", "contract_id", "year", "mw", "switching_cost_usd", "conversion_cost_usd", "exit_cost_usd"],
    "buyer_counterfactual": ["cluster_id", "year", "start_year_cost_usd", "end_year_cost_usd", "executed"],
}
SUPPLY_COST_COLUMNS = [
    "bridge_capital_cost_usd", "bridge_fixed_om_cost_usd", "bridge_lease_cost_usd",
    "bridge_variable_cost_usd", "bridge_exit_net_cost_usd", "bridge_early_exit_cost_usd",
    "bridge_lease_buyout_usd", "bridge_retirement_cost_usd", "bridge_residual_value_usd",
    "cohort_switching_cost_usd", "cohort_conversion_cost_usd", "cohort_exit_cost_usd",
    "supply_start_year_cost_usd", "supply_end_year_cost_usd",
]

CAPITAL_CASH_HEADLINE_FIELDS = (
    "resource_cost_capital_cash_basis_busd", "resource_cost_capital_cash_basis_pv_busd",
    "supply_cost_capital_cash_basis_excluding_penalties_busd",
    "supply_cost_capital_cash_basis_excluding_penalties_pv_busd",
    "smr_construction_committed_cash_busd", "smr_construction_committed_pv_busd",
    "smr_construction_beyond_horizon_cash_busd", "smr_construction_beyond_horizon_pv_busd",
    "capital_cash_cost_basis", "capital_cash_cost_scope", "smr_construction_commitment_scope",
)


def _construction_cash_schedule(deployments, params):
    """Gross overnight capital of recorded orders, including post-period commitments.

    Reuse the financing model's construction profile and start-year payment
    timing. No financing cost, subsidy, operating tail or terminal asset value
    is inferred here. Contract rows cannot duplicate a module's capital.
    """
    columns = ["run_id", "batch_id", "site_id", "design", "national_unit_index", "order_year",
               "cash_year", "construction_cash_usd", "construction_cash_pv_usd",
               "in_executed_period", "pv_base_year", "discount_rate"]
    rows = []
    for r in deployments.itertuples(index=False):
        amount = float(r.capex_factory_usd + r.capex_onsite_usd)
        weights = fin.spend_weights(int(r.cod_year - r.order_year), params.cfg.get("spend_profile", "level"))
        for offset, weight in enumerate(weights):
            year = int(r.order_year) + offset
            cash = amount * float(weight)
            rows.append(dict(run_id=r.run_id, batch_id=r.batch_id, site_id=r.site_id, design=r.design,
                             national_unit_index=r.national_unit_index, order_year=int(r.order_year), cash_year=year,
                             construction_cash_usd=cash,
                             construction_cash_pv_usd=cash * (1 + params.social_rate) ** -(year - params.start_year),
                             in_executed_period=params.start_year <= year < params.start_year + params.decision_years,
                             pv_base_year=params.start_year, discount_rate=params.social_rate))
    return pd.DataFrame(rows, columns=columns)


def _module_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Expose count units while retaining the existing CSV column aliases."""
    columns = {"packs": "modules", "cap_packs": "cap_modules",
               "requested_packs": "requested_modules", "ordered_packs": "ordered_modules",
               "deployed_packs": "deployed_modules", "cumulative_packs": "cumulative_modules",
               "units": "experience_modules"}
    for old, new in columns.items():
        if old in frame:
            frame[new] = frame[old]
    frame["capacity_unit"] = "reactor_module"
    return frame


def _backup_delivered_mw(row, contracts, data, flows):
    """Backup records retain generator MW; charges use reserved receiving MW."""
    if pd.notna(row.get("mw_delivered")):
        return float(row["mw_delivered"])
    contract = contracts.get(row.get("contract_id"))
    edge_id = contract.edge_id if contract is not None else row.get("edge_id")
    if edge_id in data.edge_attr:
        return float(row["mw"]) * data.edge_attr[edge_id].haircut
    batch_id = row.get("batch_id")
    batch_id = batch_id if pd.notna(batch_id) else None
    linked = [c for c in contracts.values() if c.site_id == row["site_id"]
              and c.delivery_start_year <= row["year"] < c.retire_year
              and (not batch_id or _batch_id(c) == batch_id)]
    total = sum(float(getattr(c, "backup_mw", 0.0)) for c in linked)
    if total > 0:
        delivered = sum(float(getattr(c, "backup_mw", 0.0)) * data.edge_attr[c.edge_id].haircut for c in linked)
        return float(row["mw"]) * delivered / total
    active = flows[(flows.site_id == row["site_id"]) & (flows.year == row["year"])]
    if batch_id and "batch_id" in active:
        active = active[active.batch_id == batch_id]
    generated = float(active.mw_generated.sum())
    return float(row["mw"]) * float(active.mw.sum()) / generated if generated > 0 else float(row["mw"])


def _outside_clean_firm(row, data):
    if pd.notna(row.get("clean_firm")):
        return bool(row["clean_firm"])
    cfg = data.params.cfg
    option = cfg.get("outside_options", {}).get(row["option"], {})
    tech = cfg.get("supply_paths", {}).get("technologies", {}).get(row["option"], {})
    return bool(tech.get("clean_firm", option.get("clean_firm", False)))


def _supply_costs(frames):
    """Frozen cash components; variable bridge cost is already in outside records."""
    rows = []
    mapping = {
        "bridge_investments": {"capital_cost_usd": "bridge_capital_cost_usd"},
        "bridge_dispatch": {"fixed_om_cost_usd": "bridge_fixed_om_cost_usd", "lease_cost_usd": "bridge_lease_cost_usd", "variable_cost_usd": "bridge_variable_cost_usd"},
        "bridge_exits": {"cost_usd": "bridge_exit_net_cost_usd", "early_exit_cost_usd": "bridge_early_exit_cost_usd", "lease_buyout_usd": "bridge_lease_buyout_usd", "retirement_cost_usd": "bridge_retirement_cost_usd", "residual_value_usd": "bridge_residual_value_usd"},
        "cohort_conversions": {"switching_cost_usd": "cohort_switching_cost_usd", "conversion_cost_usd": "cohort_conversion_cost_usd", "exit_cost_usd": "cohort_exit_cost_usd"},
    }
    for name, fields in mapping.items():
        for record in frames[name].to_dict("records"):
            values = dict.fromkeys(SUPPLY_COST_COLUMNS, 0.0)
            values.update({target: float(record.get(source, 0.0)) for source, target in fields.items()})
            values["supply_start_year_cost_usd"] = values["bridge_capital_cost_usd"] + values["bridge_exit_net_cost_usd"] + values["cohort_switching_cost_usd"]
            values["supply_end_year_cost_usd"] = values["bridge_fixed_om_cost_usd"] + values["bridge_lease_cost_usd"]
            rows.append(dict(cluster_id=record["cluster_id"], year=record["year_started" if name == "bridge_investments" else "year"], **values))
    return pd.DataFrame(rows, columns=["cluster_id", "year", *SUPPLY_COST_COLUMNS]).groupby(["cluster_id", "year"])[SUPPLY_COST_COLUMNS].sum()


def _counterfactual_rows(frame):
    """Forecast windows remain auditable but never enter executed annual bills."""
    if frame.empty:
        return {}
    if "executed" in frame:
        selected = frame[frame.executed.fillna(False).astype(bool)]
    elif "decision_year" in frame:
        selected = frame[frame.year.eq(frame.decision_year)]
    else:
        selected = frame
    if selected.duplicated(["cluster_id", "year"]).any():
        raise ValueError("buyer_counterfactual has duplicate executed cluster/year rows")
    required = {"start_year_cost_usd", "end_year_cost_usd"}
    if not required <= set(selected):
        raise ValueError("buyer_counterfactual needs start_year_cost_usd and end_year_cost_usd")
    return selected.set_index(["cluster_id", "year"]).to_dict("index")


def _outside_kinds(outside, dispatch, data):
    out = outside.copy()
    known = {(r.asset_id, r.year): r.kind for r in dispatch.itertuples()}
    technologies = data.params.cfg.get("supply_paths", {}).get("technologies", {})
    kinds = []
    for row in out.to_dict("records"):
        kind = row.get("kind")
        if pd.isna(kind):
            kind = known.get((row.get("asset_id"), row["year"]))
        if kind not in {"grid", "onsite"}:
            kind = technologies.get(row["option"], {}).get("kind")
        if kind not in {"grid", "onsite"}:
            kind = row["option"] if row["option"] in {"grid", "onsite"} else "unclassified"
        kinds.append(kind)
    out["kind"] = kinds
    return out


def _state_supply_snapshots(anchors, data, run_id):
    """Five-year point observations, not sums of yearly MW observations."""
    attrs = getattr(data, "cluster_attr", pd.DataFrame(index=data.clusters))
    state_column = "state_abb" if "state_abb" in attrs else "state"
    states = attrs[state_column] if state_column in attrs else pd.Series("UNKNOWN", index=data.clusters)
    state_by_cluster = states.reindex(data.clusters).fillna("UNKNOWN")
    values = ["demand_envelope_mw", "demand_existing_mw", "effective_new_mw", "demand_effective_mw",
              "demand_realized_smr_mw", "new_load_anchored_mw", "existing_load_replaced_mw",
              "unclassified_smr_mw", "grid_supply_mw", "onsite_supply_mw", "unclassified_outside_mw", "demand_unserved_mw"]
    table = anchors.assign(state=anchors.cluster_id.map(state_by_cluster))
    annual = table.groupby(["state", "year"])[values].sum(min_count=1)
    changes = {"demand": "demand_effective_mw", "smr": "demand_realized_smr_mw",
               "new_smr": "new_load_anchored_mw", "existing_smr": "existing_load_replaced_mw",
               "grid": "grid_supply_mw", "onsite": "onsite_supply_mw"}
    rows = []
    for state in sorted(state_by_cluster.unique()):
        previous = None
        for year in range(2030, 2051, 5):
            observed = (state, year) in annual.index
            row = annual.loc[(state, year)].to_dict() if observed else dict.fromkeys(values, np.nan)
            row.update(run_id=run_id, state=state, year=year, observed=observed)
            row["total_supply_mw"] = row["demand_realized_smr_mw"] + row["grid_supply_mw"] + row["onsite_supply_mw"] + row["unclassified_outside_mw"]
            row["supply_balance_residual_mw"] = row["demand_effective_mw"] - row["total_supply_mw"] - row["demand_unserved_mw"]
            for label, column in changes.items():
                row[f"net_change_{label}_mw"] = row[column] - previous[column] if observed and previous is not None and previous["observed"] else np.nan
            rows.append(row)
            previous = row
    return pd.DataFrame(rows)


def _frame(rows: list, name: str) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=EMPTY[name])


def _batch_id(record) -> str:
    return str(getattr(record, "batch_id", "") or getattr(record, "contract_id", "")
               or f"legacy:{record.site_id}:{record.design}:{record.order_year}")


def _energy_frame(rows, contracts, data, *, export=False) -> pd.DataFrame:
    """Keep individual contract prices and disjoint physical/VPPA/export volumes."""
    normalized = []
    for raw in rows:
        row = dict(raw)
        contract = contracts.get(row.get("contract_id"))
        row.setdefault("batch_id", _batch_id(contract) if contract is not None else "")
        row.setdefault("mw_generated", row.get("generated_mw", row["mw"]))
        if not export:
            row.setdefault("contract_id", "")
            frozen_kind = getattr(contract, "load_kind", "legacy") if contract is not None else "legacy"
            frozen_cohort = getattr(contract, "cohort_id", None) if contract is not None else None
            if frozen_cohort is not None and frozen_kind == "legacy":
                frozen_kind = "existing"
            if frozen_kind != "legacy":
                if row.get("load_kind", frozen_kind) != frozen_kind:
                    raise ValueError("Energy record load_kind contradicts its frozen contract")
                if pd.notna(row.get("cohort_id")) and row["cohort_id"] != frozen_cohort:
                    raise ValueError("Energy record cohort_id contradicts its frozen contract")
                row["load_kind"], row["cohort_id"] = frozen_kind, frozen_cohort
            else:
                row.setdefault("cohort_id", frozen_cohort)
                row.setdefault("load_kind", "existing" if pd.notna(row["cohort_id"]) else "legacy")
            if "ppa_price_usd_per_mwh" not in row:
                if contract is None:
                    raise ValueError("Energy record needs a frozen price or a known individual contract_id")
                row["ppa_price_usd_per_mwh"] = (contract.price_usd_per_mwh if row["year"] < contract.end_year
                                                 else contract.tail_price_usd_per_mwh)
            row["mwh"] = row["mw"] * HOURS
            row["cost"] = row["mwh"] * row["ppa_price_usd_per_mwh"]
        near = row.get("cluster_id")
        if near is None:
            sites = data.sites.set_index("site_id")
            near = sites.nearest_cluster_id.get(row["site_id"])
        market = data.outside[near].price_usd_per_mwh * float(data.params.cfg.get("export_price_factor", 0.8)) if near in data.outside else 0.0
        row["market_price_usd_per_mwh"] = float(row.get("price", market)) if export else market
        row["generated_mwh"] = row["mw_generated"] * HOURS
        normalized.append(row)
    columns = EMPTY["export"] if export else EMPTY["flows"]
    return pd.DataFrame(normalized) if normalized else pd.DataFrame(columns=[*columns, "generated_mwh", "market_price_usd_per_mwh", "mwh", "cost", "load_kind", "cohort_id"])


def _batch_shares(row, dep):
    batch_id = row.get("batch_id", "")
    if batch_id and not pd.isna(batch_id):
        return [(str(batch_id), 1.0)]
    eligible = dep[(dep.site_id == row["site_id"]) & (dep.cod_year <= row["year"]) & (dep.retire_year > row["year"])]
    if row.get("design"):
        eligible = eligible[eligible.design == row["design"]]
    weights = eligible.groupby("batch_id").packs.sum()
    return [(key, float(weight / weights.sum())) for key, weight in weights.items()] if len(weights) else []


def _batch_generation(dep, flows, matched, export, data):
    """Attribute unlabelled legacy rows by operating capacity, never mix tagged vintages."""
    rows = []
    for kind, frame in (("physical", flows), ("vppa", matched), ("export", export)):
        for row in frame.to_dict("records"):
            generated = row["generated_mwh"]
            market = generated * row["market_price_usd_per_mwh"]
            edge = data.edge_attr.get(row.get("edge_id"))
            adder = generated * edge.adder_usd_per_mwh if edge is not None else 0.0
            values = dict(generated_mwh=generated,
                          physical_ppa_revenue_usd=row["cost"] if kind == "physical" else 0.0,
                          vppa_market_revenue_usd=market if kind == "vppa" else 0.0,
                          vppa_settlement_usd=row["cost"] - market if kind == "vppa" else 0.0,
                          merchant_export_revenue_usd=market if kind == "export" else 0.0,
                          delivery_cost_usd=adder,
                          variable_cost_usd=generated * data.params.designs[row["design"]].vc_usd_per_mwh)
            for batch_id, share in _batch_shares(row, dep):
                rows.append(dict(batch_id=batch_id, year=row["year"], **{k: v * share for k, v in values.items()}))
    if not rows:
        return {}
    table = pd.DataFrame(rows).groupby(["batch_id", "year"]).sum()
    return table.to_dict("index")


def _support_schedules(dep, contracts, generation, data, finance_records):
    p = data.params
    forecasts, actuals = [], []
    frozen_finance = {row["batch_id"]: row for row in finance_records}
    for batch_id, group in dep.groupby("batch_id", sort=False):
        batch = group.iloc[0]
        design = p.designs[batch.design]
        life = int(batch.retire_year - batch.cod_year)
        linked = [k for k in contracts.values() if _batch_id(k) == batch_id]
        forecast = []
        for year in range(int(batch.cod_year), int(batch.retire_year)):
            volume = sum(k.volume_mwh_per_year / data.edge_attr[k.edge_id].haircut
                         for k in linked if k.delivery_start_year <= year < k.retire_year)
            if not linked and group.legacy_batch.all() and year >= batch.delivery_start_year:
                # Old hand-built records lack contracts; keep their explicit
                # contracted MW, or the historical full-output assumption.
                contracted = float(group.contracted_mw.sum())
                volume = (contracted if contracted > 0 else group.packs.sum() * design.cap_mwe * design.availability) * HOURS
            forecast.append(volume)
        frozen = frozen_finance.get(batch_id, {})
        if "generation_mwh_by_operating_year" in frozen:
            forecast = list(frozen["generation_mwh_by_operating_year"])
            if len(forecast) != life:
                raise ValueError(f"Batch {batch_id} generation forecast must cover its operating lifetime")
        elif frozen.get("export_mw", 0.0):
            forecast = [volume + float(frozen["export_mw"]) * HOURS for volume in forecast]
        actual = [generation.get((batch_id, year), {}).get("generated_mwh", 0.0)
                  for year in range(int(batch.cod_year), int(batch.retire_year))]
        capex = (group.capex_factory_usd_per_kwe + group.capex_onsite_usd_per_kwe) * group.packs * design.cap_mwe * 1000
        kwargs = dict(itc_usd=float((capex * group.itc).sum()),
                      grant_usd=float((group.grant_usd_per_kw * group.packs * design.cap_mwe * 1000).sum()),
                      ptc_usd_per_mwh=p.policy.ptc_value(batch.order_year),
                      cod_offset=int(batch.cod_year - batch.order_year), ptc_years=min(life, int(p.policy.ptc_years)),
                      discount_rate=p.social_rate, order_year=int(batch.order_year), pv_base_year=p.start_year)
        for target, volume in ((forecasts, forecast), (actuals, actual)):
            schedule = fin.public_support_schedule(generation_mwh=volume, **kwargs)
            schedule["batch_id"] = batch_id
            schedule["generation_basis"] = ("frozen_batch_forecast" if frozen else "contracted") if target is forecasts else "recorded"
            target.append(schedule)
    columns = ["batch_id", "cash_year", "operating_year", "itc", "ptc", "grant", "total", "pv_total", "discount_factor", "order_year", "pv_base_year"]
    return tuple(pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=columns) for tables in (forecasts, actuals))


def _capital_spec(row, data):
    design = data.params.designs[row.design]
    return fin.BatchSpec(capex_usd_per_kw=row.capex_factory_usd_per_kwe + row.capex_onsite_usd_per_kwe,
                         cap_mw=float(design.cap_mwe), construction_years=int(row.cod_year - row.order_year),
                         lifetime_years=int(row.retire_year - row.cod_year), wacc=row.wacc,
                         capacity_factor=design.availability, fom_usd_per_kw_yr=design.fom_usd_per_kwe_yr,
                         vc_usd_per_mwh=design.vc_usd_per_mwh, itc=row.itc, grant_usd_per_kw=row.grant_usd_per_kw,
                         spend_profile=data.params.cfg.get("spend_profile", "level"))


def _upgrade_cost(row) -> float:
    for key in ("cost_usd", "network_cost_usd"):
        value = getattr(row, key, None)
        if value is not None and not pd.isna(value):
            return float(value)
    return float(row.mw * row.cost_usd_per_kw * 1000)


def deployments(records: RunRecords, run_id: str) -> pd.DataFrame:
    cols = ["run_id", "site_id", "design", "order_year", "cod_year", "delivery_start_year", "retire_year", "packs", "capex_factory_usd_per_kwe",
            "capex_onsite_usd_per_kwe", "itc", "grant_usd_per_kw", "wacc", "national_unit_index", "unsupported", "no_project_level_support",
            "no_policy_dependence", "contract_id", "ppa_price_usd_per_mwh", "cluster_id", "contracted_mw", "batch_id", "legacy_batch"]
    rows = [dict(run_id=run_id, site_id=c.site_id, design=c.design, order_year=c.order_year, cod_year=c.cod_year, delivery_start_year=c.delivery_start_year,
                 retire_year=c.retire_year, packs=c.packs, capex_factory_usd_per_kwe=c.capex_factory_usd_per_kwe, capex_onsite_usd_per_kwe=c.capex_onsite_usd_per_kwe,
                 itc=c.itc, grant_usd_per_kw=c.grant_usd_per_kw, wacc=c.wacc, national_unit_index=c.national_unit_index, unsupported=not c.supported,
                 no_project_level_support=not c.supported, no_policy_dependence=not c.policy_dependent, contract_id=c.contract_id,
                 ppa_price_usd_per_mwh=c.ppa_price_usd_per_mwh, cluster_id=c.cluster_id, contracted_mw=c.contracted_mw,
                 batch_id=_batch_id(c), legacy_batch=not bool(getattr(c, "batch_id", ""))) for c in records.commitments]
    return _module_counts(pd.DataFrame(rows, columns=cols))


def contracts_table(records: RunRecords, run_id: str) -> pd.DataFrame:
    cols = ["run_id", "contract_id", "site_id", "design", "cluster_id", "edge_id", "order_year", "delivery_start_year", "tenor_years", "end_year",
            "price_usd_per_mwh", "tail_price_usd_per_mwh", "volume_mwh_per_year", "packs", "retire_year", "batch_id", "backup_mw", "network_cost_usd",
            "load_kind", "cohort_id", "switching_cost_usd", "buyer_cap_usd_per_mwh"]
    rows = [dict(run_id=run_id, contract_id=k.contract_id, site_id=k.site_id, design=k.design, cluster_id=k.cluster_id, edge_id=k.edge_id, order_year=k.order_year,
                 delivery_start_year=k.delivery_start_year, tenor_years=k.tenor_years, end_year=k.end_year, price_usd_per_mwh=k.price_usd_per_mwh,
                 tail_price_usd_per_mwh=k.tail_price_usd_per_mwh, volume_mwh_per_year=k.volume_mwh_per_year, packs=k.packs, retire_year=k.retire_year,
                 batch_id=_batch_id(k), backup_mw=getattr(k, "backup_mw", 0.0), network_cost_usd=getattr(k, "network_cost_usd", 0.0),
                 load_kind=getattr(k, "load_kind", "legacy"), cohort_id=getattr(k, "cohort_id", None),
                 switching_cost_usd=getattr(k, "switching_cost_usd", 0.0), buyer_cap_usd_per_mwh=getattr(k, "buyer_cap_usd_per_mwh", None))
            for k in records.contracts]
    return _module_counts(pd.DataFrame(rows, columns=cols))


def build_ledgers(records: RunRecords, data: ModelData, run_id: str) -> dict[str, pd.DataFrame]:
    p = data.params
    pol = p.policy
    designs = p.designs
    years = list(range(p.start_year, p.start_year + p.decision_years))
    dep_packs = deployments(records, run_id)
    dep_packs["module_mwe"] = dep_packs.design.map(lambda d: float(designs[d].cap_mwe))
    dep_packs["mwe"] = dep_packs.modules * dep_packs.module_mwe
    for bucket in ("factory", "onsite"):
        dep_packs[f"capex_{bucket}_usd"] = dep_packs[f"capex_{bucket}_usd_per_kwe"] * dep_packs.mwe * 1000.0
    contracts = {k.contract_id: k for k in records.contracts}
    flows = _energy_frame(records.flows, contracts, data)
    outside = _frame(records.outside, "outside")
    backup = _frame(records.backup, "backup")
    backup["mw_delivered"] = [_backup_delivered_mw(r, contracts, data, flows) for r in backup.to_dict("records")]
    outside["clean_firm"] = [_outside_clean_firm(r, data) for r in outside.to_dict("records")]
    export = _energy_frame(records.export, contracts, data, export=True)
    migration = _frame(records.migration, "migration")
    upgrades = _frame(records.upgrades, "upgrades")
    annual = _frame(records.annual, "annual")
    states = _frame(records.states, "states")
    matched = _energy_frame(records.contract_matched, contracts, data)
    unserved = pd.DataFrame(getattr(records, "unserved", []), columns=None) if getattr(records, "unserved", []) else pd.DataFrame(columns=["cluster_id", "year", "mw", "reason"])
    generation = _batch_generation(dep_packs, flows, matched, export, data)
    support_forecast, support_actual = _support_schedules(dep_packs, contracts, generation, data, getattr(records, "project_finance", []))
    out: dict[str, pd.DataFrame] = {}
    out["contracts"] = contracts_table(records, run_id)
    out["deployment_batches"] = dep_packs
    out["public_support_schedule"] = support_forecast.assign(run_id=run_id)
    out["public_support_cash_schedule"] = support_actual.assign(run_id=run_id)
    out["project_finance_ledger"] = _module_counts(pd.DataFrame(getattr(records, "project_finance", [])).assign(run_id=run_id))
    out["objective_audit"] = pd.DataFrame(getattr(records, "objective_audit", [])).assign(run_id=run_id)
    out["window_costs"] = pd.DataFrame(getattr(records, "window_costs", [])).assign(run_id=run_id)
    out["unserved"] = unserved.assign(run_id=run_id)
    supply = {}
    for name, columns in SUPPLY_RECORD_COLUMNS.items():
        records_for_table = getattr(records, name, [])
        supply[name] = pd.DataFrame(records_for_table) if records_for_table else pd.DataFrame(columns=columns)
        out[name] = supply[name].assign(run_id=run_id)
    supply_costs = _supply_costs(supply)
    supply_by_key = supply_costs.to_dict("index")
    zero_supply_cost = dict.fromkeys(SUPPLY_COST_COLUMNS, 0.0)
    baseline = _counterfactual_rows(supply["buyer_counterfactual"])
    modern_supply = bool(getattr(p, "supply_paths_enabled", False) or getattr(p, "cohort_conversion", False)
                         or any(len(supply[k]) for k in ("bridge_investments", "bridge_dispatch", "bridge_exits", "cohort_conversions")))
    outside = _outside_kinds(outside, supply["bridge_dispatch"], data)
    outside_by_year = {
        (c, y): data.outside_at(c, y) if hasattr(data, "outside_at") else (
            data.outside[c] if data.outside[c].available_from_year <= y else None)
        for c in data.clusters for y in years
    }

    # ---- deployment by site / design / order year -------------------------------------------------------------
    if len(dep_packs):
        g = dep_packs.groupby(["run_id", "site_id", "design", "order_year"], as_index=False).agg(
            cod_year=("cod_year", "first"), delivery_start_year=("delivery_start_year", "first"), retire_year=("retire_year", "first"), packs=("packs", "sum"),
            capex_factory_usd=("capex_factory_usd", "sum"), capex_onsite_usd=("capex_onsite_usd", "sum"),
            itc=("itc", "first"), grant_usd_per_kw=("grant_usd_per_kw", "first"), wacc=("wacc", "first"), national_unit_index=("national_unit_index", "min"),
            unsupported=("unsupported", "first"), no_project_level_support=("no_project_level_support", "first"), no_policy_dependence=("no_policy_dependence", "first"),
            contract_id=("contract_id", "first"), ppa_price_usd_per_mwh=("ppa_price_usd_per_mwh", "first"), cluster_id=("cluster_id", "first"))
        g["mwe"] = g.packs * g.design.map(lambda d: float(designs[d].cap_mwe))
        for bucket in ("factory", "onsite"):
            g[f"capex_{bucket}_usd_per_kwe"] = g[f"capex_{bucket}_usd"] / (g.mwe * 1000.0)
    else:
        g = dep_packs.assign(mwe=pd.Series(dtype=float))
    out["deployment_by_site_design_year"] = _module_counts(g)

    # ---- anchor demand by cluster-year (delivered energy, existing vs new split) --------------------------------
    served = flows.groupby(["cluster_id", "year"]).mw.sum() if len(flows) else pd.Series(dtype=float)
    served_kind = flows.groupby(["cluster_id", "year", "load_kind"]).mw.sum() if len(flows) else pd.Series(dtype=float)
    match_mw = matched.groupby(["cluster_id", "year"]).mw.sum() if len(matched) else pd.Series(dtype=float)
    out_mw = outside.groupby(["cluster_id", "year"]).mw.sum() if len(outside) else pd.Series(dtype=float)
    outside_kind = outside.groupby(["cluster_id", "year", "kind"]).mw.sum() if len(outside) else pd.Series(dtype=float)
    mig_out = migration.groupby(["from_cluster", "year"]).mw.sum() if len(migration) else pd.Series(dtype=float)
    mig_in = migration.groupby(["to_cluster", "year"]).mw.sum() if len(migration) else pd.Series(dtype=float)
    unmet = unserved.groupby(["cluster_id", "year"]).mw.sum() if len(unserved) else pd.Series(dtype=float)
    back_alloc: dict[tuple[str, int], float] = {}
    for contract in contracts.values():
        for year in years:
            if contract.delivery_start_year <= year < contract.retire_year:
                key = contract.cluster_id, year
                back_alloc[key] = back_alloc.get(key, 0.0) + float(getattr(contract, "backup_mw", 0.0)) * data.edge_attr[contract.edge_id].haircut
    for r in backup.itertuples(index=False):
        if any(getattr(k, "backup_mw", 0.0) for k in contracts.values() if k.site_id == r.site_id):
            continue
        tot = float(flows.loc[(flows.site_id == r.site_id) & (flows.year == r.year), "mw"].sum())
        if tot <= 0:
            continue
        for fl in flows[(flows.site_id == r.site_id) & (flows.year == r.year)].itertuples(index=False):
            back_alloc[(fl.cluster_id, r.year)] = back_alloc.get((fl.cluster_id, r.year), 0.0) + r.mw_delivered * fl.mw / tot
    rows = []
    for c in data.clusters:
        for y in years:
            s_mw = float(served.get((c, y), 0.0))
            new = data.D_new[(c, y)]
            effective_new = new - float(mig_out.get((c, y), 0.0)) + float(mig_in.get((c, y), 0.0))
            effective = data.D_exist[(c, y)] + effective_new
            new_smr = float(served_kind.get((c, y, "new"), 0.0))
            existing_smr = float(served_kind.get((c, y, "existing"), 0.0))
            legacy = s_mw - new_smr - existing_smr
            split_basis = "frozen_contract"
            unclassified = 0.0
            if legacy > 1e-8:
                if modern_supply:
                    split_basis, unclassified = "unclassified_legacy_flow", legacy
                else:
                    inferred_new = min(legacy, max(effective_new - new_smr, 0.0))
                    new_smr += inferred_new
                    existing_smr += legacy - inferred_new
                    split_basis = "legacy_new_first"
            missing = float(unmet.get((c, y), max(effective - s_mw - float(out_mw.get((c, y), 0.0)), 0.0)))
            # Stub data objects in unit tests carry no evidence gate; the planner's ModelData always does.
            gated_new = data.D_new_smr[(c, y)] if hasattr(data, "D_new_smr") else float("nan")
            serviceable = data.smr_serviceable(c, y) if hasattr(data, "smr_serviceable") else float("nan")
            rows.append(dict(run_id=run_id, cluster_id=c, year=y, demand_envelope_mw=data.D[(c, y)], demand_existing_mw=data.D_exist[(c, y)], demand_new_mw=new,
                             demand_new_smr_mw=gated_new, demand_smr_serviceable_mw=serviceable,
                             effective_new_mw=effective_new, demand_effective_mw=effective, demand_unserved_mw=missing,
                             demand_realized_smr_mw=s_mw, new_load_anchored_mw=new_smr, existing_load_replaced_mw=existing_smr,
                             unclassified_smr_mw=unclassified, load_split_basis=split_basis,
                             grid_supply_mw=float(outside_kind.get((c, y, "grid"), 0.0)), onsite_supply_mw=float(outside_kind.get((c, y, "onsite"), 0.0)),
                             unclassified_outside_mw=float(outside_kind.get((c, y, "unclassified"), 0.0)),
                             contract_matched_mw=float(match_mw.get((c, y), 0.0)), demand_outside_mw=float(out_mw.get((c, y), 0.0)),
                             outside_option=outside_by_year[c, y].option_id if outside_by_year[c, y] is not None else "unavailable",
                             demand_migrated_out_mw=float(mig_out.get((c, y), 0.0)),
                             demand_migrated_in_mw=float(mig_in.get((c, y), 0.0)), backup_mw=float(back_alloc.get((c, y), 0.0))))
    out["anchor_demand_by_cluster_year"] = pd.DataFrame(rows)
    out["state_supply_snapshots"] = _state_supply_snapshots(out["anchor_demand_by_cluster_year"], data, run_id)

    # ---- buyer bill ledger (frozen contract prices) -----------------------------------------------------------
    standby = P.standby_usd_per_kw_yr(p)
    premium = float(pol.clean_firm_premium_usd_per_mwh)
    if len(flows):
        smr = flows.groupby(["cluster_id", "year"]).agg(smr_mwh=("mwh", "sum"), smr_ppa_cost_usd=("cost", "sum"))
    else:
        smr = pd.DataFrame(columns=["smr_mwh", "smr_ppa_cost_usd"])
    if len(matched):
        matched["market_revenue_usd"] = matched.generated_mwh * matched.market_price_usd_per_mwh
        matched["settlement_usd"] = matched.cost - matched.market_revenue_usd
        vppa = matched.groupby(["cluster_id", "year"]).agg(mwh=("mwh", "sum"), settlement_usd=("settlement_usd", "sum"))
    else:
        vppa = pd.DataFrame(columns=["mwh", "settlement_usd"])
    outside_cost = outside.assign(cost=outside.mw * HOURS * outside.price).groupby(["cluster_id", "year"]).cost.sum() if len(outside) else pd.Series(dtype=float)
    clean_value = getattr(data, "clean_service_value", lambda c: 0.0)
    smr_value = getattr(data, "smr_service_value", data.service_value)
    outside_service = {(c, y): sum(r.mw * HOURS * clean_value(c) for r in group.itertuples() if r.clean_firm)
                       for (c, y), group in outside.groupby(["cluster_id", "year"])}
    anchors = out["anchor_demand_by_cluster_year"].set_index(["cluster_id", "year"])
    rows = []
    buyer_rate = float(getattr(p, "buyer_discount_rate", p.wacc))
    for c in data.clusters:
        sv_c = {y: smr_value(c, y) for y in years}
        for y in years:
            option = outside_by_year[c, y]
            price = option.price_usd_per_mwh if option is not None else np.nan
            smr_mwh = float(smr.smr_mwh.get((c, y), 0.0)) if len(smr) else 0.0
            smr_cost = float(smr.smr_ppa_cost_usd.get((c, y), 0.0)) if len(smr) else 0.0
            o_mwh = float(out_mw.get((c, y), 0.0)) * HOURS
            o_cost = float(outside_cost.get((c, y), 0.0))
            settlement = float(vppa.settlement_usd.get((c, y), 0.0)) if len(vppa) else 0.0
            vppa_mwh = float(vppa.mwh.get((c, y), 0.0)) if len(vppa) else 0.0
            supply_y = supply_by_key.get((c, y), zero_supply_cost)
            start_cash = supply_y["supply_start_year_cost_usd"]
            end_cash = smr_cost + o_cost + settlement + supply_y["supply_end_year_cost_usd"]
            bill = start_cash + end_cash
            recorded_baseline = baseline.get((c, y))
            if recorded_baseline is not None:
                cf_start = float(recorded_baseline["start_year_cost_usd"])
                cf_end = float(recorded_baseline["end_year_cost_usd"])
                cf_basis = "recorded_supply_counterfactual"
                cf_service = float(recorded_baseline.get("service_value_usd", np.nan))
                cf_service_basis = "recorded_supply_counterfactual" if np.isfinite(cf_service) else "missing_recorded_service_value"
            elif modern_supply:
                cf_start, cf_end, cf_basis = np.nan, np.nan, "missing_recorded_counterfactual"
                cf_service, cf_service_basis = np.nan, "missing_recorded_counterfactual"
            else:
                cf_start = 0.0
                cf_end = float(anchors.loc[(c, y), "demand_effective_mw"]) * HOURS * price
                cf_basis = "legacy_available_outside"
                cf_service = (float(anchors.loc[(c, y), "demand_effective_mw"]) * HOURS * clean_value(c)
                              if option is not None and getattr(option, "clean_firm", False) else 0.0)
                cf_service_basis = "legacy_available_outside"
            cf = cf_start + cf_end
            start_df, end_df = (1 + buyer_rate) ** -(y - p.start_year), (1 + buyer_rate) ** -(y - p.start_year + 1)
            bill_pv, cf_pv = start_cash * start_df + end_cash * end_df, cf_start * start_df + cf_end * end_df
            actual_value_usd = smr_mwh * sv_c[y] + outside_service.get((c, y), 0.0)
            value_usd = actual_value_usd - cf_service
            rows.append(dict(run_id=run_id, cluster_id=c, year=y, smr_mwh=smr_mwh, smr_ppa_cost_usd=smr_cost, outside_mwh=o_mwh, outside_cost_usd=o_cost,
                             vppa_matched_mwh=vppa_mwh, vppa_settlement_usd=settlement,
                             unserved_mwh=float(anchors.loc[(c, y), "demand_unserved_mw"]) * HOURS, counterfactual_available=bool(np.isfinite(cf)),
                             backup_cost_usd=0.0, clean_firm_premium_usd=0.0, clean_firm_wtp_allowance_usd=(smr_mwh + vppa_mwh) * premium,
                             service_value_usd=value_usd, bill_usd=bill,
                             actual_service_value_usd=actual_value_usd, counterfactual_service_value_usd=cf_service,
                             counterfactual_service_available=bool(np.isfinite(cf_service)), counterfactual_service_basis=cf_service_basis,
                             counterfactual_bill_usd=cf, bill_delta_usd=bill - cf, bill_delta_net_of_service_value_usd=bill - cf - value_usd,
                             outside_price_usd_per_mwh=price, **supply_y,
                             bill_start_year_usd=start_cash, bill_end_year_usd=end_cash,
                             counterfactual_start_year_usd=cf_start, counterfactual_end_year_usd=cf_end,
                             counterfactual_basis=cf_basis, buyer_discount_rate=buyer_rate, pv_base_year=p.start_year,
                             start_year_discount_factor=start_df, end_year_discount_factor=end_df,
                             bill_pv_usd=bill_pv, counterfactual_bill_pv_usd=cf_pv, bill_delta_pv_usd=bill_pv - cf_pv,
                             bill_delta_net_of_service_value_pv_usd=bill_pv - cf_pv - value_usd * end_df))
    out["buyer_bill_ledger"] = pd.DataFrame(rows)

    # Public cash is indexed by payment year; PTC earned is also reported by
    # operating year for reconciliation with the coalition operating objective.
    rows = []
    budget_basis = p.cfg.get("participation", {}).get("public_budget_basis", "commitment_pv")
    for y in years:
        ordered = dep_packs[dep_packs.order_year == y]
        cash = support_actual[support_actual.cash_year == y]
        obligations = support_forecast[support_forecast.order_year == y]
        itc_v, ptc_v, grant_v = (float(cash[key].sum()) for key in ("itc", "ptc", "grant"))
        itc_ob, ptc_ob, grant_ob = (float((obligations[key] * obligations.discount_factor).sum()) for key in ("itc", "ptc", "grant"))
        earned = float(support_actual.loc[support_actual.operating_year == y, "ptc"].sum())
        guar_v, exposure = 0.0, 0.0
        for r in dep_packs.itertuples(index=False):
            if r.wacc < p.wacc and r.order_year <= y < r.retire_year:
                spec = _capital_spec(r, data)
                base = fin.BatchSpec(**{**spec.__dict__, "wacc": p.wacc})
                if r.cod_year <= y < r.retire_year:
                    guar_v += r.packs * (base.equivalent_annual_capital() - spec.equivalent_annual_capital())
                if y < r.cod_year + 10:
                    exposure += r.packs * spec.capex_usd_per_kw * spec.cap_mw * 1000 * (1 - r.itc)
        charge = fin.public_budget_charge(support_actual if budget_basis == "annual_cash" else obligations,
                                         basis=budget_basis, cash_year=y)
        capacity = ordered.packs * ordered.design.map(lambda d: designs[d].cap_mwe)
        finance = out["project_finance_ledger"]
        finance_charge = float(finance.loc[finance.order_year == y, "budget_commitment_pv_usd"].sum()) if len(finance) and "budget_commitment_pv_usd" in finance else np.nan
        rows.append(dict(run_id=run_id, year=y, cash_year=y, ptc_earned_operating_year=y,
                         itc_value_usd=itc_v, ptc_value_usd=ptc_v, grant_value_usd=grant_v,
                         ptc_earned_usd=earned, public_support_usd=itc_v + ptc_v + grant_v,
                         itc_obligation_pv_usd=itc_ob, ptc_obligation_pv_usd=ptc_ob, grant_obligation_pv_usd=grant_ob,
                         grant_obligation_usd=float(obligations.grant.sum()), public_support_obligation_pv_usd=itc_ob + ptc_ob + grant_ob,
                         public_budget_basis=budget_basis, pv_base_year=p.start_year, public_budget_charge_usd=charge,
                         finance_budget_commitment_pv_usd=finance_charge, finance_budget_residual_usd=itc_ob + ptc_ob + grant_ob - finance_charge,
                         loan_guarantee_borrower_saving_usd=guar_v, loan_guarantee_exposure_usd=exposure, clean_firm_premium_usd=0.0,
                         orders_mwe=float(capacity.sum()), orders_no_project_level_support_mwe=float(capacity[ordered.no_project_level_support.astype(bool)].sum()),
                         orders_no_policy_dependence_mwe=float(capacity[ordered.no_policy_dependence.astype(bool)].sum()),
                         unsupported_orders_mwe=float(capacity[ordered.no_project_level_support.astype(bool)].sum()),
                         project_support_active=pol.project_supported(y), policy_dependence_active=pol.policy_dependent(y)))
    pl = pd.DataFrame(rows)
    pl["public_budget_used_usd"] = pl.public_budget_charge_usd.cumsum() if budget_basis != "annual_cash" else pl.public_budget_charge_usd
    beyond = support_forecast[support_forecast.cash_year > years[-1]]
    for key in ("itc", "ptc", "grant"):
        pl[f"{key}_committed_beyond_horizon_pv_usd"] = float((beyond[key] * beyond.discount_factor).sum())
        pl[f"{key}_committed_beyond_horizon_cash_usd"] = float(beyond[key].sum())
    out["policy_ledger"] = pl

    # Actual project cash separates VPPA merchant receipts from the buyer's
    # signed settlement. Their sum is the frozen PPA payment, exactly once.
    project_rows = []
    backup_by_batch = {}
    for row in backup.to_dict("records"):
        for batch_id, share in _batch_shares(row, dep_packs):
            key = batch_id, row["year"]
            backup_by_batch[key] = backup_by_batch.get(key, 0.0) + row["mw_delivered"] * share
    amounts = ["generated_mwh", "physical_ppa_revenue_usd", "vppa_market_revenue_usd", "vppa_settlement_usd",
               "merchant_export_revenue_usd", "delivery_cost_usd", "variable_cost_usd"]
    for batch_id, group in dep_packs.groupby("batch_id", sort=False):
        batch = group.iloc[0]
        for year in years:
            if not batch.order_year <= year < batch.retire_year:
                continue
            values = dict.fromkeys(amounts, 0.0)
            values.update(generation.get((batch_id, year), {}))
            credit = pol.ptc_rate(int(batch.order_year), cod_year=int(batch.cod_year), operating_year=year)
            active = batch.cod_year <= year < batch.retire_year
            values.update(run_id=run_id, batch_id=batch_id, site_id=batch.site_id, design=batch.design, year=year,
                          cash_year=year + 1, ptc_earned_usd=values["generated_mwh"] * credit,
                          backup_cost_usd=backup_by_batch.get((batch_id, year), 0.0) * standby * 1000,
                          fom_usd=float(group.packs.sum()) * designs[batch.design].cap_mwe * designs[batch.design].fom_usd_per_kwe_yr * 1000 if active else 0.0,
                          network_cost_usd=sum(_upgrade_cost(r) for r in upgrades.itertuples(index=False)
                                               if getattr(r, "batch_id", "") == batch_id and r.year_started == year))
            values["revenue_usd"] = sum(values[k] for k in ("physical_ppa_revenue_usd", "vppa_market_revenue_usd", "vppa_settlement_usd", "merchant_export_revenue_usd"))
            project_rows.append(values)
    out["project_operating_ledger"] = pd.DataFrame(project_rows, columns=["run_id", "batch_id", "site_id", "design", "year", "cash_year", *amounts,
                                                                         "revenue_usd", "ptc_earned_usd", "backup_cost_usd", "fom_usd", "network_cost_usd"])

    # ---- manufacturer orderbook -------------------------------------------------------------------------------
    if len(annual):
        a = annual.copy()
        a["run_id"] = run_id
        a["capex_factory_next_usd_per_kwe"] = a.capex_factory_usd_per_kwe
        a = a.rename(columns={"deployed_packs": "ordered_packs"})
        # Manufacturing receipts use the distinct frozen prices of the executed
        # modules, not the first module's price multiplied by the annual count.
        ordered = dep_packs.groupby(["order_year", "design"]).agg(
            ordered_packs=("packs", "sum"), ordered_mwe=("mwe", "sum"),
            factory_revenue_usd=("capex_factory_usd", "sum")).to_dict("index")
        values = [ordered.get((int(r.year), r.design), {}) for r in a.itertuples(index=False)]
        for column in ("ordered_packs", "ordered_mwe", "factory_revenue_usd"):
            a[column] = [v.get(column, 0.0) for v in values]
        a["factory_utilization"] = np.where(a.cap_packs > 0, a.ordered_packs / a.cap_packs, np.nan)
        a["capex_factory_usd_per_kwe"] = a.factory_revenue_usd / (a.ordered_mwe * 1000.0).replace(0.0, np.nan)
        for col in ("ordered_mwe", "national_cap_mwe", "national_ordered_mwe"):
            if col not in a:
                a[col] = np.nan
        for col in ("manufacturing_cap_bound", "national_cap_bound"):
            if col not in a:
                a[col] = pd.NA
            a[col] = a[col].astype("boolean")
        out["manufacturer_orderbook"] = a[["run_id", "year", "design", "cap_packs", "requested_packs", "ordered_packs", "cumulative_packs", "factory_utilization",
                                           "capex_factory_usd_per_kwe", "capex_factory_next_usd_per_kwe", "factory_revenue_usd", "ordered_mwe", "national_cap_mwe", "national_ordered_mwe",
                                           "manufacturing_cap_bound", "national_cap_bound"]].copy()
    else:
        out["manufacturer_orderbook"] = pd.DataFrame(columns=["run_id", "year", "design", "cap_packs", "requested_packs", "ordered_packs", "cumulative_packs",
                                                              "factory_utilization", "capex_factory_usd_per_kwe", "capex_factory_next_usd_per_kwe", "factory_revenue_usd",
                                                              "ordered_mwe", "national_cap_mwe", "national_ordered_mwe", "manufacturing_cap_bound", "national_cap_bound"])
    out["manufacturer_orderbook"] = _module_counts(out["manufacturer_orderbook"])

    # ---- fuel-cycle supply -------------------------------------------------------------------------------------
    fuel_cols = ["run_id", "year", "fuel_class", "first_core_thm", "reload_thm", "demand_thm", "supply_thm", "supply_utilization", "binding"]
    fuel_rows = getattr(records, "fuel", None)
    if fuel_rows:
        f = pd.DataFrame(fuel_rows)
        f["run_id"] = run_id
        f["supply_utilization"] = np.where(f.supply_thm > 0, f.demand_thm / f.supply_thm, np.nan)
        f["binding"] = f.supply_utilization >= 0.99
        out["fuel_ledger"] = f[fuel_cols]
    else:
        out["fuel_ledger"] = pd.DataFrame(columns=fuel_cols)

    # ---- grid / delivery constraints --------------------------------------------------------------------------
    rows = []
    if len(flows):
        for (e, y), grp in flows.groupby(["edge_id", "year"]):
            a = data.edge_attr[e]
            if a.asset == "new_private_wire":
                cap_e = 0.0; up = float(upgrades[(upgrades.asset == "private_wire") & (upgrades.key == e) & (upgrades.year_available <= y)].mw.sum()) if len(upgrades) else 0.0
            else:
                cap_e = a.existing_mw; up = float(upgrades[(upgrades.asset == "node") & (upgrades.key == a.site_node) & (upgrades.year_available <= y)].mw.sum()) if len(upgrades) else 0.0
            gen = float(grp.mw_generated.sum())
            rows.append(dict(run_id=run_id, edge_id=e, site_id=a.site_id, cluster_id=a.cluster_id, delivery_tier=a.tier, delivery_asset=a.asset, grid_node_id=a.site_node,
                             year=int(y), flow_mw=gen, delivered_mw=float(grp.mw.sum()), cap_existing_mw=cap_e, cap_upgrade_mw=up, upgrade_built=up > 0,
                             binding=gen >= 0.99 * (cap_e + up) if (cap_e + up) > 0 else False))
    out["grid_delivery_constraints"] = pd.DataFrame(rows, columns=["run_id", "edge_id", "site_id", "cluster_id", "delivery_tier", "delivery_asset", "grid_node_id", "year",
                                                                   "flow_mw", "delivered_mw", "cap_existing_mw", "cap_upgrade_mw", "upgrade_built", "binding"])

    # ---- unserved / latent demand -----------------------------------------------------------------------------
    elig = pd.DataFrame(records.eligibility) if records.eligibility else pd.DataFrame(columns=["cluster_id", "year", "n_feasible", "n_finance_eligible"])
    elig = elig.set_index(["cluster_id", "year"]) if len(elig) else elig
    rows = []
    for c in data.clusters:
        for y in years:
            latent = float(out_mw.get((c, y), 0.0))
            missing = float(anchors.loc[(c, y), "demand_unserved_mw"])
            nf = int(elig.n_feasible.get((c, y), 0)) if len(elig) else 0
            reason = "fully_served" if latent <= 1e-6 else ("no_feasible_project" if nf == 0 else "not_selected_or_capacity_limited")
            if missing > 1e-6:
                explicit = unserved[(unserved.cluster_id == c) & (unserved.year == y)]
                reason = str(explicit.iloc[0].reason) if len(explicit) and "reason" in explicit else (
                    "outside_unavailable" if outside_by_year[c, y] is None else "unserved")
            rows.append(dict(run_id=run_id, cluster_id=c, year=y, demand_envelope_mw=data.D[(c, y)],
                             demand_effective_mw=anchors.loc[(c, y), "demand_effective_mw"], latent_mw=latent, unserved_mw=missing, reason=reason))
    out["unserved_or_latent_demand"] = pd.DataFrame(rows)

    # ---- coalition ledger (undiscounted per year): resource and private views ---------------------------------
    construction = _construction_cash_schedule(dep_packs, p)
    out["smr_construction_cash_schedule"] = construction
    construction_cash = construction.groupby("cash_year").construction_cash_usd.sum() if len(construction) else pd.Series(dtype=float)
    construction_pv = construction.groupby("cash_year").construction_cash_pv_usd.sum() if len(construction) else pd.Series(dtype=float)
    rows = []
    supply_by_year = supply_costs.groupby("year")[SUPPLY_COST_COLUMNS].sum().to_dict("index")
    for y in years:
        f = flows[flows.year == y] if len(flows) else flows
        o = outside[outside.year == y] if len(outside) else outside
        b = backup[backup.year == y] if len(backup) else backup
        ex = export[export.year == y] if len(export) else export
        mt = matched[matched.year == y] if len(matched) else matched
        mg = migration[migration.year == y] if len(migration) else migration
        var_deliv = float(sum(r.mw_generated * HOURS * (designs[r.design].vc_usd_per_mwh + data.edge_attr[r.edge_id].adder_usd_per_mwh) for r in f.itertuples(index=False))) if len(f) else 0.0
        var_deliv += sum(r.generated_mwh * data.edge_attr[r.edge_id].adder_usd_per_mwh for r in mt.itertuples(index=False))
        service_v = float(sum(r.mw * HOURS * smr_value(r.cluster_id, y) for r in f.itertuples(index=False))) if len(f) else 0.0
        service_v += sum(outside_service.get((c, y), 0.0) for c in data.clusters)
        fom, cap_private, cap_resource = 0.0, 0.0, 0.0
        for r in (dep_packs.itertuples(index=False) if len(dep_packs) else []):
            d = designs[r.design]
            if r.cod_year <= y < r.retire_year:
                fom += r.packs * d.fom_usd_per_kwe_yr * 1000.0 * d.cap_mwe
                spec = _capital_spec(r, data)
                cap_private += r.packs * spec.equivalent_annual_capital(net_of_support=True)
                cap_resource += r.packs * spec.resource_view(p.social_rate).equivalent_annual_capital(net_of_support=False)
        upg = float(sum(_upgrade_cost(r) for r in upgrades.itertuples(index=False) if r.year_started == y))
        exp_rev = 0.0
        for frame in (ex, mt):
            for r in frame.itertuples(index=False):
                exp_rev += r.generated_mwh * (r.market_price_usd_per_mwh - designs[r.design].vc_usd_per_mwh)
        mig_cost = float(mg.mw.sum()) * HOURS * float(p.cfg.get("migration_penalty_usd_per_mwh", 1.0)) if len(mg) else 0.0
        peak = float(states.loc[states.year == y, "seasonal_peak_backup_mw"].sum()) * standby * 1000.0 if len(states) and "seasonal_peak_backup_mw" in states else 0.0
        unserved_cost = float(unserved.loc[unserved.year == y, "mw"].sum()) * HOURS * float(p.cfg.get("unserved_energy_usd_per_mwh", 10000.0))
        peak_shortfall = float(states.loc[states.year == y, "peak_shortfall_mw"].sum()) * float(p.cfg.get("peak_shortfall_usd_per_mw_yr", 1e7)) if "peak_shortfall_mw" in states else 0.0
        pl_y = pl[pl.year == y].iloc[0]
        rows.append(dict(run_id=run_id, year=y, outside_cost_usd=float((o.mw * HOURS * o.price).sum()) if len(o) else 0.0, smr_variable_and_delivery_usd=var_deliv,
                         smr_fom_usd=fom, smr_capital_private_usd=cap_private, smr_capital_resource_usd=cap_resource, backup_cost_usd=float(b.mw_delivered.sum()) * standby * 1000.0 if len(b) else 0.0,
                         seasonal_peak_backup_cost_usd=peak, network_upgrade_usd=upg, export_net_revenue_usd=exp_rev, migration_cost_usd=mig_cost,
                         unserved_energy_cost_usd=unserved_cost, peak_shortfall_cost_usd=peak_shortfall,
                         ptc_received_usd=float(pl_y.ptc_earned_usd), ptc_cash_paid_usd=float(pl_y.ptc_value_usd),
                         public_support_cash_usd=float(pl_y.public_support_usd), service_value_usd=service_v,
                         **supply_by_year.get(y, zero_supply_cost)))
    cl = pd.DataFrame(rows)
    base = cl.outside_cost_usd + cl.smr_variable_and_delivery_usd + cl.smr_fom_usd + cl.backup_cost_usd + cl.seasonal_peak_backup_cost_usd + cl.network_upgrade_usd - cl.export_net_revenue_usd + cl.migration_cost_usd + cl.unserved_energy_cost_usd + cl.peak_shortfall_cost_usd
    base += cl.supply_start_year_cost_usd + cl.supply_end_year_cost_usd
    cl["private_cost_usd"] = base + cl.smr_capital_private_usd - cl.ptc_received_usd
    cl["resource_cost_usd"] = base + cl.smr_capital_resource_usd
    cl["supply_resource_cost_excluding_penalties_usd"] = (cl.resource_cost_usd - cl.unserved_energy_cost_usd
                                                        - cl.peak_shortfall_cost_usd - cl.migration_cost_usd)
    cl["resource_cost_net_of_service_value_usd"] = cl.resource_cost_usd - cl.service_value_usd
    cl["discount_factor"] = (1 + p.social_rate) ** -(cl.year - p.start_year + 1)
    cl["network_upgrade_pv_usd"] = cl.network_upgrade_usd * (1 + p.social_rate) ** -(cl.year - p.start_year)
    cl["supply_start_year_pv_usd"] = cl.supply_start_year_cost_usd * (1 + p.social_rate) ** -(cl.year - p.start_year)
    start_cash = cl.network_upgrade_usd + cl.supply_start_year_cost_usd
    start_pv = cl.network_upgrade_pv_usd + cl.supply_start_year_pv_usd
    # Additional comparable capital-cash disclosure; retain the historical
    # annuity series and optimization objective verbatim.
    cl["smr_construction_cash_usd"] = cl.year.map(construction_cash).fillna(0.0)
    cl["smr_construction_cash_pv_usd"] = cl.year.map(construction_pv).fillna(0.0)
    cl["resource_cost_capital_cash_basis_usd"] = base + cl.smr_construction_cash_usd
    cl["resource_cost_capital_cash_basis_pv_usd"] = (base - start_cash) * cl.discount_factor + start_pv + cl.smr_construction_cash_pv_usd
    penalties = cl.unserved_energy_cost_usd + cl.peak_shortfall_cost_usd + cl.migration_cost_usd
    cl["supply_cost_capital_cash_basis_excluding_penalties_usd"] = cl.resource_cost_capital_cash_basis_usd - penalties
    cl["supply_cost_capital_cash_basis_excluding_penalties_pv_usd"] = cl.resource_cost_capital_cash_basis_pv_usd - penalties * cl.discount_factor
    for column in ("private_cost_usd", "resource_cost_usd", "resource_cost_net_of_service_value_usd", "supply_resource_cost_excluding_penalties_usd"):
        cl[column.removesuffix("_usd") + "_pv_usd"] = (cl[column] - start_cash) * cl.discount_factor + start_pv
    objective_column = {"private_cost": "private_cost_usd", "resource_cost": "resource_cost_usd",
                        "resource_net_of_service_value": "resource_cost_net_of_service_value_usd"}[p.objective]
    cl["objective_pv_usd"] = cl[objective_column.removesuffix("_usd") + "_pv_usd"]
    out["coalition_ledger"] = cl

    # ---- raw records kept for audit ---------------------------------------------------------------------------
    out["flows"] = flows.assign(run_id=run_id) if len(flows) else flows
    out["contract_matched"] = matched.assign(run_id=run_id) if len(matched) else matched
    out["export"] = export
    out["upgrades"] = upgrades.assign(run_id=run_id) if len(upgrades) else upgrades
    out["migration"] = migration.assign(run_id=run_id) if len(migration) else migration
    out["outside"] = outside.assign(run_id=run_id)
    out["backup"] = backup.assign(run_id=run_id)
    out["adequacy_states"] = states
    out["solves"] = pd.DataFrame(records.solves) if records.solves else pd.DataFrame(columns=["year", "mode", "backend", "status", "objective_usd", "wall_s"])
    out["learning_clock"] = _module_counts(pd.DataFrame(records.learning) if records.learning else pd.DataFrame(columns=["year", "design", "units", "clock", "capex_factory_usd_per_kwe"]))
    out["eligibility"] = pd.DataFrame(records.eligibility) if records.eligibility else pd.DataFrame(columns=["cluster_id", "year", "n_feasible", "n_price_eligible", "n_finance_eligible"])
    return out


def _df(rate: float, t: int) -> float:
    return (1.0 + rate) ** (-t)


SOLVER_QUALITY_FIELDS = frozenset({
    "solver_quality_scope", "solver_quality", "solver_records", "solver_statuses",
    "nonoptimal_solves", "max_mip_gap", "mip_gap_infinite", "missing_mip_gap_solves",
})

SUCCESS_METRICS = (
    "commercialization_success_no_project_support", "commercialization_success_no_policy_dependence",
    "post_sunset_commercialization_success_no_project_support", "post_sunset_commercialization_success_no_policy_dependence",
)
APPLICABILITY_FIELDS = frozenset(metric + suffix for metric in SUCCESS_METRICS for suffix in ("_applicable", "_status"))


def solver_quality(solves: pd.DataFrame) -> dict:
    """Disclose recorded solve evidence without adding an incumbent acceptance rule.

    ``optimal`` is the backend status, subject to its existing tolerances. The scope
    is only rows in the solves ledger, which may include inner baseline solves and
    does not cover every separately computed counterfactual. A missing LP gap is
    normal. An infinite gap is flagged explicitly and its maximum is JSON null;
    the configured ``mip_gap_abs_usd`` is a target, not an observed absolute gap.
    """
    statuses = solves.get("status", pd.Series(index=solves.index, dtype=object))
    statuses = statuses.fillna("unknown").astype(str).str.strip().replace("", "unknown")
    gaps = pd.to_numeric(solves.get("mip_gap", pd.Series(index=solves.index, dtype=float)), errors="coerce")
    infinite = bool(np.isinf(gaps).any())
    quality = ("unrecorded" if solves.empty else
               "nonoptimal" if (~statuses.isin(["optimal", "unknown"])).any() else
               "unknown" if statuses.eq("unknown").any() else "optimal")
    return dict(
        solver_quality_scope="recorded_window_solves", solver_quality=quality,
        solver_records=len(solves), solver_statuses="|".join(sorted(set(statuses))),
        nonoptimal_solves=int(statuses.ne("optimal").sum()),
        max_mip_gap=float(gaps.max()) if gaps.notna().any() and not infinite else None,
        mip_gap_infinite=infinite, missing_mip_gap_solves=int(gaps.isna().sum()),
    )


def headline(ledgers: dict[str, pd.DataFrame], data: ModelData, final_year: int = 2050) -> dict:
    """Headline numbers with observation flags; metrics outside the simulated years are None."""
    p = data.params
    pol = p.policy
    dep = ledgers["deployment_by_site_design_year"]
    ad = ledgers["anchor_demand_by_cluster_year"]
    pl = ledgers["policy_ledger"]
    first, last = int(ad.year.min()), int(ad.year.max())
    observed_years = set(ad.year.astype(int))
    # Legacy ledger-only inputs lack this disclosure and must remain unknown.
    cash_fields = dict.fromkeys(CAPITAL_CASH_HEADLINE_FIELDS)
    if "smr_construction_cash_schedule" in ledgers:
        construction = ledgers["smr_construction_cash_schedule"]
        after = construction[construction.cash_year > last]
        coalition = ledgers["coalition_ledger"]
        for stem in ("resource_cost_capital_cash_basis", "supply_cost_capital_cash_basis_excluding_penalties"):
            cash_fields[f"{stem}_busd"] = float(coalition[f"{stem}_usd"].sum() / 1e9)
            cash_fields[f"{stem}_pv_busd"] = float(coalition[f"{stem}_pv_usd"].sum() / 1e9)
        cash_fields.update(
            smr_construction_committed_cash_busd=float(construction.construction_cash_usd.sum() / 1e9),
            smr_construction_committed_pv_busd=float(construction.construction_cash_pv_usd.sum() / 1e9),
            smr_construction_beyond_horizon_cash_busd=float(after.construction_cash_usd.sum() / 1e9),
            smr_construction_beyond_horizon_pv_busd=float(after.construction_cash_pv_usd.sum() / 1e9),
            capital_cash_cost_basis="SMR_construction_profile_and_bridge_network_start_year_cash",
            capital_cash_cost_scope="executed_simulation_period_no_terminal_asset_value",
            smr_construction_commitment_scope="recorded_committed_orders_construction_only",
        )

    def observed(y):
        return int(y) in observed_years

    def realized(y):
        if not observed(y):
            return None
        return float(ad[ad.year == y].demand_realized_smr_mw.sum() / 1000.0)

    op_final = 0.0
    modules_final = 0
    if len(dep):
        operating = dep[(dep.cod_year <= final_year) & (final_year < dep.retire_year)]
        op_final = float(operating.mwe.sum())
        modules_final = int(operating.modules.sum())
    sunset = pol.support_sunset_year if pol.support_sunset_year is not None else p.start_year - 1
    sw = p.cfg.get("success_windows", {}) or {}
    offsets = sw.get("offsets_after_sunset", [[5, 9], [10, 14]])
    calendar = sw.get("calendar_years")
    window_basis = "calendar_years" if calendar is not None else "offsets_after_sunset"
    post_sunset_bounds = [(sunset + int(lo), sunset + int(hi)) for lo, hi in offsets]
    bounds = calendar if calendar is not None else post_sunset_bounds
    min_gwe = float(sw.get("min_gwe", 0.0))
    policy_years = set(pl.year.astype(int))

    def assess_windows(year_bounds, basis):
        windows = {}
        for lo, hi in year_bounds:
            a, b = int(lo), int(hi)
            if a != lo or b != hi or a > b:
                raise ValueError("success windows require increasing integer year bounds")
            w = pl[(pl.year >= a) & (pl.year <= b)]
            full = set(range(a, b + 1)) <= observed_years & policy_years
            windows[f"{a}_{b}"] = dict(window=[a, b], basis=basis, observed=full,
                                       no_project_support_applicable=any(not pol.project_supported(y) for y in range(a, b + 1)),
                                       no_policy_dependence_applicable=any(not pol.policy_dependent(y) for y in range(a, b + 1)),
                                       fresh_orders_no_project_support_gwe=float(w.orders_no_project_level_support_mwe.sum() / 1000.0) if full else None,
                                       fresh_orders_no_policy_dependence_gwe=float(w.orders_no_policy_dependence_mwe.sum() / 1000.0) if full else None,
                                       orders_gwe=float(w.orders_mwe.sum() / 1000.0) if full else None)
        all_obs = bool(windows) and all(w["observed"] for w in windows.values())

        def successful(column, applicable):
            eligible = bool(windows) and all(w[applicable] for w in windows.values())
            return all(w[column] >= min_gwe and w[column] > 0 for w in windows.values()) if all_obs and eligible else None

        return (windows, all_obs,
                successful("fresh_orders_no_project_support_gwe", "no_project_support_applicable"),
                successful("fresh_orders_no_policy_dependence_gwe", "no_policy_dependence_applicable"))

    windows, all_obs, success, success_pol = assess_windows(bounds, window_basis)
    post_windows, post_observed, post_success, post_success_pol = assess_windows(post_sunset_bounds, "offsets_after_sunset")
    applicability = {}
    for prefix, assessed, fully_observed in (("", windows, all_obs), ("post_sunset_", post_windows, post_observed)):
        for kind in ("no_project_support", "no_policy_dependence"):
            metric = prefix + "commercialization_success_" + kind
            applicable = bool(assessed) and all(w[kind + "_applicable"] for w in assessed.values())
            applicability[metric + "_applicable"] = applicable
            applicability[metric + "_status"] = ("structurally_not_applicable" if not applicable else
                                                  "observed" if fully_observed else "unobserved")
    support = float(pl.public_support_usd.sum())
    committed = float(pl.public_support_obligation_pv_usd.sum())
    support_detail = {}
    for instrument in ("itc", "ptc", "grant"):
        support_detail[instrument + "_commitment_pv_busd"] = float(pl[instrument + "_obligation_pv_usd"].sum() / 1e9)
        for basis in ("pv", "cash"):
            column = instrument + "_committed_beyond_horizon_" + basis + "_usd"
            support_detail[instrument + "_committed_beyond_horizon_" + basis + "_busd"] = float(pl[column].iloc[0] / 1e9) if len(pl) else 0.
    for basis in ("pv", "cash"):
        support_detail["public_support_committed_beyond_horizon_" + basis + "_busd"] = sum(
            support_detail[instrument + "_committed_beyond_horizon_" + basis + "_busd"] for instrument in ("itc", "ptc", "grant"))
    cl = ledgers["coalition_ledger"]
    buyer = ledgers["buyer_bill_ledger"]
    baseline_complete = bool(len(buyer) and buyer.counterfactual_available.all())
    service_complete = bool(baseline_complete and buyer.counterfactual_service_available.all())
    orderbook = ledgers["manufacturer_orderbook"]
    cap_columns = ["manufacturing_cap_bound", "national_cap_bound"]
    cap_observed = bool(len(orderbook) and all(c in orderbook for c in cap_columns)
                        and orderbook[cap_columns].notna().all().all())
    cap_years = int(orderbook[cap_columns].any(axis=1).groupby(orderbook.year).any().sum()) if cap_observed else None
    solves = ledgers["solves"]
    prescreen_observed = bool(len(solves) and "n_prescreen_excluded" in solves and solves.n_prescreen_excluded.notna().all())
    prescreen_truncated = bool((solves.n_prescreen_excluded > 0).any()) if prescreen_observed else None
    optimization_scope = ("heuristically_screened_candidates" if prescreen_truncated
                          else "all_supplied_feasible_candidates") if prescreen_observed else "unrecorded"
    return dict(
        simulated_years=[first, last], support_sunset_year=sunset,
        capacity_unit="reactor_module", modules_ordered=int(dep.modules.sum()),
        modules_operating_final=modules_final if observed(final_year) else None,
        gwe_ordered=float(dep.mwe.sum() / 1000.0) if len(dep) else 0.0,
        gwe_operating_final=op_final / 1000.0 if observed(final_year) else None, final_year_observed=observed(final_year),
        n_sites=int(dep.site_id.nunique()) if len(dep) else 0,
        n_clusters_served=int(ad[ad.demand_realized_smr_mw > 0].cluster_id.nunique()),
        realized_anchor_demand_gw_2040=realized(2040), realized_anchor_demand_gw_last=realized(last),
        new_load_anchored_gw_last=float(ad[ad.year == last].new_load_anchored_mw.sum() / 1000.0),
        existing_load_replaced_gw_last=float(ad[ad.year == last].existing_load_replaced_mw.sum() / 1000.0),
        envelope_gw_last=float(ad[ad.year == last].demand_envelope_mw.sum() / 1000.0),
        realized_share_last=float(ad[ad.year == last].demand_realized_smr_mw.sum() / ad[ad.year == last].demand_envelope_mw.sum()) if ad[ad.year == last].demand_envelope_mw.sum() > 0 else 0.0,
        contract_matched_gw_last=float(ad[ad.year == last].contract_matched_mw.sum() / 1000.0),
        public_support_cash_busd=support / 1e9,
        public_support_usd_per_kw_ordered=(support / (dep.mwe.sum() * 1000.0)) if len(dep) and dep.mwe.sum() > 0 else None,
        public_support_cash_usd_per_kw_ordered=(support / (dep.mwe.sum() * 1000.0)) if len(dep) and dep.mwe.sum() > 0 else None,
        public_support_cash_scope="executed_simulation_period",
        public_support_order_cohort="orders_in_executed_simulation_period",
        public_support_commitment_basis="frozen_generation_forecast_start_year_pv",
        public_support_commitment_pv_busd=committed / 1e9,
        public_support_commitment_usd_per_kw_ordered=(committed / (dep.mwe.sum() * 1000.0)) if len(dep) and dep.mwe.sum() > 0 else None,
        loan_guarantee_borrower_saving_busd=float(pl.loan_guarantee_borrower_saving_usd.sum() / 1e9),
        success_windows=windows, success_window_basis=window_basis, success_windows_observed=all_obs,
        commercialization_success_no_project_support=success, commercialization_success_no_policy_dependence=success_pol,
        post_sunset_success_windows=post_windows, post_sunset_success_windows_observed=post_observed,
        post_sunset_commercialization_success_no_project_support=post_success,
        post_sunset_commercialization_success_no_policy_dependence=post_success_pol,
        fresh_unsupported_orders_2040_2049_gwe=(float(pl[(pl.year >= 2040) & (pl.year <= 2049)].orders_no_project_level_support_mwe.sum() / 1000.0)
                                                 if observed(2040) and observed(2049) else None),
        buyer_counterfactual_complete=baseline_complete,
        buyer_counterfactual_service_complete=service_complete,
        buyer_bill_delta_busd=float(buyer.bill_delta_usd.sum() / 1e9) if baseline_complete else None,
        buyer_bill_delta_net_of_service_value_busd=float(buyer.bill_delta_net_of_service_value_usd.sum() / 1e9) if service_complete else None,
        private_cost_busd=float(cl.private_cost_usd.sum() / 1e9), resource_cost_busd=float(cl.resource_cost_usd.sum() / 1e9),
        resource_cost_net_of_service_value_busd=float(cl.resource_cost_net_of_service_value_usd.sum() / 1e9),
        supply_resource_cost_excluding_penalties_busd=float(cl.supply_resource_cost_excluding_penalties_usd.sum() / 1e9),
        supply_resource_cost_excluding_penalties_pv_busd=float(cl.supply_resource_cost_excluding_penalties_pv_usd.sum() / 1e9),
        unserved_energy_penalty_busd=float(cl.unserved_energy_cost_usd.sum() / 1e9),
        unserved_energy_penalty_pv_busd=float((cl.unserved_energy_cost_usd * cl.discount_factor).sum() / 1e9),
        peak_shortfall_penalty_busd=float(cl.peak_shortfall_cost_usd.sum() / 1e9),
        peak_shortfall_penalty_pv_busd=float((cl.peak_shortfall_cost_usd * cl.discount_factor).sum() / 1e9),
        migration_penalty_busd=float(cl.migration_cost_usd.sum() / 1e9),
        migration_penalty_pv_busd=float((cl.migration_cost_usd * cl.discount_factor).sum() / 1e9),
        cost_scope="executed_simulation_period", cost_years=[first, last], cost_pv_base_year=p.start_year,
        resource_cost_includes_penalties=True,
        cost_accounting_basis="SMR_capital_annuity_plus_bridge_and_network_start_year_cash",
        first_order_year=int(dep.order_year.min()) if len(dep) else None, last_order_year=int(dep.order_year.max()) if len(dep) else None,
        cap_bound_years=cap_years, cap_bound_years_observed=cap_observed,
        cap_bound_basis="capacity_saturated_not_shadow_price",
        prescreen_truncated_any=prescreen_truncated, prescreen_observed=prescreen_observed,
        optimization_scope=optimization_scope,
        objective=p.objective, cost_basis_year=p.cost_basis_year,
        **solver_quality(solves),
        **applicability, **support_detail, **cash_fields,
    )

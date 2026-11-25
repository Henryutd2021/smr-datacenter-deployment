"""Why learning cannot (or can) carry SMRs to unsubsidized prices.

Flat cost-recovery prices of plant j (its average module cost) under the production finance conventions, on the plant bus
(BatchSpec terms) and delivered at the data-center gate on the MILP's basis with on-time delivery (the lowest price over the
green-window delivery positions). The learning cases are absolute; WACC and contract length come from
FINANCE_VARIANTS, every other setting from the run's configuration.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import yaml

from smr_dc_learning.commercialization.config import deep_merge, load_config
from smr_dc_learning.commercialization.costs import (
    CONTINGENCY_ACCOUNTS,
    DECOMMISSIONING_BOUNDARY_REASON,
    INDIRECT_ACCOUNTS,
    build_cost_curve,
    component_set,
    cost_scale,
    plant_average_cost,
    system_lr_curve,
)
from smr_dc_learning.commercialization.economics import (
    Settings,
    flat_cost_recovery_price,
    standby_per_mw_yr,
)
from smr_dc_learning.commercialization.supply import manufacturing_cap_modules
from smr_dc_learning.integrated import learning_state as ls

REFERENCE_LEARNING = {   # L0 = the MILP default (base.yaml) on every cost.learning key a case varies
    "form": "component", "case": "base", "factory_lr_multiplier": 1.0, "onsite_lr_multiplier": 1.0,
    "component_rates": {},
    "contingency_follows_learning": False, "indirect_learning_rate": 0.0, "noak_premium_learning_rate": 0.0,
    "onsite_clock": "plant", "onsite_transfer": 1.0, "onsite_index_cap": None,
    "two_bucket": {"factory_lr": 0.16, "onsite_lr": 0.05}, "system_lr": {"learning_rate": 0.10, "floor_share": 0.20, "clock": "module"}}


def _case(**changes) -> dict:
    return deep_merge(REFERENCE_LEARNING, changes)


DEFAULT_CASES = {   # absolute: each case fixes all of REFERENCE_LEARNING
    "L0_component_base": _case(),
    "L1_rates_low": _case(factory_lr_multiplier=0.5, onsite_lr_multiplier=0.0),
    "L1_rates_high": _case(factory_lr_multiplier=2.0, onsite_lr_multiplier=3.0),
    "L2a_contingency_follows": _case(contingency_follows_learning=True),
    "L2b_contingency_and_indirects": _case(contingency_follows_learning=True, indirect_learning_rate=0.03),
    "L3_noak_premium_learns": _case(noak_premium_learning_rate=0.095),
    "L4_two_bucket_per_site": _case(form="two_bucket", onsite_index_cap=4),
    "L4_two_bucket_fleet": _case(form="two_bucket"),
    "L5_system_10pct": _case(form="system_lr", system_lr={"learning_rate": 0.10}),
    "L5_system_15pct": _case(form="system_lr", system_lr={"learning_rate": 0.15}),
    "S_onsite_module_clock": _case(onsite_clock="module"),
    "S_no_onsite_transfer": _case(onsite_transfer=0.0),
}
FINANCE_VARIANTS = {   # the first two are BatchSpec.cost_recovery_ppa's regression terms (181.7 / 144.8 USD/MWh at the anchor)
    "wacc7_20y_tail": dict(wacc=0.07, contract_years=20, tail_price=44.0),
    "wacc7_20y_tail_itc30": dict(wacc=0.07, contract_years=20, tail_price=44.0, itc=0.30),
    "wacc5_30y": dict(wacc=0.05, contract_years=30, tail_price=0.0),
    "wacc5_30y_itc30": dict(wacc=0.05, contract_years=30, tail_price=0.0, itc=0.30),
}
BASES = ("plant_bus", "delivered_grid", "delivered_colo")
HEADLINE_VARIANT = "wacc7_20y_tail"
MAX_GWE = 1000.0                      # end of the default plant grid (about 4x the 2060 reach)
REQUIRED_PRICES = (60.0, 85.0, 100.0, 115.0, 130.0)   # targets of the required-learning-rate table (USD/MWh)
REQUIRED_GWE = (10.0, 50.0, 100.0)
WTP_QUANTILES = {"DC p50 at arrival": 0.5, "DC p90 at arrival": 0.9}   # the default reference levels (run_meta wtp_levels)
WORKBOOKS = ("data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx", "data/inputs/components/INL-RPT-24-77048-R1.xlsx")
AUDIT_NOTES = {
    "evidence": "Component rates are transferred reference-class priors or analyst assumptions, not observed SMR component cost sequences. Low/base/high are not confidence intervals.",
    "cost_boundary": "INL MMNC NOAK 6x77 account weights, FOAK 12x74 channel proxies, independent FOAK anchor and calibrated factory share.",
    "decommissioning_boundary": DECOMMISSIONING_BOUNDARY_REASON,
    "constant_costs": "A zero learning rate is not evidence of a physically constant cost. The asymptote is conditional on frozen non-learning cost drivers and experience transfer.",
    "foak_calibration": "Each learning group's first-plant mean is fixed. Its shared calibration factor can redistribute individual first-plant contributions; sensitivity reports the net whole-plant effect.",
    "combination": "Structural switches are not additive: indirect learning removes those accounts from the constant-cost premium channel; contingency changes the learned cost base.",
    "scale": "Finite costs are for the marginal complete plant at ceil(target GWe / plant GWe), not fleet-average costs. Infinite-volume limits are mathematical limits, not attainable NOAK forecasts.",
    "override": "Component rates are absolute after case/multipliers; admissible factory/site clocks come from the workbook high case after commercialization cost-boundary corrections. GN54 trust payments cannot be reactivated.",
}


def model_tail_price(cfg: dict, inputs) -> float:
    """The MILP's tail and merchant price level: finance.tail_price_factor x the volume-weighted wholesale price of the
    demand segments, held flat (the MILP's tail also follows the price trend and the policy uplift)."""
    from smr_dc_learning.commercialization.demand import build_segments

    seg = build_segments(inputs, cfg)[0]
    return float(cfg["finance"]["tail_price_factor"]) * float(np.average(seg.wholesale_usd_per_mwh, weights=seg.volume_mw))


def wtp_reference_levels(root, cfg: dict, inputs) -> dict[str, float]:
    """MW-weighted quantiles (WTP_QUANTILES) of the full willingness to pay in each segment's arrival year, from the
    MILP's wtp table under the run's configuration; a segment arriving before the first priced year counts at that year."""
    from smr_dc_learning.commercialization.assemble import order_years
    from smr_dc_learning.commercialization.demand import build_segments
    from smr_dc_learning.commercialization.policy import load_policy
    from smr_dc_learning.commercialization.wtp import wtp_table

    seg, prices = build_segments(inputs, cfg)[:2]
    w = wtp_table(seg, prices, cfg, load_policy(root, cfg, inputs.price_index, order_years(cfg)))
    w = w.merge(seg[["segment_id", "arrival_year", "volume_mw"]], on="segment_id")
    at = w[w.year == w.arrival_year.clip(lower=int(w.year.min()))].sort_values("wtp_full")
    cum = at.volume_mw.cumsum().to_numpy() / at.volume_mw.sum()
    return {label: float(at.wtp_full.to_numpy()[np.searchsorted(cum, q)]) for label, q in WTP_QUANTILES.items()}


def basis_terms(cfg: dict, price_index: dict, basis: str, tail_price: float | None = None) -> dict:
    """Extra price keywords of a basis: none at the plant bus; at the data-center gate the MILP's delivery adder, haircut,
    interconnection upgrade (no ITC), standby reserve and tail price for on-time delivery (no pre-arrival year), and the
    bypass credit: the private-wire bypass value the MILP adds to colo contract prices, so a colo price is the cost-recovery
    price less it (the willingness to pay that recovers the cost)."""
    if basis == "plant_bus":
        return {}
    mode = basis.removeprefix("delivered_")
    if basis not in BASES or tail_price is None:
        raise ValueError(f"basis must be one of {BASES} and a delivered basis needs a tail price, got {basis!r}")
    dm = cfg["delivery"][mode]
    return dict(adder=float(dm["adder_usd_per_mwh"]), haircut=float(dm["haircut"]), upgrade_usd_per_kw=float(dm["upgrade_usd_per_kw"]),
                standby_per_mw_yr=standby_per_mw_yr(cfg, price_index), tail_price=float(tail_price),
                bypass_credit=float(dm.get("bypass_value_usd_per_mwh", 0.0)) if mode == "colo" else 0.0)


def _bases(cfg, price_index, bases, tail_price) -> dict[str, dict]:
    return {b: basis_terms(cfg, price_index, b, tail_price) for b in bases}


def _plant_terms(cfg: dict, design, price_index: dict) -> dict:
    """flat_cost_recovery_price keywords of the run's plant from economics.Settings (the MILP's values): build time with
    delay, life, availability, fixed and variable O&M with fuel, and the capital spend profile."""
    st = Settings.from_cfg(cfg, design, price_index)
    return dict(construction_years=st.construction_years, lifetime=st.lifetime, availability=float(cfg["plant"]["availability"]),
                fom_usd_per_kw_yr=st.fom_usd_per_kw_yr, var_cost=st.var_cost, spend_profile=st.spend_profile)


def _price(capex_usd_per_kw: float, fin: dict) -> float:
    """Flat cost-recovery price (USD per delivered MWh) net of the basis' bypass credit; affine in capex."""
    kw = dict(fin)
    credit = float(kw.pop("bypass_credit", 0.0))
    return flat_cost_recovery_price(capex_usd_per_kw, **kw) - credit


def _limit_price(asymptote_usd_per_kw: float, fin: dict) -> float:
    """Price at the infinite-volume limit; NaN without a capital-cost floor (a pure power law tends to 0 USD/kW, and the
    price would be O&M, fuel and delivery only, not an SMR cost floor)."""
    return _price(asymptote_usd_per_kw, fin) if asymptote_usd_per_kw > 0.0 else float("nan")


def check_run_learning(cfg: dict) -> None:
    """Reject a run whose cost.learning block differs from base.yaml: the cases fix the keys they vary and the rest only
    matter to the MILP, so a run-level value would have no effect yet be recorded in config.yaml and run_meta."""
    ref, lc = load_config()["cost"]["learning"], cfg["cost"]["learning"]
    bad = sorted(str(k) for k in set(ref) | set(lc) if lc.get(k) != ref.get(k))
    if bad:
        raise ValueError(f"cost.learning keys {bad} differ from base.yaml: the learning cases are absolute; run with the base "
                         "learning block or pass your own cases to run_analysis")


def _curve(root, cfg, price_index, overrides: dict):
    """Cost curve of a named case: its keys on top of the run's cost.learning block (tier and plant settings apply; a
    DEFAULT_CASES entry fixes every key a case varies)."""
    learning = deep_merge(cfg["cost"]["learning"], overrides)
    return build_cost_curve(root, deep_merge(cfg, {"cost": {"learning": learning}}), price_index)


def plant_at(cumulative_gwe: float, cfg: dict) -> int:
    """Index of the marginal plant once cumulative_gwe is deployed."""
    P, mwe = int(cfg["plant"]["modules_per_plant"]), float(cfg["plant"]["module_mwe"])
    return max(1, int(math.ceil(float(cumulative_gwe) * 1000.0 / (P * mwe))))


def reach_plants(cfg: dict) -> dict[int, int]:
    """Cumulative plants the manufacturing caps allow by each order year (assemble.build's reach rule)."""
    P, h = int(cfg["plant"]["modules_per_plant"]), cfg["horizon"]
    caps = manufacturing_cap_modules(cfg, range(int(h["first_order_year"]), int(h["last_order_year"]) + 1))
    return dict(zip(caps, np.cumsum([int(c // P) for c in caps.values()]).tolist()))


def _reach_by(reach: dict, year: int) -> int:
    return max([n for y, n in reach.items() if y <= int(year)], default=0)


def decomposition(root: Path, cfg: dict, price_index: dict) -> pd.DataFrame:
    """FOAK cost by bucket and category of L0 (the component-form reference the cases depart from) at the run's cost tier."""
    lc = DEFAULT_CASES["L0_component_base"]
    cs = component_set(root, cfg["plant"]["design"], lc["case"], float(lc["factory_lr_multiplier"]), float(lc["onsite_lr_multiplier"]))
    scale = cost_scale(cfg, cs, price_index)
    rows = []
    for c in cs.components:
        if c.gn in CONTINGENCY_ACCOUNTS:
            cat = "contingency"
        elif c.gn in INDIRECT_ACCOUNTS and c.clock == "none":
            cat = "indirect"
        elif c.k < 1.0:
            cat = "learning"
        else:
            cat = "constant"
        rows.append(dict(bucket=c.bucket, category=cat, usd_per_kw=c.c1 * scale))
    d = pd.DataFrame(rows).groupby(["bucket", "category"], as_index=False).usd_per_kw.sum()
    d["share"] = d.usd_per_kw / d.usd_per_kw.sum()
    return d


def component_audit(root: Path, cfg: dict, price_index: dict) -> pd.DataFrame:
    """All L0 components and raw workbook metadata, retaining source rows and all available fields.

    c1 is the calibrated cost allocation before first-plant group normalization, not the realized contribution
    of each component in that plant. The allocated group totals, and the whole-plant FOAK, are preserved.
    """
    cs = component_set(root, cfg["plant"]["design"], "base")
    high = {c.name: c for c in component_set(root, cfg["plant"]["design"], "high").components}
    path = Path(root) / WORKBOOKS[0]
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        records = {}
        for sheet, key, prefix in (("Master LR Table", "target_id", "source_"), ("Child Weights", "child_id", "child_")):
            rows = wb[sheet].iter_rows(values_only=True)
            header = next(rows)
            key_index = header.index(key)
            records[sheet] = {r[key_index]: (number, {prefix + str(k): v for k, v in zip(header, r) if k})
                              for number, r in enumerate(rows, 2) if r[key_index]}
    finally:
        wb.close()
    scale, rows = cost_scale(cfg, cs, price_index), []
    for c in cs.components:
        mr, master = records["Master LR Table"].get(c.name, (None, {}))
        cr, child = records["Child Weights"].get(c.name, (None, {}))
        correction = cs.meta["cost_boundary_corrections"].get(c.name, {})
        category = ("contingency" if c.gn in CONTINGENCY_ACCOUNTS else
                    "constant_indirect" if c.gn in INDIRECT_ACCOUNTS and c.k == 1.0 else
                    "factory_learning" if c.clock == "factory" and c.k < 1.0 else
                    "onsite_learning" if c.k < 1.0 else "other_constant")
        rows.append(dict(**c.__dict__, bucket=c.bucket, active_lr=1.0 - c.k, is_constant=c.k == 1.0,
                         category=category, foak_share=c.c1 / cs.total_c1(), foak_group_allocation_usd_per_kw=c.c1 * scale,
                         cost_dollar_year=cs.dollar_year, reporting_dollar_year=2024,
                         override_clock=high[c.name].clock,
                         clock_provenance="commercialization cost-boundary correction" if correction else "original workbook high case",
                         cost_boundary_corrected=bool(correction), cost_boundary_reason=correction.get("reason", ""),
                         cost_boundary_source=correction.get("source", ""),
                         source_kind="master_prior" if mr else "provisional_child_weight" if cr else "generic_code_prior",
                         source_workbook=WORKBOOKS[0], master_row=mr, child_row=cr,
                         cost_reference_basis=cs.meta["cost_reference_basis"],
                         totals_metadata_json=json.dumps(cs.meta["totals_block"], default=str, sort_keys=True),
                         split_metadata_json=json.dumps(cs.meta["split_block"], default=str, sort_keys=True),
                         factory_share_calibration_alpha=cs.meta["calibration_alpha"], **master, **child))
    return pd.DataFrame(rows)


def effective_learning_rates(root, cfg, price_index, cases=DEFAULT_CASES, gwe_points=(10.0, 50.0, 100.0),
                             doubling_plants=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512)) -> pd.DataFrame:
    """Actual marginal-plant learning along the production model's two clocks, not a single fitted system rate."""
    plant_gwe = int(cfg["plant"]["modules_per_plant"]) * float(cfg["plant"]["module_mwe"]) / 1000.0
    points = [(f"plant_{p}", int(p), float(p) * plant_gwe) for p in doubling_plants]
    points += [(f"{g:g}_gwe", plant_at(g, cfg), float(g)) for g in gwe_points]
    rows = []
    for case, overrides in cases.items():
        curve = _curve(root, cfg, price_index, overrides)
        for point, p, target in points:
            c, c2 = plant_average_cost(curve, p), plant_average_cost(curve, 2 * p)
            rows.append(dict(case=case, point=point, plant=p, target_cumulative_gwe=target,
                             actual_cumulative_gwe=p * plant_gwe, foak_usd_per_kw=curve.foak_usd_per_kw,
                             plant_cost_usd_per_kw=c, next_doubling_cost_usd_per_kw=c2,
                             forward_doubling_lr=1.0 - c2 / c,
                             average_since_foak_lr=1.0 - (c / curve.foak_usd_per_kw) ** (1.0 / math.log2(p)) if p > 1 else float("nan"),
                             reduction_since_foak=1.0 - c / curve.foak_usd_per_kw,
                             has_capex_floor=curve.asymptote_usd_per_kw > 0.0,
                             infinite_volume_limit_usd_per_kw=curve.asymptote_usd_per_kw,
                             learning_overrides_json=json.dumps(overrides, sort_keys=True)))
    return pd.DataFrame(rows)


def learning_sensitivities(root, cfg, price_index, gwe_points=(10.0, 50.0, 100.0)) -> pd.DataFrame:
    """Fixed-FOAK net cost effects: one component to its high prior or +1 percentage point, and structural cases.

    Every curve goes through build_cost_curve. Structural combinations are not additive; especially, giving
    indirect accounts their own learning rate removes their premium from the faster constant-premium channel.
    """
    cs = component_set(root, cfg["plant"]["design"], "base")
    high = {c.name: c for c in component_set(root, cfg["plant"]["design"], "high").components}
    definitions = [(name, "reference" if name == "L0_component_base" else "structural", "", None, None, ov)
                   for name, ov in DEFAULT_CASES.items() if ov["form"] == "component"]
    extra = {
        "S_factory_x2": {"factory_lr_multiplier": 2.0}, "S_onsite_x3": {"onsite_lr_multiplier": 3.0},
        "S_workbook_low": {"case": "low"}, "S_workbook_high": {"case": "high"},
        "S_indirect_3pct": {"indirect_learning_rate": 0.03},
        "S_contingency_and_premium": {"contingency_follows_learning": True, "noak_premium_learning_rate": 0.095},
        "S_contingency_indirect_and_premium": {"contingency_follows_learning": True, "indirect_learning_rate": 0.03,
                                               "noak_premium_learning_rate": 0.095},
    }
    definitions += [(name, "structural", "", None, None, _case(**ov)) for name, ov in extra.items()]
    for c in cs.components:
        if c.c1 <= 0.0 or high[c.name].clock not in ("factory", "site"):
            continue
        for kind, rate in (("component_to_high", c.lr_high), ("component_plus_1pp", 1.0 - c.k + 0.01)):
            # +1 pp isolates the effect of rates on already-learning components; high priors may activate materials.
            if (kind == "component_plus_1pp" and c.k == 1.0) or rate <= 1.0 - c.k:
                continue
            ov = _case(component_rates={c.name: rate})
            definitions.append((f"{kind}:{c.name}", kind, c.name, 1.0 - c.k, rate, ov))
    reference = _curve(root, cfg, price_index, REFERENCE_LEARNING)
    plant_gwe = int(cfg["plant"]["modules_per_plant"]) * float(cfg["plant"]["module_mwe"]) / 1000.0
    rows = []
    for name, kind, component, old, new, overrides in definitions:
        curve = _curve(root, cfg, price_index, overrides)
        first = plant_average_cost(curve, 1)
        if not math.isclose(first, reference.foak_usd_per_kw, rel_tol=1e-12):
            raise ValueError(f"sensitivity {name} failed fixed-FOAK calibration")
        for g in gwe_points:
            p = plant_at(g, cfg)
            before, after = plant_average_cost(reference, p), plant_average_cost(curve, p)
            rows.append(dict(case=name, intervention_type=kind, component=component, baseline_lr=old, scenario_lr=new,
                             target_gwe=float(g), plant=p, actual_cumulative_gwe=p * plant_gwe, foak_usd_per_kw=first,
                             baseline_plant_cost_usd_per_kw=before, plant_cost_usd_per_kw=after,
                             saving_usd_per_kw=before - after, saving_fraction_of_baseline=1.0 - after / before,
                             baseline_infinite_volume_limit_usd_per_kw=reference.asymptote_usd_per_kw,
                             infinite_volume_limit_usd_per_kw=curve.asymptote_usd_per_kw,
                             infinite_volume_saving_usd_per_kw=reference.asymptote_usd_per_kw - curve.asymptote_usd_per_kw,
                             learning_overrides_json=json.dumps(overrides, sort_keys=True),
                             interpretation=AUDIT_NOTES["foak_calibration"] + " " + AUDIT_NOTES["combination"]))
    d = pd.DataFrame(rows)
    d["rank_within_intervention_type"] = d.groupby(["target_gwe", "intervention_type"]).saving_usd_per_kw.rank(ascending=False, method="min").astype(int)
    return d


def price_curves(root, cfg, price_index, design, cases=DEFAULT_CASES, variants=FINANCE_VARIANTS, plant_grid=None, bases=BASES,
                 tail_price: float | None = None) -> pd.DataFrame:
    grid = (np.unique(np.round(np.logspace(0, math.log10(plant_at(MAX_GWE, cfg)), 41))) if plant_grid is None
            else np.asarray(plant_grid, dtype=float))
    P, mwe = int(cfg["plant"]["modules_per_plant"]), float(cfg["plant"]["module_mwe"])
    terms, plant = _bases(cfg, price_index, bases, tail_price), _plant_terms(cfg, design, price_index)
    rows = []
    for case, ov in cases.items():
        curve = _curve(root, cfg, price_index, ov)
        costs = [plant_average_cost(curve, int(j)) for j in grid]
        for basis, bkw in terms.items():
            for vname, variant in variants.items():
                fin = {**plant, **variant, **bkw}
                for j, cost in zip(grid, costs):
                    rows.append(dict(case=case, basis=basis, variant=vname, plant=int(j), cum_gwe=j * P * mwe / 1000.0,
                                     plant_cost_usd_per_kw=cost, price_usd_per_mwh=_price(cost, fin)))
    return pd.DataFrame(rows)


def prices_at_scale(root, cfg, price_index, design, cases=DEFAULT_CASES, variants=FINANCE_VARIANTS, bases=BASES,
                    tail_price: float | None = None, gwe_points=(10.0, 50.0, 100.0), reach_years=(2050, 2060)) -> pd.DataFrame:
    """Cost-recovery price of the marginal plant at named scales (FOAK, cumulative GWe, the manufacturing reach by year)
    next to the infinite-volume limit (unit cost and price), which is NaN with has_capex_floor False when no cost item is
    constant or frozen."""
    P, mwe = int(cfg["plant"]["modules_per_plant"]), float(cfg["plant"]["module_mwe"])
    reach = reach_plants(cfg)
    points = {"price_foak": 1, **{f"price_at_{g:g}_gwe": plant_at(g, cfg) for g in gwe_points},
              **{f"price_at_reach_{y}": max(1, _reach_by(reach, y)) for y in reach_years}}
    gwe = {f"reach_gwe_{y}": _reach_by(reach, y) * P * mwe / 1000.0 for y in reach_years}
    terms, plant = _bases(cfg, price_index, bases, tail_price), _plant_terms(cfg, design, price_index)
    rows = []
    for case, ov in cases.items():
        curve = _curve(root, cfg, price_index, ov)
        limit = curve.asymptote_usd_per_kw
        costs = {k: plant_average_cost(curve, j) for k, j in points.items()}
        for basis, bkw in terms.items():
            for vname, variant in variants.items():
                fin = {**plant, **variant, **bkw}
                rows.append(dict(case=case, basis=basis, variant=vname, has_capex_floor=limit > 0.0,
                                 **{k: _price(c, fin) for k, c in costs.items()},
                                 limit_unit_cost_usd_per_kw=limit if limit > 0.0 else float("nan"),
                                 limit_price_infinite_volume=_limit_price(limit, fin), **gwe))
    return pd.DataFrame(rows)


def required_system_lr(target_price: float, cumulative_gwe: float, *, floor_share: float, root, cfg, price_index, design,
                       variant: dict, foak: float | None = None, basis: str = "plant_bus", tail_price: float | None = None) -> float:
    """Smallest module-clock system learning rate at which the marginal plant at cumulative_gwe recovers its cost at
    target_price on the given basis (a delivered basis needs tail_price); NaN when even a 60 % rate misses. The price is
    affine in capex on every basis, so the target maps to one plant cost."""
    P = int(cfg["plant"]["modules_per_plant"])
    plant = plant_at(cumulative_gwe, cfg)
    fin = {**_plant_terms(cfg, design, price_index), **variant, **basis_terms(cfg, price_index, basis, tail_price)}
    a = _price(0.0, fin)
    target_cost = (float(target_price) - a) / (_price(1.0, fin) - a)
    foak = float(foak) if foak is not None else _curve(root, cfg, price_index, {}).foak_usd_per_kw

    def cost(lr: float) -> float:
        return plant_average_cost(system_lr_curve(foak, lr, floor_share, P, "module"), plant)

    if cost(0.0) <= target_cost:
        return 0.0
    if cost(0.6) > target_cost:
        return float("nan")
    lo, hi = 0.0, 0.6
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cost(mid) > target_cost else (lo, mid)
    return hi


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_analysis(root: Path, cfg: dict, out_dir: Path, *, wtp_levels: dict | None = None, tail_price: float | None = None,
                 inputs=None, cases: dict = DEFAULT_CASES) -> dict:
    """Write the tables, config.yaml and run_meta.json. The delivered bases use tail_price (2024 USD/MWh) or, when None,
    the model's own tail from the frozen inputs (loaded unless given); the willingness-to-pay reference levels recorded in
    run_meta (wtp_levels) are wtp_levels or, when empty, wtp_reference_levels. A cost.learning block that differs from
    base.yaml is rejected before anything is written (check_run_learning)."""
    from smr_dc_learning.commercialization import runner
    from smr_dc_learning.commercialization.inputs import load_inputs
    from smr_dc_learning.commercialization.inputs import price_index as load_index

    check_run_learning(cfg)
    t0 = time.perf_counter()
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pi = load_index(root, cfg)
    tail_source = "explicit" if tail_price is not None else "model"
    if tail_price is None or not wtp_levels:
        inputs = inputs if inputs is not None else load_inputs(root, cfg)
    if tail_price is None:
        tail_price = model_tail_price(cfg, inputs)
    wtp_levels = dict(wtp_levels) if wtp_levels else wtp_reference_levels(root, cfg, inputs)
    p = cfg["plant"]
    design = ls.design_params([p["design"]], float(p["availability"]), price_index=pi, basis_year=2024)[p["design"]]
    kw = dict(root=root, cfg=cfg, price_index=pi, design=design)
    dec = decomposition(root, cfg, pi)
    cur = price_curves(cases=cases, tail_price=tail_price, **kw)
    scale = prices_at_scale(cases=cases, tail_price=tail_price, **kw)
    foak = _curve(root, cfg, pi, {}).foak_usd_per_kw
    fl = REFERENCE_LEARNING["system_lr"]["floor_share"]   # the system-LR floor of L5
    plant = _plant_terms(cfg, design, pi)
    rows = []
    for basis, bkw in _bases(cfg, pi, BASES, tail_price).items():
        for v, variant in FINANCE_VARIANTS.items():
            floor_price = _price(fl * foak, {**plant, **variant, **bkw})   # a NaN rate with target < floor price is "below the floor"
            for tp in REQUIRED_PRICES:
                for gw in REQUIRED_GWE:
                    rows.append(dict(basis=basis, variant=v, target_price=tp, cumulative_gwe=gw, floor_share=fl,
                                     floor_price_usd_per_mwh=floor_price,
                                     required_lr=required_system_lr(tp, gw, floor_share=fl, variant=variant, foak=foak, basis=basis,
                                                                    tail_price=tail_price, **kw)))
    req = pd.DataFrame(rows)
    audit = component_audit(root, cfg, pi)
    effective = effective_learning_rates(root, cfg, pi, cases=cases)
    sensitivities = learning_sensitivities(root, cfg, pi)
    ranked = sensitivities[sensitivities.intervention_type != "reference"].sort_values(
        ["target_gwe", "intervention_type", "rank_within_intervention_type", "case"], kind="stable")
    extra_tables = dict(component_audit=audit, effective_learning_rates=effective,
                        learning_sensitivities=sensitivities, ranked_sensitivities=ranked)
    for name, frame in {"decomposition": dec, "price_curves": cur, "prices_at_scale": scale,
                        "required_learning_rates": req, **extra_tables}.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    hashes = inputs.hashes if inputs is not None else {f: _sha(root / f) for f in (cfg["inputs"]["integrated_base"], *WORKBOOKS)}
    sources = [*sorted((root / "src/smr_dc_learning/learning").glob("*.py")),
               root / "src/smr_dc_learning/integrated/learning_state.py", Path(__file__),
               root / "src/smr_dc_learning/commercialization/costs.py"]
    meta = dict(**runner.git_state(root), input_hashes=hashes, tail_price_usd_per_mwh=float(tail_price), tail_source=tail_source,
                learning=cfg["cost"]["learning"], tier=cfg["cost"]["tier"], cases=dict(cases), wtp_levels=wtp_levels,
                audit_notes=AUDIT_NOTES, audit_component_set_metadata=component_set(root, p["design"], "base").meta,
                analysis_source_hashes={str(f.relative_to(root)): _sha(f) for f in sources},
                wall_s=time.perf_counter() - t0, created_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return dict(decomposition=dec, price_curves=cur, prices_at_scale=scale, requirements=req,
                **extra_tables, tail_price=float(tail_price), meta=meta)

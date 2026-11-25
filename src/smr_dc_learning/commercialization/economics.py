"""Cash vectors and present-value coefficients of plants, contracts and merchant sales: timing as
integrated.finance.BatchSpec (flat_cost_recovery_price reproduces BatchSpec.cost_recovery_ppa); inflows positive."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from smr_dc_learning.commercialization.schema import CONTRACT_COLUMNS, PLANT_COLUMNS, base_mode
from smr_dc_learning.integrated.finance import spend_weights

HOURS = 8760.0
# revenue keys of energy_cash_components: pre-arrival sales, contract years, tail years after the contract (year order)
REVENUE_PARTS = ("revenue_pre", "revenue_contract", "revenue_tail")
RECONTRACT_RULES = ("cyclic", "open")      # wtp.window.recontract (window_class)


def delivery_year(order_year: int, construction_years: int, lead_years: float) -> int:
    return int(order_year) + max(int(construction_years), int(math.ceil(float(lead_years) - 1e-9)))


def to_base(order_year: int, base_year: int, base_wacc: float) -> float:
    return (1.0 + float(base_wacc)) ** (-(int(order_year) - int(base_year)))


def spend_pv(construction_years: int, profile: str, wacc: float) -> float:
    w = spend_weights(construction_years, profile)
    return float(sum(w[j] * (1.0 + wacc) ** (-j) for j in range(len(w))))


def capex_pv_factor(order_year, *, construction_years, profile, wacc, itc, base_year, base_wacc) -> float:
    credit = float(itc) * (1.0 + wacc) ** (-int(construction_years))
    return to_base(order_year, base_year, base_wacc) * (spend_pv(construction_years, profile, wacc) - credit)


def pv_of(start: dict, end: dict, *, order_year, wacc, base_year, base_wacc) -> float:
    s = sum(v * (1.0 + wacc) ** (-(int(y) - int(order_year))) for y, v in start.items())
    e = sum(v * (1.0 + wacc) ** (-(int(y) - int(order_year) + 1)) for y, v in end.items())
    return to_base(order_year, base_year, base_wacc) * (s + e)


def plant_fixed_components(order_year, *, construction_years, profile, lifetime, nameplate_mw, fom_usd_per_kw_yr,
                           upgrade_usd_per_kw, grant_usd_per_kw) -> dict:
    """Per plant: start-of-year "upgrade" (spend profile) and "grant" (order year); end-of-year "fixed_om" from COD."""
    kw = float(nameplate_mw) * 1000.0
    upgrade = {int(order_year) + j: -float(upgrade_usd_per_kw) * kw * float(wj)
               for j, wj in enumerate(spend_weights(construction_years, profile))}
    cod = int(order_year) + int(construction_years)
    return {"upgrade": upgrade, "grant": {int(order_year): float(grant_usd_per_kw) * kw},
            "fixed_om": {y: -float(fom_usd_per_kw_yr) * kw for y in range(cod, cod + int(lifetime))}}


def sum_components(components: dict) -> dict:
    """Cash by calendar year: the sum over the parts of a components dict."""
    total: dict = defaultdict(float)
    for part in components.values():
        for y, v in part.items():
            total[y] += v
    return dict(total)


def plant_fixed_cash(components: dict) -> tuple[dict, dict]:
    """Start-of-year (upgrade and grant) and end-of-year (fixed O&M) cash of plant_fixed_components, for pv_of."""
    return sum_components({k: components[k] for k in ("upgrade", "grant")}), dict(components["fixed_om"])


def energy_cash_components(order_year, *, construction_years, lifetime, delivery, arrival, contract_years, wtp, tail, var_cost, adder,
                           haircut, ptc, standby_per_mw_yr, pre_arrival_sales=True) -> dict:
    """End-of-year cash per contracted MW by calendar year: the REVENUE_PARTS, each year in at most one (pre-arrival sales
    at the tail price, grid plants only; the contract years at the willingness to pay; the tail years at the tail price,
    which a private wire sells to its colocated buyer, an implicit renewal), variable, ptc and standby (the outage reserve
    per contracted MW)."""
    cod = int(order_year) + int(construction_years)
    retire, start_c, gen = cod + int(lifetime), max(int(delivery), int(arrival)), 1.0 / float(haircut)
    out = {k: {} for k in (*REVENUE_PARTS, "variable", "ptc", "standby")}
    for y in range(int(delivery), retire):
        if y < start_c:
            if not pre_arrival_sales:
                continue   # private wire without grid access: idle until the load arrives (fixed O&M is in the plant cash)
            out["revenue_pre"][y] = float(tail(y)) * HOURS * gen
            out["variable"][y] = -float(var_cost) * HOURS * gen      # sale at the plant bus: no delivery adder
        else:
            if y < start_c + int(contract_years):
                out["revenue_contract"][y] = float(wtp(y)) * HOURS
                out["standby"][y] = -float(standby_per_mw_yr)
            else:
                out["revenue_tail"][y] = float(tail(y)) * HOURS
            out["variable"][y] = -(float(var_cost) + float(adder)) * HOURS * gen
        rate = float(ptc(y))
        if rate:
            out["ptc"][y] = rate * HOURS * gen
    return out


def merchant_components(order_year, *, construction_years, lifetime, delivery, price, var_cost, ptc) -> dict:
    """End-of-year cash per MW of uncontracted average output sold at the plant bus (no delivery adder, BatchSpec export rule)."""
    cod = int(order_year) + int(construction_years)
    years = range(int(delivery), cod + int(lifetime))
    return {"merchant": {y: float(price(y)) * HOURS for y in years},
            "variable": {y: -float(var_cost) * HOURS for y in years},
            "ptc": {y: float(ptc(y)) * HOURS for y in years if float(ptc(y))}}


def window_class(arrival: int, delivery: int, *, early: int, wait: int, lock: int, recontract: str,
                 extend: int = 0) -> str | None:
    """Contract window of delivery year d for load arriving in year a: green a - e <= d <= a + g + x; else
    recontract from the first re-tender point R_1 = a + g + L on, every year (``open``) or only for R_k <= d <= R_k + g + x
    with R_{k+1} = R_k + g + L (``cyclic``); else None (locked). ``extend`` x (wtp.window.extend_years, 0 by default)
    keeps every window open x years longer without moving its opening year or the re-tender cycle. Any other
    ``recontract`` raises (ValueError)."""
    if recontract not in RECONTRACT_RULES:
        raise ValueError(f"recontract must be one of {RECONTRACT_RULES}, not {recontract!r}")
    if arrival - early <= delivery <= arrival + wait + extend:
        return "green"
    since = delivery - (arrival + wait + lock)
    if since >= 0 and (recontract == "open" or since % (wait + lock) <= wait + extend):
        return "recontract"
    return None


def ptc_function(policy, order_year: int, cod: int):
    rate = policy.ptc_value(order_year)
    years = int(policy.ptc_years)
    return lambda y: rate if 0 <= int(y) - cod < years else 0.0


def flat_cost_recovery_price(capex_usd_per_kw, *, fom_usd_per_kw_yr, var_cost, construction_years, lifetime, wacc, availability,
                             contract_years, tail_price, itc=0.0, ptc=0.0, ptc_years=10, delay=0, adder=0.0, haircut=1.0,
                             spend_profile="level", upgrade_usd_per_kw=0.0, standby_per_mw_yr=0.0) -> float:
    """Break-even flat price per delivered MWh of one module, BatchSpec conventions (order year = base year).

    With the defaults it is the plant-bus price of BatchSpec.cost_recovery_ppa; adder, upgrade and standby give the delivered
    price at the data-center gate on the MILP's basis (the upgrade is spent on the capex profile and earns no ITC). Arrival =
    delivery: the contract starts on time, with no pre-arrival year."""
    t, ct, lt = 0, int(construction_years), int(lifetime)
    cod, d = ct, ct + int(delay)
    kw = 77.0 * 1000.0
    capex = capex_pv_factor(t, construction_years=ct, profile=spend_profile, wacc=wacc, itc=itc, base_year=0, base_wacc=wacc) * capex_usd_per_kw * kw
    start, end = plant_fixed_cash(plant_fixed_components(t, construction_years=ct, profile=spend_profile, lifetime=lt, nameplate_mw=77.0,
                                                         fom_usd_per_kw_yr=fom_usd_per_kw_yr,
                                                         upgrade_usd_per_kw=float(upgrade_usd_per_kw), grant_usd_per_kw=0.0))
    fixed = pv_of(start, end, order_year=t, wacc=wacc, base_year=0, base_wacc=wacc)
    mw = 77.0 * float(availability) * float(haircut)

    def energy_pv(price: float) -> float:
        cash = sum_components(energy_cash_components(
            t, construction_years=ct, lifetime=lt, delivery=d, arrival=d, contract_years=contract_years, wtp=lambda y: price,
            tail=lambda y: tail_price, var_cost=var_cost, adder=adder, haircut=haircut,
            ptc=lambda y: ptc if 0 <= y - cod < ptc_years else 0.0, standby_per_mw_yr=float(standby_per_mw_yr)))
        return pv_of({}, cash, order_year=t, wacc=wacc, base_year=0, base_wacc=wacc) * mw

    a0, a1 = energy_pv(0.0), energy_pv(1.0)
    return (capex - fixed - a0) / (a1 - a0)


@dataclass(frozen=True)
class Settings:
    """Per-run constants shared by coefficient building (build_tables) and cash-flow reporting (results)."""
    base_year: int
    base_wacc: float
    construction_years: int
    lifetime: int
    modules_per_plant: int
    nameplate_mw: float
    var_cost: float
    fom_usd_per_kw_yr: float
    standby_per_mw_yr: float
    contract_years: int
    spend_profile: str
    early: int
    wait: int
    lock: int
    recontract: str
    delivery: dict
    extend: int = 0

    @classmethod
    def from_cfg(cls, cfg: dict, design, price_index: dict) -> Settings:
        h, p, f, w = cfg["horizon"], cfg["plant"], cfg["finance"], cfg["wtp"]["window"]
        P = int(p["modules_per_plant"])
        standby = standby_per_mw_yr(cfg, price_index)
        return cls(base_year=int(h["base_year"]), base_wacc=float(f["wacc"]),
                   construction_years=int(p["construction_years"]) + int(p["construction_delay_years"]),
                   lifetime=int(p["economic_life_years"]), modules_per_plant=P, nameplate_mw=P * float(p["module_mwe"]),
                   var_cost=float(design.vom_usd_per_mwh) + float(design.fuel_usd_per_mwh),
                   fom_usd_per_kw_yr=float(design.fom_usd_per_kwe_yr), standby_per_mw_yr=standby,
                   contract_years=int(f["contract_years"]), spend_profile=str(f["spend_profile"]),
                   early=int(w["early_years"]), wait=int(w["wait_years"]), lock=int(w["lock_years"]),
                   recontract=str(w["recontract"]), delivery={m: dict(cfg["delivery"][m]) for m in ("grid", "colo")},
                   extend=int(w.get("extend_years", 0)))


def standby_per_mw_yr(cfg: dict, price_index: dict) -> float:
    """Single-module outage reserve per contracted MW-year (2024 USD): the per-kW charge on one module of P."""
    f = cfg["finance"]
    return (float(f["standby_usd_per_kw_yr"]) * float(price_index[2024]) / float(price_index[int(f["standby_dollar_year"])])
            * 1000.0 / int(cfg["plant"]["modules_per_plant"]))


def _clamped(values: dict):
    lo, hi = min(values), max(values)
    return lambda y: values[min(max(int(y), lo), hi)]


def series_lookup(wtp: pd.DataFrame) -> dict:
    """segment_id -> {"wtp_green", "wtp_full", "tail_price"} -> function of calendar year (held flat outside the table)."""
    return {sid: {c: _clamped(grp.set_index("year")[c].to_dict()) for c in ("wtp_green", "wtp_full", "tail_price")}
            for sid, grp in wtp.groupby("segment_id")}


def merchant_price_functions(segments: pd.DataFrame, wtp: pd.DataFrame) -> dict:
    """region -> volume-weighted mean segment tail price by year."""
    sub = wtp.merge(segments[["segment_id", "region", "volume_mw"]], on="segment_id", how="inner")
    sub["wp"] = sub.tail_price * sub.volume_mw
    agg = sub.groupby(["region", "year"]).agg(wp=("wp", "sum"), v=("volume_mw", "sum")).reset_index()
    agg["price"] = agg.wp / agg.v
    return {r: _clamped(grp.set_index("year").price.to_dict()) for r, grp in agg.groupby("region")}


def plant_fixed_components_for(t: int, mode: str, st: Settings, policy) -> dict:
    return plant_fixed_components(t, construction_years=st.construction_years, profile=st.spend_profile, lifetime=st.lifetime,
                                  nameplate_mw=st.nameplate_mw, fom_usd_per_kw_yr=st.fom_usd_per_kw_yr,
                                  upgrade_usd_per_kw=st.delivery[base_mode(mode)]["upgrade_usd_per_kw"],
                                  grant_usd_per_kw=policy.grant_usd_per_kw[t])


def contract_components_for(t: int, d: int, arrival: int, window: str, mode: str, st: Settings, policy, fns: dict) -> dict:
    """energy_cash_components of one contract row; a private wire adds delivery.colo.bypass_value_usd_per_mwh (the net
    behind-the-meter value) to the price of its contract years only."""
    colo = base_mode(mode) == "colo"
    dm = st.delivery[base_mode(mode)]
    price = fns["wtp_green" if window == "green" else "wtp_full"]
    bypass = float(dm.get("bypass_value_usd_per_mwh", 0.0)) if colo else 0.0
    wtp = (lambda y: price(y) + bypass) if bypass else price
    return energy_cash_components(t, construction_years=st.construction_years, lifetime=st.lifetime, delivery=d, arrival=arrival,
                                  contract_years=st.contract_years, wtp=wtp,
                                  tail=fns["tail_price"], var_cost=st.var_cost, adder=dm["adder_usd_per_mwh"],
                                  haircut=float(dm["haircut"]), ptc=ptc_function(policy, t, t + st.construction_years),
                                  standby_per_mw_yr=st.standby_per_mw_yr, pre_arrival_sales=not colo)


def merchant_components_for(t: int, d: int, mode: str, st: Settings, policy, price_fn) -> dict:
    if base_mode(mode) == "colo":
        return {"merchant": {}, "variable": {}, "ptc": {}}   # private wire: no sales into the regional pool
    return merchant_components(t, construction_years=st.construction_years, lifetime=st.lifetime, delivery=d, price=price_fn,
                               var_cost=st.var_cost, ptc=ptc_function(policy, t, t + st.construction_years))


def build_tables(segments: pd.DataFrame, wtp: pd.DataFrame, regions: pd.DataFrame, cfg: dict, policy, design, years, price_index, *,
                 pools: pd.DataFrame, cells: pd.DataFrame):
    """Plant rows per (region, mode, order year) and contract rows per (segment, mode, order year) with an open window.

    ``pools`` (colo.POOL_COLUMNS) and ``cells`` (schema.COLO_CELL_COLUMNS) give the private-wire pools: a region gets one
    mode per pool, with plant rows from the pool's earliest order year, the pool's lead time and contract rows only for
    the segments holding a cell of that pool; a pool's rows exist also when its demand region has no usable site of its
    own (no grid rows there). Grid rows do not depend on the pools. A private-wire plant row exists only in order years
    with at least one contract row: it sells nothing into the regional pool, so without a contract it could only idle."""
    st = Settings.from_cfg(cfg, design, price_index)
    fns, mprice = series_lookup(wtp), merchant_price_functions(segments, wtp)
    years = [int(t) for t in years]
    capex = {t: capex_pv_factor(t, construction_years=st.construction_years, profile=st.spend_profile, wacc=policy.wacc[t],
                                itc=policy.itc[t], base_year=st.base_year, base_wacc=st.base_wacc) for t in years}
    cell_segs: dict = defaultdict(set)
    for s, md, cap in cells[["segment_id", "mode", "cap_mw"]].itertuples(index=False):
        if float(cap) > 0.0:
            cell_segs[md].add(s)
    pool_modes = {r: [(md, float(lead), int(first))
                      for md, lead, first in zip(grp["mode"], grp.lead_years, grp.earliest_order_year, strict=True)]
                  for r, grp in pools.groupby("region", sort=False)}
    supply = {r.region: r for r in regions.itertuples(index=False)}
    plant_rows, contract_rows = [], []
    for region in [*supply, *sorted(set(pool_modes) - set(supply))]:   # supply regions first, in their order
        if region not in mprice:
            continue
        segs = list(segments[segments.region == region].itertuples(index=False))
        r = supply.get(region)
        # (mode, lead, first order year, eligible segments: None = all)
        specs = [] if r is None else [("grid", float(r.lead_grid), years[0], None)]
        specs += [(md, lead, first, cell_segs[md]) for md, lead, first in pool_modes.get(region, []) if cell_segs.get(md)]
        for mode, lead, first_year, eligible in specs:
            colo = base_mode(mode) == "colo"
            for t in years:
                if t < first_year:
                    continue
                w_t, d = policy.wacc[t], delivery_year(t, st.construction_years, lead)
                rows = []
                for s in segs:
                    if eligible is not None and s.segment_id not in eligible:
                        continue
                    if s.kind == "existing":      # turnover opens a re-sign window; no transition-asset lock
                        window = "recontract" if d >= int(s.arrival_year) - st.early else None
                    else:
                        window = window_class(int(s.arrival_year), d, early=st.early, wait=st.wait, lock=st.lock,
                                              recontract=st.recontract, extend=st.extend)
                    if window is None:
                        continue
                    cash = sum_components(contract_components_for(t, d, int(s.arrival_year), window, mode, st, policy, fns[s.segment_id]))
                    rows.append(dict(segment_id=s.segment_id, region=region, mode=mode, year=t, delivery_year=d, window=window,
                                     coef_pv_usd_per_mw=pv_of({}, cash, order_year=t, wacc=w_t, base_year=st.base_year,
                                                              base_wacc=st.base_wacc),
                                     haircut=float(st.delivery[base_mode(mode)]["haircut"]), arrival_year=int(s.arrival_year)))
                if colo and not rows:
                    continue                      # a private wire with no open window: no contract and no merchant sales
                start, end = plant_fixed_cash(plant_fixed_components_for(t, mode, st, policy))
                fixed_pv = -pv_of(start, end, order_year=t, wacc=w_t, base_year=st.base_year, base_wacc=st.base_wacc)
                merch = 0.0 if colo else pv_of({}, sum_components(merchant_components_for(t, d, mode, st, policy, mprice[region])),
                                               order_year=t, wacc=w_t, base_year=st.base_year, base_wacc=st.base_wacc)
                plant_rows.append(dict(region=region, mode=mode, year=t, delivery_year=d, fixed_pv_usd=fixed_pv,
                                       merchant_pv_usd_per_mw=merch, project_supported=bool(policy.supported[t]), lead_years=lead))
                contract_rows += rows
    return (pd.DataFrame(plant_rows, columns=[*PLANT_COLUMNS, "lead_years"]),
            pd.DataFrame(contract_rows, columns=[*CONTRACT_COLUMNS, "arrival_year"]), capex)

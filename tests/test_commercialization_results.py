import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.commercialization import ROOT, results
from smr_dc_learning.commercialization import economics as ec
from smr_dc_learning.commercialization.colo import POOL_COLUMNS, POOL_SITE_COLUMNS, ColoPools
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.criteria import evaluate, takeoff_year
from smr_dc_learning.commercialization.demand import DROPS, MEMBER_COLUMNS
from smr_dc_learning.commercialization.results import (CASH_COLUMNS, LEDGER_COLUMNS, PLAN_FIELDS, cash_ledger, colo_summary, colo_tables,
                                                       funnel, peak_deficit, revenue_split, summary, support_reducible, timing_table)
from smr_dc_learning.commercialization.schema import (COLO_CELL_COLUMNS, COLO_SLOT_COLUMNS, PLANT_COLUMNS, CriterionSpec, ModelData,
                                                      Solution)
from smr_dc_learning.commercialization.wtp import wtp_table

DATA = ROOT / load_config()["inputs"]["processed_dir"]

EMPTY_PLANTS = pd.DataFrame(columns=["region", "mode", "year", "n_plants"])
EMPTY_MW = pd.DataFrame(columns=["region", "mode", "year", "mw"])
EMPTY_CONTRACTS = pd.DataFrame(columns=["segment_id", "region", "mode", "year", "mw"])
EMPTY_LEARNING = pd.DataFrame(columns=["year", "cum_modules", "cum_cost_usd", "capex_increment_usd"])
EMPTY_COHORTS = pd.DataFrame(columns=["year", "revenue_pv_usd", "fixed_pv_usd", "capex_pv_usd", "npv_pv_usd"])
EMPTY_CASH = pd.DataFrame(columns=LEDGER_COLUMNS)              # what the runner writes without a plan
CRIT = dict(passed=False, main_criterion_passed=False, main_window_gwe=None, first_window_start=None, longest_run_years=0, sunset_year=2035,
            takeoff_year=None, first_order_year=None, total_modules=0.0)
FUN = pd.DataFrame([("contractable", 1.0)], columns=["stage", "mw"])


def data(years, line=12.0, consecutive=3, sunset=2035):
    return ModelData(years=list(years), base_year=2030, modules_per_plant=6, plant_output_mw=429.66, plants=pd.DataFrame(columns=PLANT_COLUMNS),
                     contracts=pd.DataFrame(), segments=pd.DataFrame(), region_slots=pd.DataFrame(), manufacturing_cap_modules={},
                     capex_pv_factor={}, learning_modules=np.array([0.0]), learning_cost_usd=np.array([0.0]),
                     criterion=CriterionSpec(line, consecutive, sunset))


def solution(plants_by_year, npv_by_year):
    plants = pd.DataFrame([dict(region="R", mode="grid", year=y, n_plants=n) for y, n in plants_by_year.items()])
    cohorts = pd.DataFrame([dict(year=y, revenue_pv_usd=0.0, fixed_pv_usd=0.0, capex_pv_usd=0.0, npv_pv_usd=v) for y, v in npv_by_year.items()])
    return Solution("platform", "optimal", 0.0, 0.0, 0.0, 0.0, plants, EMPTY_CONTRACTS, EMPTY_MW, pd.DataFrame(), cohorts)


def test_commercialization_passes_after_sunset_with_consecutive_line_orders():
    years = range(2030, 2046)
    sup = {y: y <= 2035 for y in years}
    sol = solution({2034: 1, 2036: 2, 2037: 2, 2038: 2, 2040: 1}, {y: (1.0 if y >= 2036 else -5.0) for y in years})
    res = evaluate(sol, data(years), sup)
    assert res["passed"] and res["first_window_start"] == 2036 and res["longest_run_years"] == 3
    assert res["first_order_year"] == 2034 and res["total_modules"] == 48
    assert res["takeoff_year"] is None                     # no plant or contract rows to test


def test_commercialization_fails_when_line_not_sustained():
    years = range(2030, 2046)
    sol = solution({2036: 2, 2037: 1, 2038: 2}, {y: 0.0 for y in years})
    res = evaluate(sol, data(years), {y: y <= 2035 for y in years})
    assert not res["passed"] and res["longest_run_years"] == 1


def takeoff_data(slots=10.0, supported_2031=False, volume=5.0):
    years = [2030, 2031]
    plants = pd.DataFrame([dict(region="R", mode="grid", year=y, delivery_year=y, fixed_pv_usd=0.0, merchant_pv_usd_per_mw=0.0,
                                project_supported=(y == 2031 and supported_2031)) for y in years])
    contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=y, delivery_year=y, window="green",
                                   coef_pv_usd_per_mw=9.0, haircut=1.0) for y in years])
    segments = pd.DataFrame([dict(segment_id="S", region="R", buyer_class="other", price_bin=50.0, arrival_year=2030,
                                  kind="announced", volume_mw=volume, wholesale_usd_per_mwh=40.0)])
    return ModelData(years=years, base_year=2030, modules_per_plant=1, plant_output_mw=1.0, plants=plants, contracts=contracts,
                     segments=segments, region_slots=pd.DataFrame([dict(region="R", year=y, cum_plants=slots) for y in years]),
                     manufacturing_cap_modules={y: 1.0 for y in years}, capex_pv_factor={y: 1.0 for y in years},
                     learning_modules=np.array([0.0, 1.0, 2.0]), learning_cost_usd=np.array([0.0, 10.0, 18.0]),
                     criterion=CriterionSpec(1.0, 1, None))


def learned(cum_2030):
    plants = pd.DataFrame([dict(region="R", mode="grid", year=2030, n_plants=cum_2030)]) if cum_2030 else EMPTY_PLANTS
    contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=2030, mw=1.0)]) if cum_2030 else EMPTY_CONTRACTS
    learning = pd.DataFrame([dict(year=2030, cum_modules=cum_2030, cum_cost_usd=10.0 * cum_2030, capex_increment_usd=10.0 * cum_2030),
                             dict(year=2031, cum_modules=cum_2030, cum_cost_usd=10.0 * cum_2030, capex_increment_usd=0.0)])
    return Solution("platform", "optimal", 0.0, 0.0, 0.0, 0.0, plants, contracts, EMPTY_MW, learning, pd.DataFrame())


def test_takeoff_year_prices_one_more_plant_at_the_solution_experience():
    assert takeoff_year(learned(0.0), takeoff_data()) is None                 # 9 - 10 < 0 in both years
    assert takeoff_year(learned(1.0), takeoff_data()) == 2031                 # 9 - (18 - 10) > 0 after one plant
    assert takeoff_year(learned(1.0), takeoff_data(slots=1.0)) is None        # no free slot in 2031
    assert takeoff_year(learned(1.0), takeoff_data(supported_2031=True)) is None
    assert takeoff_year(learned(1.0), takeoff_data(volume=1.0)) is None       # the segment is used up


def test_peak_deficit_and_payback_year():
    cash = pd.DataFrame(dict(year=[2030, 2031, 2032, 2033, 2034], net=[2.0, -10.0, 1.0, 6.0, 1.0]))
    cash["cumulative"] = cash.net.cumsum()                    # 2, -8, -7, -1, 0
    assert peak_deficit(cash) == (-8.0, 2031, 2034)            # back to >= 0 in 2034, after the 2031 trough
    assert peak_deficit(cash.iloc[:4]) == (-8.0, 2031, None)   # never paid back
    assert peak_deficit(cash.assign(cumulative=cash.cumulative + 10.0)) == (0.0, None, None)


def ledger_case(wacc: dict):
    """A grid plant ordered in 2030 and a private-wire plant in 2031 with contracts, merchant sales and learning, under
    order-year WACCs ``wacc`` (base WACC 0.07): the cash ledger and the objective value of the same plan."""
    cfg = load_config()
    years = [2030, 2031]
    pol = SimpleNamespace(wacc=wacc, itc={2030: 0.3, 2031: 0.0}, grant_usd_per_kw={2030: 100.0, 2031: 0.0},
                          supported={2030: True, 2031: False}, ptc_usd_per_mwh=10.0, ptc_years=10, ptc_eligible=lambda y: y <= 2030,
                          ptc_value=lambda y: 10.0 if y <= 2030 else 0.0)
    design = SimpleNamespace(fom_usd_per_kwe_yr=150.0, vom_usd_per_mwh=3.0, fuel_usd_per_mwh=11.0)
    segs = pd.DataFrame([dict(segment_id="S", region="R", buyer_class="other", price_bin=80.0, arrival_year=2036, kind="announced",
                              volume_mw=600.0, wholesale_usd_per_mwh=45.0)])
    wtp = pd.DataFrame([dict(segment_id="S", year=y, wtp_green=90.0, wtp_full=80.0, tail_price=40.0) for y in range(2030, 2071)])
    regions = pd.DataFrame([dict(region="R", lead_grid=4.0)])
    pools = pd.DataFrame([dict(pool_id="R#1", mode="colo:R#1", region="R", n_clusters=1, n_sites=1, earliest_order_year=2030,
                               lead_years=3.0, max_plants=2, colo_mw=300.0, cap_mw=300.0)])
    cells = pd.DataFrame([dict(segment_id="S", mode="colo:R#1", cap_mw=300.0)])
    pi = {2022: 118.023, 2024: 125.428}
    plants, contracts, capex = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    assert set(zip(contracts["mode"], contracts.year, strict=True)) == {("grid", 2030), ("grid", 2031), ("colo:R#1", 2030), ("colo:R#1", 2031)}
    d = ModelData(years=years, base_year=2030, modules_per_plant=6, plant_output_mw=0.93 * 462.0, plants=plants, contracts=contracts,
                  segments=segs, region_slots=pd.DataFrame([dict(region="R", year=y, cum_plants=5.0) for y in years]),
                  manufacturing_cap_modules={y: 12.0 for y in years}, capex_pv_factor=capex,
                  learning_modules=np.array([0.0, 6.0, 12.0]), learning_cost_usd=np.array([0.0, 4.0e9, 7.0e9]),
                  criterion=CriterionSpec(12.0, 5, 2030), merchant_share_max=0.2)
    sol = Solution("platform", "optimal", 0.0, 0.0, 0.0, 0.0,
                   pd.DataFrame([dict(region="R", mode="grid", year=2030, n_plants=1.0), dict(region="R", mode="colo:R#1", year=2031, n_plants=1.0)]),
                   pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=2030, mw=300.0),
                                 dict(segment_id="S", region="R", mode="colo:R#1", year=2031, mw=250.0)]),
                   pd.DataFrame([dict(region="R", mode="grid", year=2030, mw=60.0)]),
                   pd.DataFrame([dict(year=2030, cum_modules=6.0, cum_cost_usd=4.0e9, capex_increment_usd=4.0e9),
                                 dict(year=2031, cum_modules=12.0, cum_cost_usd=7.0e9, capex_increment_usd=3.0e9)]),
                   pd.DataFrame())
    c = contracts.set_index(["segment_id", "mode", "year"]).coef_pv_usd_per_mw
    p = plants.set_index(["region", "mode", "year"])
    objective = (c[("S", "grid", 2030)] * 300.0 + c[("S", "colo:R#1", 2031)] * 250.0 + p.merchant_pv_usd_per_mw[("R", "grid", 2030)] * 60.0
                 - p.fixed_pv_usd[("R", "grid", 2030)] - p.fixed_pv_usd[("R", "colo:R#1", 2031)] - capex[2030] * 4.0e9 - capex[2031] * 3.0e9)
    st = ec.Settings.from_cfg(cfg, design, pi)
    return cash_ledger(sol, d, st, pol, ec.series_lookup(wtp), ec.merchant_price_functions(segs, wtp)), objective


def test_cash_ledger_discounts_back_to_the_cohort_values():
    cash, objective = ledger_case({2030: 0.07, 2031: 0.07})
    uniform = lambda col: float((cash[col] * 1.07 ** -(cash.year - 2030)).sum())  # noqa: E731
    assert uniform("net") == pytest.approx(objective, rel=1e-9) and cash.attrs["pv"]["net"] == pytest.approx(objective, rel=1e-9)
    assert cash.attrs["pv"] == cash.attrs["pv_base_wacc"]                      # one WACC: both conventions coincide exactly
    assert np.allclose(cash.public_support, cash.itc + cash.grant + cash.ptc)
    assert cash.attrs["pv"]["public_support"] == pytest.approx(uniform("itc") + uniform("grant") + uniform("ptc"))
    assert cash.grant.sum() == pytest.approx(100.0 * 462_000.0)
    assert cash.itc.sum() == pytest.approx(0.3 * 4.0e9) and cash.set_index("year").itc[2035] == pytest.approx(0.3 * 4.0e9)
    assert cash.set_index("year").fixed_om.get(2035, 0.0) == 0.0             # the 2035 operating year is paid in 2036
    # revenue by part: pre-arrival sales (the grid plant delivers in 2035, the load arrives in 2036; a private wire idles),
    # 20 contract years from 2036 and the tail to retirement
    assert list(cash.columns) == LEDGER_COLUMNS == ["year", *CASH_COLUMNS, "net", "cumulative", "public_support"]
    assert np.allclose(cash.net, cash[CASH_COLUMNS].sum(axis=1))
    by = cash.set_index("year")
    assert by.revenue_pre[by.revenue_pre > 0].index.tolist() == [2036]           # 2035 sales of the grid plant, paid in 2036
    assert by.revenue_pre.sum() == pytest.approx(40.0 * 8760.0 * 300.0)
    paid = by.revenue_contract[by.revenue_contract > 0].index
    assert paid.min() == 2037 and paid.max() == 2056 and (by.revenue_tail[by.revenue_tail > 0].index > 2056).all()
    split = revenue_split(cash)
    for key, col in (("revenue_contract_pv_usd", "revenue_contract"), ("revenue_tail_pv_usd", "revenue_tail"),
                     ("revenue_pre_pv_usd", "revenue_pre"), ("revenue_merchant_pv_usd", "merchant")):
        assert split[key] == pytest.approx(uniform(col))
    assert split["revenue_contract_pv_usd"] > split["revenue_tail_pv_usd"] > split["revenue_pre_pv_usd"] > 0.0


def test_ledger_pvs_follow_the_objective_under_a_loan_guarantee():
    cash, objective = ledger_case({2030: 0.05, 2031: 0.07})      # the 2030 cohort is financed at 5 %
    pv, base = cash.attrs["pv"], cash.attrs["pv_base_wacc"]
    assert sum(pv[c] for c in CASH_COLUMNS) == pytest.approx(objective, rel=1e-9) and pv["net"] == pytest.approx(objective, rel=1e-9)
    assert base["net"] == pytest.approx(float((cash.net * 1.07 ** -(cash.year - 2030)).sum()), rel=1e-9)
    assert abs(pv["net"] - base["net"]) > 1e6                                  # the guarantee's financing value
    s = summary(sol(lens="platform", status="optimal", objective=objective, bound=objective), data(range(2030, 2061)), ctx_for(), CRIT,
                cash, FUN)
    assert s["guarantee_value_pv_usd"] == pytest.approx(pv["net"] - base["net"])
    assert s["public_support_pv_usd"] == pytest.approx(pv["itc"] + pv["grant"] + pv["ptc"])   # cash support only
    assert s["revenue_contract_pv_usd"] == pv["revenue_contract"] and s["public_support_usd"] == pytest.approx(cash.public_support.sum())


def test_cash_ledger_refuses_a_component_it_does_not_know(monkeypatch):
    sol = Solution("platform", "optimal", 0.0, 0.0, 0.0, 0.0, EMPTY_PLANTS,
                   pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=2030, mw=1.0)]), EMPTY_MW, EMPTY_LEARNING,
                   EMPTY_COHORTS)
    d = SimpleNamespace(contracts=pd.DataFrame([dict(segment_id="S", mode="grid", year=2030, delivery_year=2035, arrival_year=2035,
                                                     window="green")]), plants=pd.DataFrame(columns=["region", "mode", "year"]))
    monkeypatch.setattr(ec, "contract_components_for", lambda *a, **k: {"revenue": {2036: 1.0}})     # the old one-column key
    with pytest.raises(ValueError, match="revenue"):
        cash_ledger(sol, d, SimpleNamespace(construction_years=5, spend_profile="level", base_year=2030, base_wacc=0.07),
                    SimpleNamespace(itc={}, wacc={2030: 0.07}), {"S": None}, {})


def test_a_plan_without_cash_has_the_ledger_columns_of_a_run_without_a_plan():
    empty = Solution("platform", "optimal", 0.0, 0.0, 0.0, 0.0, EMPTY_PLANTS, EMPTY_CONTRACTS, EMPTY_MW, EMPTY_LEARNING, EMPTY_COHORTS)
    d = SimpleNamespace(contracts=pd.DataFrame(columns=["segment_id", "mode", "year"]), plants=pd.DataFrame(columns=["region", "mode", "year"]))
    cash = cash_ledger(empty, d, SimpleNamespace(construction_years=5, spend_profile="level", base_year=2030, base_wacc=0.07),
                       SimpleNamespace(itc={}, wacc={}), {}, {})
    assert cash.empty and list(cash.columns) == LEDGER_COLUMNS        # so cash_flows.csv has one header with or without a plan
    assert cash.attrs["pv"]["net"] == 0.0 and "pv" not in EMPTY_CASH.attrs


# ---- summary: bounds, statuses, GWe clocks, policy flags -------------------------------------------------------------

NO_POOLS = ColoPools(pd.DataFrame(columns=POOL_COLUMNS), pd.DataFrame(columns=["pool_id", "cluster_id", "colo_mw"]),
                     pd.DataFrame(columns=POOL_SITE_COLUMNS), pd.DataFrame(columns=COLO_CELL_COLUMNS), pd.DataFrame(columns=COLO_SLOT_COLUMNS), 0.0)


def ctx_for(segments=None, *, carbon=0.0, premium=0.0, tally=None, members=None, anchor=None, cfg=None):
    seg = segments if segments is not None else pd.DataFrame(columns=["segment_id", "region", "volume_mw"])
    if anchor is None:
        anchor = pd.DataFrame([dict(cluster_id="A", year=2050, demand_expected_mw=100.0, demand_pipeline_expected_mw=60.0,
                                    demand_unannounced_mw=10.0, is_smr_candidate=True, candidate_tier="t")])
    policy = SimpleNamespace(case_id="P", carbon_usd_per_t=carbon, mandated_premium_usd_per_mwh=premium)
    return SimpleNamespace(cfg=cfg or load_config(), inputs=SimpleNamespace(anchor_demand=anchor), policy=policy, segments=seg,
                           colo=NO_POOLS, members=members if members is not None else pd.DataFrame(columns=MEMBER_COLUMNS),
                           demand_tally={**dict.fromkeys(("announced_mw", "unannounced_mw", "existing_turnover_mw", *DROPS), 0.0),
                                         **(tally or {})})


def wtp_ctx(carbon=0.0, premium=0.0):
    """A clean buyer (1 MW) and another buyer (3 MW), both at 40 USD/MWh in 2030-2040, with their willingness to pay."""
    segs = pd.DataFrame([dict(segment_id=s, region="R", buyer_class=b, kind="announced", volume_mw=v, wholesale_usd_per_mwh=30.0,
                              price_level_usd_per_mwh=40.0) for s, b, v in (("C", "clean_buyer", 1.0), ("O", "other", 3.0))])
    prices = pd.DataFrame([dict(segment_id=s, year=y, price_usd_per_mwh=40.0) for s in ("C", "O") for y in range(2030, 2041)])
    ctx = ctx_for(segs, carbon=carbon, premium=premium)
    ctx.segment_prices, ctx.wtp = prices, wtp_table(segs, prices, ctx.cfg, ctx.policy)
    return ctx


def sol(lens="public_min_support", status="time_limit", objective=-340.97e6, bound=-254.03e6, meta=None, plants=None):
    return Solution(lens, status, objective, bound, None, 900.0, plants if plants is not None else EMPTY_PLANTS, EMPTY_CONTRACTS,
                    EMPTY_MW, EMPTY_LEARNING, EMPTY_COHORTS, dict(meta or {}))


def summarize(s, d=None, ctx=None, crit=CRIT):
    return summary(s, d if d is not None else data(range(2030, 2061)), ctx or ctx_for(), crit, EMPTY_CASH, FUN)


def test_summary_support_bounds_come_from_the_dual_bound_not_the_incumbent():
    s = summarize(sol())                                                      # NPV solve stopped at the time limit
    assert s["support_lower_bound_usd"] == pytest.approx(254.03e6) and s["support_at_incumbent_usd"] == pytest.approx(340.97e6)
    assert s["time_limit_hit"] and not s["unresolved"] and s["bound_usd"] == pytest.approx(-254.03e6)
    exact = summarize(sol(status="optimal", objective=-340.46e6, bound=None))  # an exact solve reports no separate bound
    assert exact["support_lower_bound_usd"] == exact["support_at_incumbent_usd"] == pytest.approx(340.46e6)
    assert summarize(sol(bound=None))["support_lower_bound_usd"] is None          # time-limited without a bound: nothing proven
    assert summarize(sol(bound=46.3e6))["support_lower_bound_usd"] == 0.0        # the bound does not even prove support is needed
    assert summarize(sol(lens="platform"))["support_lower_bound_usd"] is None
    open_ = summarize(sol(objective=None, bound=None))
    assert open_["unresolved"] and open_["support_lower_bound_usd"] is None and open_["support_at_incumbent_usd"] is None
    planless = summarize(sol(objective=None, bound=-120.0e6))                    # no plan yet, but the bound proves a floor
    assert planless["unresolved"] and planless["support_lower_bound_usd"] == pytest.approx(120.0e6)
    assert planless["support_at_incumbent_usd"] is None
    infeasible = summarize(sol(status="infeasible", objective=None, bound=None))
    assert not infeasible["unresolved"] and infeasible["support_lower_bound_usd"] is None


def l3_record(value, status="optimal", window_start=2056, **kw):
    return dict(dict(value_usd=value, lower_bound_usd=value, status=status, npv_status=status, window_start=window_start, ledger_npv_usd=-1.0,
                     idle_plants=2.0, unresolved_starts=[], wall_s=1.0), **kw)


def test_time_limit_hit_reads_the_solve_statuses():
    assert not summarize(sol(status="optimal", meta={"statuses": {2030: "optimal", 2031: "optimal"}}))["time_limit_hit"]
    assert summarize(sol(status="optimal", meta={"statuses": {2030: "optimal", 2031: "time_limit"}}))["time_limit_hit"]
    for key in ("stage2_status", "tie_break_status"):
        assert summarize(sol(status="optimal", meta={key: "time_limit"}))["time_limit_hit"], key
    earlier = {2030: dict(status="optimal", tie_break_status="time_limit"), 2031: dict(status="optimal", tie_break_status=None)}
    assert summarize(sol(status="optimal", meta={"year_solves": earlier}))["time_limit_hit"]     # an earlier market year's tie-break
    assert summarize(sol(status="optimal"), crit=dict(CRIT, takeoff_undecided_years=[2036]))["time_limit_hit"]   # a takeoff-year solve
    for key in ("status", "npv_status"):                     # either stage of a companion L3 solve
        rec = l3_record(5.0, **{key: "time_limit"})
        assert summarize(sol(status="optimal", meta={"l3_solves": {"min_support": rec}}))["time_limit_hit"], key
    # a window start that stopped but cannot beat the chosen plan leaves the aggregate status optimal: no time-limit stop
    starts = {2046: dict(status="optimal"), 2047: dict(status="time_limit", bound_usd=-400.0e6)}
    assert not summarize(sol(status="optimal", meta={"window_starts": starts}))["time_limit_hit"]


def test_l3_summary_reports_each_solve_and_values_the_gap_at_its_window_start():
    solves = dict(postsunset_gap=l3_record(2.244e9, window_start=2056),
                  postsunset_gap_no_support=l3_record(5.0e9, window_start=2050, idle_plants=0.0),
                  min_support=l3_record(348.3e6, status="time_limit", window_start=2046, lower_bound_usd=126.7e6))
    s = summarize(sol(status="infeasible", objective=None, bound=None, meta=dict(l3_solves=solves)))
    assert not s["unresolved"] and s["time_limit_hit"] and "raw_status" not in s
    assert s["postsunset_gap_usd"] == 2.244e9 and s["postsunset_gap_status"] == "optimal" and s["postsunset_gap_window_start"] == 2056
    assert s["postsunset_gap_lower_bound_usd"] == 2.244e9 and s["postsunset_gap_idle_plants"] == 2.0
    assert s["postsunset_gap_at_window_usd"] == pytest.approx(2.244e9 * 1.07 ** 26)        # 2030 PV carried to 2056
    assert s["postsunset_gap_no_support_at_window_usd"] == pytest.approx(5.0e9 * 1.07 ** 20)
    assert s["postsunset_gap_no_support_usd"] == 5.0e9 and s["postsunset_gap_no_support_idle_plants"] == 0.0
    assert s["postsunset_gap_support_reducible_usd"] == pytest.approx(5.0e9 - 2.244e9)
    assert s["min_support_no_recovery_usd"] == 348.3e6 and s["min_support_lower_bound_usd"] == 126.7e6
    assert s["min_support_status"] == "time_limit" and s["min_support_window_start"] == 2046 and "min_support_at_window_usd" not in s
    empty = summarize(sol(lens="platform", status="optimal", objective=1.0, bound=1.0))
    assert empty["postsunset_gap_usd"] is None and empty["postsunset_gap_at_window_usd"] is None and empty["min_support_status"] is None


def test_support_reducible_needs_both_gaps_exact():
    base = dict(postsunset_gap=l3_record(2.0e9), postsunset_gap_no_support=l3_record(5.0e9))
    assert support_reducible(base) == pytest.approx(3.0e9)
    assert support_reducible(dict(base, postsunset_gap_no_support=l3_record(5.0e9, status="time_limit"))) is None   # an upper bound only
    assert support_reducible(dict(base, postsunset_gap=l3_record(None))) is None
    # a zero gap is optimal whatever the aggregated status says (a gap is >= 0)
    assert support_reducible(dict(base, postsunset_gap=l3_record(0.4, status="time_limit"))) == pytest.approx(5.0e9 - 0.4)
    assert support_reducible({}) is None


def test_a_market_year_without_a_plan_leaves_the_run_unresolved():
    stop = summarize(sol(lens="market", status="time_limit", objective=5.0, bound=None,
                         meta=dict(statuses={2030: "optimal", 2031: "time_limit"}, failed_year=2031)))
    assert stop["unresolved"] and stop["failed_year"] == 2031 and stop["time_limit_hit"]
    done = summarize(sol(lens="market", status="time_limit", objective=5.0, bound=None, meta=dict(statuses={2030: "time_limit"})))
    assert not done["unresolved"] and done["failed_year"] is None and done["time_limit_hit"]


def test_a_run_without_a_cash_ledger_reports_no_cash_fields():
    keys = ("public_support_usd", "public_support_pv_usd", "guarantee_value_pv_usd", "revenue_contract_pv_usd", "revenue_tail_pv_usd",
            "revenue_pre_pv_usd", "revenue_merchant_pv_usd", "peak_deficit_usd", "peak_deficit_year", "payback_year")
    for s in (sol(status="infeasible", objective=None, bound=None), sol(lens="platform", objective=None, bound=None),
              sol(lens="market", status="infeasible", objective=5.0, bound=None, meta=dict(failed_year=2031))):
        out = summarize(s)                                    # the runner builds no ledger for these: EMPTY_CASH, no attrs["pv"]
        assert all(out[k] is None for k in keys), s.status


def test_without_a_whole_plan_deployment_criterion_and_takeoff_are_none_not_zero():
    crit = dict(CRIT, passed=True, main_criterion_passed=True, main_window_gwe={"2040_2044": 0.5, "2045_2049": 0.0}, first_window_start=2040,
                longest_run_years=5, takeoff_year=2041, takeoff_undecided_years=[2036], first_order_year=2033, total_modules=60.0)
    plants = pd.DataFrame([dict(region="R", mode="colo:R#1", year=2033, n_plants=1.0)])       # a failed market year's partial plan
    partial = dict(failed_year=2034, idle_plants=1.0, statuses={2033: "optimal", 2034: "interrupted"})
    for s, stopped in ((sol(status="infeasible", objective=None, bound=None), False),         # L3 without a plan
                       (sol(objective=None, bound=-120.0e6), True),                           # L3 unresolved
                       (sol(lens="platform", objective=None, bound=None), True),              # stopped without an incumbent
                       (sol(lens="market", status="interrupted", objective=5.0, bound=None, meta=partial, plants=plants), False)):
        out = summarize(s, crit=crit)
        assert all(out[k] is None for k in PLAN_FIELDS), (s.lens, s.status)
        assert out["ordered_gwe_by_year"] == out["inservice_gwe_by_year"] == {2040: None, 2050: None, 2060: None}
        # not plan fields: the policy and the solves; an undecided takeoff year counts only with a whole plan (without
        # one the run makes no takeoff solves), so only a solve status at the time limit sets time_limit_hit here
        assert out["sunset_year"] == 2035 and out["time_limit_hit"] is stopped, (s.lens, s.status)
    assert out["solver_meta"]["failed_year"] == 2034 and out["objective_usd"] == 5.0    # the partial plan stays in the meta
    whole = summarize(sol(lens="platform", status="optimal", objective=0.0, bound=0.0), crit=dict(CRIT, takeoff_undecided_years=[]))
    assert whole["total_modules"] == 0.0 and whole["criterion_passed"] is False and whole["colo_plants"] == 0.0   # zero deployment
    assert whole["takeoff_undecided_years"] == [] and whole["ordered_gwe_by_year"] == {2040: 0.0, 2050: 0.0, 2060: 0.0}
    assert set(PLAN_FIELDS) <= set(whole)


def test_the_minimum_support_bound_is_at_least_the_npv_bound():
    # an L3 plan's post-sunset cohorts are >= 0, so its no-recovery support is at least max(0, -NPV) >= -bound_usd
    solves = dict(postsunset_gap=l3_record(0.0), min_support=l3_record(348.3e6, status="time_limit", lower_bound_usd=126.7e6))
    s = summarize(sol(meta=dict(l3_solves=solves)))                           # NPV bound -254.03e6
    assert s["support_lower_bound_usd"] == pytest.approx(254.03e6) and s["min_support_lower_bound_usd"] == pytest.approx(254.03e6)
    assert s["min_support_no_recovery_usd"] == 348.3e6 and s["solver_meta"]["l3_solves"]["min_support"]["lower_bound_usd"] == 126.7e6
    tight = dict(solves, min_support=l3_record(348.3e6, status="time_limit", lower_bound_usd=300.0e6))
    assert summarize(sol(meta=dict(l3_solves=tight)))["min_support_lower_bound_usd"] == 300.0e6    # its own bound is tighter
    assert summarize(sol(bound=None, meta=dict(l3_solves=solves)))["min_support_lower_bound_usd"] == 126.7e6   # no NPV bound


def test_reported_floats_never_show_negative_zero():
    s = summarize(sol(lens="platform", status="optimal", objective=-0.0, bound=-0.0, meta=dict(ledger_npv_usd=-0.0, scale=1e6,
                                                                                             year_solves={2030: dict(objective_usd=-0.0)})))
    for v in (s["objective_usd"], s["bound_usd"], s["ledger_npv_usd"], s["solver_meta"]["year_solves"][2030]["objective_usd"]):
        assert v == 0.0 and np.copysign(1.0, v) == 1.0
    assert "-0.0" not in json.dumps(s, default=str)


@pytest.mark.parametrize("status", ["interrupted", "gurobi_status_12", "gurobi_status_16"])
def test_a_failure_for_any_reason_is_unresolved(status):
    market = summarize(sol(lens="market", status=status, objective=5.0, bound=None,
                           meta=dict(statuses={2030: "optimal", 2031: status}, failed_year=2031)))
    assert market["unresolved"] and not market["time_limit_hit"]
    for lens in ("public_min_support", "platform"):                 # no plan and no proof of infeasibility
        assert summarize(sol(lens=lens, status=status, objective=None, bound=None))["unresolved"], lens


def test_summary_reports_idle_plants_private_wires_and_the_revenue_split():
    plants = pd.DataFrame([dict(region="R", mode="grid", year=2044, n_plants=2.0), dict(region="R", mode="colo:R#1", year=2044, n_plants=1.0)])
    s = sol(lens="platform", status="optimal", objective=1.0, bound=1.0, meta=dict(idle_plants=1.0), plants=plants)
    s.contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="colo:R#1", year=2044, mw=300.0),
                                dict(segment_id="S", region="R", mode="grid", year=2044, mw=500.0)])
    cash = pd.DataFrame(dict(year=[2030, 2031], revenue_contract=[0.0, 107.0], revenue_tail=[0.0, 0.0], revenue_pre=[10.0, 0.0],
                             merchant=[0.0, 0.0], public_support=[0.0, 0.0], net=[10.0, 107.0], cumulative=[10.0, 117.0]))
    cash.attrs["pv"] = dict(revenue_contract=100.0, revenue_tail=0.0, revenue_pre=10.0, merchant=0.0, public_support=0.0, net=110.0)
    out = summary(s, data(range(2030, 2061)), ctx_for(), CRIT, cash, FUN)
    assert out["idle_plants"] == 1.0 and out["colo_plants"] == 1.0 and out["colo_contracted_mw"] == 300.0
    assert out["n_pools"] == 0 and out["contractable_by_25b_tier_mw"] == {}                  # no pools, no members here
    assert out["revenue_contract_pv_usd"] == 100.0 and out["revenue_pre_pv_usd"] == 10.0
    assert out["revenue_tail_pv_usd"] == 0.0 and out["revenue_merchant_pv_usd"] == 0.0 and out["peak_deficit_usd"] == 0.0


def pools_ctx():
    pools = pd.DataFrame([dict(pool_id="MISO#20", mode="colo:MISO#20", region="MISO", n_clusters=2, n_sites=2, earliest_order_year=2033,
                               lead_years=2.0, max_plants=8, colo_mw=500.0, cap_mw=480.0),
                          dict(pool_id="PJM#1", mode="colo:PJM#1", region="PJM", n_clusters=1, n_sites=2, earliest_order_year=2033,
                               lead_years=2.0, max_plants=4, colo_mw=100.0, cap_mw=90.0)])
    sites = pd.DataFrame([dict(pool_id="MISO#20", site_id="a", site_region="ERCOT", plants=4, earliest=2033),
                          dict(pool_id="MISO#20", site_id="b", site_region="ERCOT", plants=4, earliest=2033),
                          dict(pool_id="PJM#1", site_id="c", site_region="PJM", plants=2, earliest=2033),
                          dict(pool_id="PJM#1", site_id="d", site_region="MISO", plants=2, earliest=2034)])
    clusters = pd.DataFrame([dict(pool_id="MISO#20", cluster_id="c1", colo_mw=300.0), dict(pool_id="MISO#20", cluster_id="c2", colo_mw=200.0),
                             dict(pool_id="PJM#1", cluster_id="c3", colo_mw=100.0)])
    cells = pd.DataFrame([dict(segment_id="S1", mode="colo:MISO#20", cap_mw=480.0), dict(segment_id="S2", mode="colo:PJM#1", cap_mw=90.0)])
    return SimpleNamespace(colo=ColoPools(pools, clusters, sites, cells, pd.DataFrame(columns=["mode", "year", "cum_plants"]), 25.0))


def test_colo_tables_and_summary_show_where_private_wires_stand():
    ctx = pools_ctx()
    t = colo_tables(ctx)
    assert set(t) == {"colo_pools", "colo_sites", "colo_clusters", "colo_cells"}
    assert t["colo_pools"].set_index("pool_id").site_regions.to_dict() == {"MISO#20": "ERCOT", "PJM#1": "MISO;PJM"}
    s = sol(lens="platform", status="optimal", objective=1.0, bound=1.0,
            plants=pd.DataFrame([dict(region="MISO", mode="colo:MISO#20", year=2042, n_plants=1.0)]))
    out = colo_summary(s, ctx)
    assert out == dict(colo_plants=1.0, colo_contracted_mw=0.0, n_pools=2, pooled_colo_mw=600.0, colo_cells_mw=570.0, unpooled_colo_mw=25.0,
                       n_pool_sites=4, n_pool_sites_across_border=3)


def test_ledger_npv_falls_back_to_the_cohort_sum():
    s = sol(lens="platform", status="optimal", objective=3.0, bound=3.0)
    s.cohorts = pd.DataFrame([dict(year=2030, revenue_pv_usd=0.0, fixed_pv_usd=0.0, capex_pv_usd=0.0, npv_pv_usd=-2.0),
                              dict(year=2031, revenue_pv_usd=0.0, fixed_pv_usd=0.0, capex_pv_usd=0.0, npv_pv_usd=5.0)])
    assert summarize(s)["ledger_npv_usd"] == pytest.approx(3.0)


def test_gwe_clocks_distinguish_ordered_and_in_service():
    d = data(range(2030, 2061))
    d.plants = pd.DataFrame([dict(region="R", mode="grid", year=2043, delivery_year=2051),        # an 8-year interconnection lead
                             dict(region="R", mode="grid", year=2044, delivery_year=2049)])
    plants = pd.DataFrame([dict(region="R", mode="grid", year=2043, n_plants=1.0), dict(region="R", mode="grid", year=2044, n_plants=1.0)])
    s = summarize(sol(lens="platform", status="optimal", objective=1.0, bound=1.0, plants=plants), d)
    assert s["ordered_gwe_by_year"] == pytest.approx({2040: 0.0, 2050: 0.924, 2060: 0.924})
    assert s["inservice_gwe_by_year"] == pytest.approx({2040: 0.0, 2050: 0.462, 2060: 0.924})     # the plant's delivery year
    assert "delivering_gwe_by_year" not in s and "cumulative_gwe_by_year" not in s
    empty = summarize(sol(lens="platform", status="optimal", objective=0.0, bound=0.0), d)
    assert empty["ordered_gwe_by_year"] == empty["inservice_gwe_by_year"] == {2040: 0.0, 2050: 0.0, 2060: 0.0}


def test_policy_dependence_flag_and_wtp_uplift():
    s = summarize(sol(), ctx=wtp_ctx(carbon=100.0))
    assert s["market_support"] == ["carbon_price"] and s["post_sunset_wtp_policy_dependent"]
    assert s["wtp_policy_terms"] == {"carbon_usd_per_t": 100.0}
    # after the 2035 sunset the substitute (from 2034, 25 + 100 x 0.05 over the price) caps the 100 x 0.35 carbon uplift:
    # the clean buyer gains 30 - 15 (its clean value is now capped too), the other buyer 30
    assert s["wtp_policy_uplift_usd_per_mwh"] == pytest.approx((15.0 * 1.0 + 30.0 * 3.0) / 4.0)
    # without a sunset every year counts: 2030-2033 pay the uncapped 35 to both buyers
    s = summarize(sol(), ctx=wtp_ctx(carbon=100.0), crit=dict(CRIT, sunset_year=None))
    assert s["wtp_policy_uplift_usd_per_mwh"] == pytest.approx((4 * 35.0 + 7 * 15.0 + 3 * (4 * 35.0 + 7 * 30.0)) / 44.0)
    s = summarize(sol(), ctx=wtp_ctx(premium=40.0))
    assert s["market_support"] == ["mandated_premium"] and s["wtp_policy_terms"] == {"mandated_premium_usd_per_mwh": 40.0}
    assert s["wtp_policy_uplift_usd_per_mwh"] == pytest.approx(40.0)
    s = summarize(sol())
    assert s["market_support"] == [] and not s["post_sunset_wtp_policy_dependent"] and s["wtp_policy_terms"] == {}
    assert s["wtp_policy_uplift_usd_per_mwh"] == 0.0


# ---- funnel and timing table -------------------------------------------------------------------------------------------

def funnel_data():
    years = [2030, 2031]
    plants = pd.DataFrame([dict(region="R", mode=m, year=y, delivery_year=y + 5, fixed_pv_usd=0.0, merchant_pv_usd_per_mw=0.0,
                                project_supported=False) for m, y in (("grid", 2030), ("grid", 2031), ("colo", 2031))])
    row = lambda s, m, y, w, c: dict(segment_id=s, region="R", mode=m, year=y, delivery_year=y + 5, window=w, coef_pv_usd_per_mw=c, haircut=1.0)  # noqa: E731
    contracts = pd.DataFrame([row("A", "grid", 2030, "green", 20.0), row("A", "grid", 2031, "green", 20.0), row("A", "colo", 2031, "green", 20.0),
                              row("B", "grid", 2031, "recontract", 5.0)])
    segments = pd.DataFrame([dict(segment_id=s, region=r, volume_mw=v) for s, r, v in (("A", "R", 5.0), ("B", "R", 3.0), ("C", "Q", 2.0))])
    return ModelData(years=years, base_year=2030, modules_per_plant=1, plant_output_mw=1.0, plants=plants, contracts=contracts,
                     segments=segments,
                     region_slots=pd.DataFrame([dict(region="R", year=2030, cum_plants=0.0), dict(region="R", year=2031, cum_plants=2.0)]),
                     manufacturing_cap_modules={2030: 2.0, 2031: 3.0}, capex_pv_factor={y: 1.0 for y in years},
                     learning_modules=np.array([0.0, 1.0, 2.0]), learning_cost_usd=np.array([0.0, 10.0, 18.0]),
                     criterion=CriterionSpec(1.0, 1, None), merchant_share_max=0.2)


def test_funnel_stages_report_window_classes_drops_and_the_next_plant_price_test():
    d = funnel_data()
    ctx = ctx_for(d.segments, tally={"non_conus_mw": 1.5, "small_segments_mw": 0.1})      # demand.build_segments' keys
    f = funnel(ctx, d, sol(lens="platform", status="optimal", objective=0.0, bound=0.0)).set_index("stage").mw
    assert list(f.index) == ["national_expected_2050", "national_new_2050", "outside_increment_basis", "unannounced_not_contractable",
                             "added_existing_turnover", "dropped_non_conus", "dropped_ineligible", "dropped_unassigned_ba",
                             "dropped_small_segments", "contractable", "contractable_of_which_25b_smr_candidate", "green_window_eligible",
                             "recontract_only", "no_supply_region", "price_test_at_final_cost", "contracted"]
    assert f["national_new_2050"] == 70.0 and f["dropped_non_conus"] == 1.5 and f["contractable"] == 10.0
    # A: green row in 2031 (no slot is open in 2030); B: recontract rows only; C: no row in a region with an open slot
    assert f["green_window_eligible"] == 5.0 and f["recontract_only"] == 3.0 and f["no_supply_region"] == 2.0
    assert f["price_test_at_final_cost"] == 5.0           # the next plant costs G(1) - G(0) = 10 per MW: A (20) passes, B (5) fails
    s = sol(lens="platform", status="optimal", objective=0.0, bound=0.0)
    s.learning = pd.DataFrame([dict(year=2030, cum_modules=1.0, cum_cost_usd=10.0, capex_increment_usd=10.0)])
    s.contracts = pd.DataFrame([dict(segment_id="A", region="R", mode="grid", year=2031, mw=4.0)])
    f = funnel(ctx, d, s).set_index("stage").mw
    assert f["price_test_at_final_cost"] == 5.0 and f["contracted"] == 4.0   # at N = 1 the next plant costs 8: still only A
    d.contracts.loc[d.contracts.year == 2031, "coef_pv_usd_per_mw"] = 5.0      # only A's 2030 row still passes at 8
    assert funnel(ctx, d, s).set_index("stage").mw["price_test_at_final_cost"] == 5.0     # last order 2030: every row counts
    s.learning = pd.DataFrame([dict(year=2030, cum_modules=0.0, cum_cost_usd=0.0, capex_increment_usd=0.0),
                               dict(year=2031, cum_modules=1.0, cum_cost_usd=10.0, capex_increment_usd=10.0)])
    assert funnel(ctx, d, s).set_index("stage").mw["price_test_at_final_cost"] == 0.0     # last order 2031: the 2030 rows are out


def test_funnel_without_a_whole_plan_and_with_float_noise():
    d = funnel_data()
    tally = {"announced_mw": 60.0 + 3e-11, "unannounced_mw": 10.0}             # 70 - 70.00000000003: no persistent MW outside
    ctx = ctx_for(d.segments, tally=tally)
    f = funnel(ctx, d, sol(lens="platform", status="optimal", objective=0.0, bound=0.0)).set_index("stage").mw
    assert f["outside_increment_basis"] == 0.0 and np.copysign(1.0, f["outside_increment_basis"]) == 1.0
    for s in (sol(status="infeasible", objective=None, bound=None), sol(lens="market", objective=5.0, bound=None, meta=dict(failed_year=2031))):
        f = funnel(ctx, d, s).set_index("stage").mw
        assert np.isnan(f["price_test_at_final_cost"]) and np.isnan(f["contracted"]) and f["contractable"] == 10.0   # not 0
        out = summary(s, data(range(2030, 2061)), ctx, CRIT, EMPTY_CASH, funnel(ctx, d, s))
        assert out["funnel_mw"]["contracted"] is None and out["funnel_mw"]["price_test_at_final_cost"] is None


def test_timing_table_counts_open_slot_load_once_per_window_against_the_manufacturing_cap():
    d = funnel_data()
    t = timing_table(d).set_index("year")
    assert list(t.columns) == ["green_mw", "recontract_mw", "contractable_mw", "cap_plants", "fillable_plants"]
    assert t.loc[2030].to_dict() == dict(green_mw=0.0, recontract_mw=0.0, contractable_mw=0.0, cap_plants=2, fillable_plants=0)   # no open slot
    assert t.loc[2031].to_dict() == dict(green_mw=5.0, recontract_mw=3.0, contractable_mw=8.0, cap_plants=3, fillable_plants=10)  # 0.8 MW fills a plant


def test_timing_table_holds_private_wires_to_their_cells_and_pool_slots():
    d = funnel_data()
    d.segments = pd.concat([d.segments, pd.DataFrame([dict(segment_id="D", region="R", volume_mw=4.0)])], ignore_index=True)
    row = dict(segment_id="D", region="R", year=2031, delivery_year=2036, window="green", coef_pv_usd_per_mw=20.0, haircut=1.0)
    d.contracts = pd.concat([d.contracts, pd.DataFrame([dict(row, mode="colo:R#1"), dict(row, mode="colo:R#2")])], ignore_index=True)
    d.colo_cells = pd.DataFrame([dict(segment_id="D", mode="colo:R#1", cap_mw=0.5), dict(segment_id="D", mode="colo:R#2", cap_mw=0.75)])
    d.colo_slots = pd.DataFrame([dict(mode="colo:R#1", year=2031, cum_plants=1.0), dict(mode="colo:R#2", year=2031, cum_plants=1.0)])
    t = timing_table(d).set_index("year")
    assert t.at[2031, "green_mw"] == pytest.approx(5.0 + 1.25)                 # D, private wire only: min(4, 0.5 + 0.75)
    d.colo_cells.loc[1, "cap_mw"] = 5.0
    t = timing_table(d).set_index("year")
    assert t.at[2031, "green_mw"] == pytest.approx(5.0 + 4.0)                 # now its volume binds
    # grid plants fill at the merchant cap (0.8 MW each: 8 MW fill 10), private wires sell no merchant power (1 MW each: 4)
    assert t.at[2031, "fillable_plants"] == 10 + 4
    d.contracts.loc[d.contracts["mode"] == "grid", "haircut"] = 0.5          # half the generated MW reaches the grid load
    assert timing_table(d).set_index("year").at[2031, "fillable_plants"] == 20 + 4
    d.colo_slots.loc[1, "cum_plants"] = 0.0                                   # pool 2 has no site open in 2031
    t = timing_table(d).set_index("year")
    assert t.at[2031, "green_mw"] == pytest.approx(5.0 + 0.5) and t.at[2031, "contractable_mw"] == pytest.approx(8.0 + 0.5)


# ---- upper funnel closure ---------------------------------------------------------------------------------------------

def closure_anchor():
    """Two clusters, 2026-2050. A: announced 0, 0, 10, 30, 20 (a dip), 40 from 2031; unannounced 0 to 2028, 5, then 8 from
    2032; stock 100. B: announced 5 already in 2026 (no increment), unannounced 0; stock 50, ineligible (not an SMR
    candidate)."""
    rows = []
    a_level = {2026: 0.0, 2027: 0.0, 2028: 10.0, 2029: 30.0, 2030: 20.0}
    for y in range(2026, 2051):
        ann = a_level.get(y, 40.0)
        una = 0.0 if y < 2029 else (5.0 if y < 2032 else 8.0)
        rows.append(dict(cluster_id="A", year=y, serviceable_expected_mw=ann + 1.0, residual_serviceable_mw=1.0, demand_pipeline_expected_mw=ann,
                         demand_unannounced_mw=una, demand_existing_mw=100.0, demand_expected_mw=100.0 + ann + una, is_smr_candidate=True,
                         candidate_tier="priority_candidate"))
        rows.append(dict(cluster_id="B", year=y, serviceable_expected_mw=5.0, residual_serviceable_mw=0.0, demand_pipeline_expected_mw=5.0,
                         demand_unannounced_mw=0.0, demand_existing_mw=50.0, demand_expected_mw=55.0, is_smr_candidate=False,
                         candidate_tier="background_or_locked"))
    return pd.DataFrame(rows)


def test_funnel_upper_stages_close_and_show_the_25b_candidate_share():
    share = 0.5
    cfg = load_config(overrides={"demand": {"unannounced_share": share, "existing_turnover_per_year": 0.04}})
    anchor = closure_anchor()
    # what demand.build_segments keeps and tallies: A's 40 announced + 4 unannounced + 84 turnover; B's 42 turnover dropped
    seg = pd.DataFrame([dict(segment_id="s1", region="R", volume_mw=128.0)])
    members = pd.DataFrame([dict(segment_id="s1", cluster_id="A", mw=128.0, colo_mw=0.0)])
    tally = dict(announced_mw=40.0, unannounced_mw=8.0, existing_turnover_mw=126.0, ineligible_mw=42.0)
    ctx = ctx_for(seg, tally=tally, members=members, anchor=anchor, cfg=cfg)
    d = funnel_data()
    d.segments = seg
    d.contracts = d.contracts.iloc[0:0]
    f = funnel(ctx, d, sol(lens="platform", status="optimal", objective=0.0, bound=0.0)).set_index("stage").mw
    assert f["national_new_2050"] == pytest.approx(53.0) and f["outside_increment_basis"] == pytest.approx(5.0)   # B's 2026 load
    assert f["unannounced_not_contractable"] == pytest.approx(4.0) and f["added_existing_turnover"] == pytest.approx(126.0)
    drops = sum(f[k] for k in f.index if k.startswith("dropped_"))
    assert (f["national_new_2050"] - f["outside_increment_basis"] - f["unannounced_not_contractable"] + f["added_existing_turnover"]
            - drops) == pytest.approx(f["contractable"])
    assert f["contractable_of_which_25b_smr_candidate"] == pytest.approx(128.0)          # all of it comes from cluster A
    assert results.candidate_composition(ctx) == (128.0, {"priority_candidate": 128.0})


@pytest.mark.slow
@pytest.mark.skipif(not DATA.exists(), reason="needs the frozen inputs")
def test_upper_funnel_closes_on_the_frozen_inputs():
    from smr_dc_learning.commercialization.demand import build_segments
    from smr_dc_learning.commercialization.inputs import load_inputs
    inp = load_inputs(ROOT, load_config())
    for over in ({}, {"unannounced_share": 0.5, "existing_turnover_per_year": 0.05}, {"eligibility": "smr_candidate"}):
        cfg = load_config(overrides={"demand": over} if over else None)     # an empty mapping would replace the section
        seg, _, members, tally = build_segments(inp, cfg)
        a = inp.anchor_demand
        y2050 = a[a.year == 2050]
        top = float((y2050.demand_pipeline_expected_mw + y2050.demand_unannounced_mw).sum())
        share = float(cfg["demand"]["unannounced_share"])
        outside = top - tally["announced_mw"] - tally["unannounced_mw"]
        closed = (top - outside - (1.0 - share) * tally["unannounced_mw"] + tally["existing_turnover_mw"]
                  - sum(tally[k] for k in DROPS))
        assert closed == pytest.approx(float(seg.volume_mw.sum()), abs=0.1), over
        assert abs(outside) < 0.1, over                                       # every 2050 MW of the inputs is a persistent increment
        cand, tiers = results.candidate_composition(SimpleNamespace(members=members, inputs=inp))
        assert sum(tiers.values()) == pytest.approx(float(seg.volume_mw.sum())) and cand <= float(seg.volume_mw.sum()) + 1e-6
        if over.get("eligibility") == "smr_candidate":
            assert cand == pytest.approx(float(seg.volume_mw.sum()))

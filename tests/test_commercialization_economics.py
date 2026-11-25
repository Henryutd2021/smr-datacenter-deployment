import pandas as pd
import pytest

from smr_dc_learning.commercialization import economics as ec
from smr_dc_learning.commercialization.schema import PLANT_COLUMNS
from smr_dc_learning.integrated.finance import BatchSpec

CAPEX = 10000.0 * 125.428 / 118.023
FOM = 136.0 * 125.428 / 118.023
VC = (2.6 + 11.0) * 125.428 / 118.023


def spec(**kw):
    base = dict(capex_usd_per_kw=CAPEX, cap_mw=77.0, construction_years=5, lifetime_years=30, wacc=0.07, capacity_factor=0.93,
                fom_usd_per_kw_yr=FOM, vc_usd_per_mwh=VC, tenor_years=20, tail_price_usd_per_mwh=44.0)
    base.update(kw)
    return BatchSpec(**base)


def ours(**kw):
    base = dict(fom_usd_per_kw_yr=FOM, var_cost=VC, construction_years=5, lifetime=30, wacc=0.07, availability=0.93,
                contract_years=20, tail_price=44.0)
    base.update(kw)
    return ec.flat_cost_recovery_price(CAPEX, **base)


@pytest.mark.parametrize("kw_spec,kw_ours", [
    ({}, {}),
    ({"itc": 0.30}, {"itc": 0.30}),
    ({"tenor_years": 30, "tail_price_usd_per_mwh": 0.0}, {"contract_years": 30, "tail_price": 0.0}),
    ({"wacc": 0.05}, {"wacc": 0.05}),
    ({"ptc_usd_per_mwh": 29.0, "ptc_years": 10}, {"ptc": 29.0, "ptc_years": 10}),
    ({"delivery_delay_years": 2}, {"delay": 2}),
    ({"adder_usd_per_mwh": 8.0, "haircut": 0.85}, {"adder": 8.0, "haircut": 0.85}),
])
def test_flat_cost_recovery_matches_batchspec(kw_spec, kw_ours):
    assert ours(**kw_ours) == pytest.approx(spec(**kw_spec).cost_recovery_ppa(), rel=1e-9)


def test_known_reference_prices():
    assert ours() == pytest.approx(181.7, abs=0.1)
    assert ours(itc=0.30) == pytest.approx(144.8, abs=0.1)
    assert ours(contract_years=30, tail_price=0.0) == pytest.approx(161.6, abs=0.1)


def test_building_blocks_give_zero_npv_at_the_break_even_price():
    price = ours()
    t, ct, lt = 2033, 5, 30
    start, end = ec.plant_fixed_cash(ec.plant_fixed_components(t, construction_years=ct, profile="level", lifetime=lt, nameplate_mw=77.0,
                                                               fom_usd_per_kw_yr=FOM, upgrade_usd_per_kw=0.0, grant_usd_per_kw=0.0))
    fixed = ec.pv_of(start, end, order_year=t, wacc=0.07, base_year=2030, base_wacc=0.07)
    energy = ec.sum_components(ec.energy_cash_components(t, construction_years=ct, lifetime=lt, delivery=t + ct, arrival=t + ct,
                                                         contract_years=20, wtp=lambda y: price, tail=lambda y: 44.0, var_cost=VC,
                                                         adder=0.0, haircut=1.0, ptc=lambda y: 0.0, standby_per_mw_yr=0.0))
    rev = ec.pv_of({}, energy, order_year=t, wacc=0.07, base_year=2030, base_wacc=0.07) * 0.93 * 77.0
    capex = ec.capex_pv_factor(t, construction_years=ct, profile="level", wacc=0.07, itc=0.0, base_year=2030, base_wacc=0.07) * CAPEX * 77_000.0
    assert rev + fixed - capex == pytest.approx(0.0, abs=1e-3 * capex)


def test_delivery_year():
    assert ec.delivery_year(2033, 5, 4.0) == 2038
    assert ec.delivery_year(2033, 5, 6.2) == 2040


@pytest.mark.parametrize("delivery,cyclic,open_", [
    (2038, None, None), (2039, "green", "green"), (2041, "green", "green"), (2042, None, None), (2055, None, None),
    (2056, "recontract", "recontract"), (2057, "recontract", "recontract"), (2058, None, "recontract"), (2071, None, "recontract"),
    (2072, "recontract", "recontract"), (2073, "recontract", "recontract"), (2074, None, "recontract"),
])
def test_window_class(delivery, cyclic, open_):
    # arrival 2040, e = g = 1, L = 15: re-tender points R_1 = 2056, R_2 = 2072, each open for g = 1 more year when cyclic
    assert ec.window_class(2040, delivery, early=1, wait=1, lock=15, recontract="cyclic") == cyclic
    assert ec.window_class(2040, delivery, early=1, wait=1, lock=15, recontract="open") == open_


@pytest.mark.parametrize("delivery,cyclic,open_", [
    (2038, None, None), (2039, "green", "green"), (2040, "green", "green"), (2041, None, None), (2054, None, None),
    (2055, "recontract", "recontract"), (2056, None, "recontract"), (2069, None, "recontract"), (2070, "recontract", "recontract"),
    (2071, None, "recontract"),
])
def test_window_class_without_a_wait(delivery, cyclic, open_):
    # arrival 2040, e = 1, g = 0, L = 15: green 2039-2040; re-tender points R_1 = 2055, R_2 = 2070, each a single year when cyclic
    assert ec.window_class(2040, delivery, early=1, wait=0, lock=15, recontract="cyclic") == cyclic
    assert ec.window_class(2040, delivery, early=1, wait=0, lock=15, recontract="open") == open_


def test_window_class_without_a_lock_makes_cyclic_open():
    # g = 1, L = 0: the re-tender cycle is g + L = 1 year long and each point stays open for g = 1 more year, so every year
    # from R_1 = a + 1 on is a recontract year under either rule (a + 1 itself is still green)
    for d in range(2030, 2101):
        cyclic = ec.window_class(2040, d, early=1, wait=1, lock=0, recontract="cyclic")
        assert cyclic == ec.window_class(2040, d, early=1, wait=1, lock=0, recontract="open"), d
        assert cyclic == (None if d < 2039 else "green" if d <= 2041 else "recontract"), d


@pytest.mark.parametrize("delivery,cyclic,open_", [
    (2041, "green", "green"), (2042, None, None), (2100, None, None), (2139, None, None), (2140, "recontract", "recontract"),
    (2141, "recontract", "recontract"), (2142, None, "recontract"), (2239, None, "recontract"), (2240, "recontract", "recontract"),
])
def test_window_class_lock_99_is_permanent_within_any_horizon(delivery, cyclic, open_):
    # arrival 2040, g = 1, L = 99 (the OAT's permanent lock): R_1 = 2140, R_2 = 2240
    assert ec.window_class(2040, delivery, early=1, wait=1, lock=99, recontract="cyclic") == cyclic
    assert ec.window_class(2040, delivery, early=1, wait=1, lock=99, recontract="open") == open_


@pytest.mark.parametrize("delivery,cyclic,open_", [
    (2038, None, None), (2039, "green", "green"), (2041, "green", "green"), (2043, "green", "green"), (2044, None, None),
    (2055, None, None), (2056, "recontract", "recontract"), (2059, "recontract", "recontract"), (2060, None, "recontract"),
    (2071, None, "recontract"), (2072, "recontract", "recontract"), (2075, "recontract", "recontract"), (2076, None, "recontract"),
])
def test_window_class_extended_windows_keep_their_opening_years(delivery, cyclic, open_):
    # arrival 2040, e = g = 1, L = 15, x = 2: every window closes x years later (green to a + g + x = 2043, recontract to
    # R_k + g + x) while the re-tender points stay R_1 = 2056, R_2 = 2072 (cycle g + L = 16)
    assert ec.window_class(2040, delivery, early=1, wait=1, lock=15, recontract="cyclic", extend=2) == cyclic
    assert ec.window_class(2040, delivery, early=1, wait=1, lock=15, recontract="open", extend=2) == open_


def test_window_class_without_an_extension_is_the_default():
    for d in range(2030, 2101):
        for rule in ("cyclic", "open"):
            assert ec.window_class(2040, d, early=1, wait=1, lock=15, recontract=rule, extend=0) == \
                ec.window_class(2040, d, early=1, wait=1, lock=15, recontract=rule), (d, rule)


@pytest.mark.parametrize("recontract", ["rolling", "Cyclic", "", None])
def test_window_class_rejects_an_unknown_recontract_rule(recontract):
    with pytest.raises(ValueError, match="recontract"):          # even for a green-window delivery year
        ec.window_class(2040, 2040, early=1, wait=1, lock=15, recontract=recontract)


def test_private_wire_contract_idles_before_arrival():
    comp = ec.energy_cash_components(2030, construction_years=5, lifetime=30, delivery=2035, arrival=2036, contract_years=20,
                                     wtp=lambda y: 100.0, tail=lambda y: 40.0, var_cost=10.0, adder=0.0, haircut=1.0,
                                     ptc=lambda y: 5.0, standby_per_mw_yr=0.0, pre_arrival_sales=False)
    assert all(2035 not in comp[k] for k in (*ec.REVENUE_PARTS, "variable", "ptc")) and not comp["revenue_pre"]
    assert comp["revenue_contract"][2036] == pytest.approx(100.0 * 8760)


def test_merchant_components_carry_no_delivery_adder():
    comp = ec.merchant_components(2030, construction_years=5, lifetime=30, delivery=2035, price=lambda y: 50.0, var_cost=14.0,
                                  ptc=lambda y: 3.0 if y < 2045 else 0.0)
    assert comp["merchant"][2035] == pytest.approx(50.0 * 8760) and comp["variable"][2035] == pytest.approx(-14.0 * 8760)
    assert comp["ptc"][2044] == pytest.approx(3.0 * 8760) and 2045 not in comp["ptc"]
    net = ec.sum_components(ec.merchant_components(2030, construction_years=5, lifetime=30, delivery=2035, price=lambda y: 50.0,
                                                   var_cost=14.0, ptc=lambda y: 0.0))
    assert net[2040] == pytest.approx(36.0 * 8760)


def test_contract_waits_for_arrival_and_sells_merchant_before():
    comp = ec.energy_cash_components(2030, construction_years=5, lifetime=30, delivery=2035, arrival=2036, contract_years=20,
                                     wtp=lambda y: 100.0, tail=lambda y: 40.0, var_cost=10.0, adder=0.0, haircut=1.0,
                                     ptc=lambda y: 0.0, standby_per_mw_yr=1000.0)
    assert comp["revenue_pre"] == {2035: pytest.approx(40.0 * 8760)}  # merchant before arrival
    assert comp["variable"][2035] == pytest.approx(-10.0 * 8760)     # at the plant bus: variable cost only
    assert comp["revenue_contract"][2036] == pytest.approx(100.0 * 8760) and comp["standby"][2036] == pytest.approx(-1000.0)
    assert sorted(comp["revenue_contract"]) == list(range(2036, 2056))  # 20 contract years from arrival
    assert comp["revenue_tail"][2056] == pytest.approx(40.0 * 8760) and comp["standby"].get(2056, 0.0) == 0.0
    assert min(comp["revenue_tail"]) == 2056 and max(comp["revenue_tail"]) == 2064   # retirement 2065


@pytest.mark.parametrize("delivery,arrival,pre", [(2035, 2036, True), (2035, 2038, False), (2037, 2035, True)])
def test_revenue_parts_cover_each_selling_year_once(delivery, arrival, pre):
    kw = dict(construction_years=5, lifetime=30, delivery=delivery, arrival=arrival, contract_years=20, wtp=lambda y: 100.0 + 0.37 * y,
              tail=lambda y: 40.0 / 3.0 + 0.11 * y, var_cost=10.0 / 7.0, adder=2.0 / 3.0, haircut=0.85, ptc=lambda y: 3.3 if y < 2042 else 0.0,
              standby_per_mw_yr=1234.5, pre_arrival_sales=pre)
    comp = ec.energy_cash_components(2030, **kw)
    years = [y for k in ec.REVENUE_PARTS for y in comp[k]]
    first = delivery if pre else max(delivery, arrival)          # a private wire sells nothing before the load arrives
    assert sorted(years) == list(range(first, 2065))              # every year from the first sale to retirement, in one part only
    pv = dict(order_year=2030, wacc=0.07, base_year=2030, base_wacc=0.07)
    total = ec.pv_of({}, ec.sum_components(comp), **pv)
    assert total == pytest.approx(sum(ec.pv_of({}, part, **pv) for part in comp.values()), rel=1e-12)


# ---- build_tables: private-wire pools -------------------------------------------------------------------------------------

def _tables_case(years=(2030, 2031, 2032, 2033), **overrides):
    from types import SimpleNamespace

    from smr_dc_learning.commercialization.config import load_config
    years = list(years)
    pol = SimpleNamespace(wacc={y: 0.07 for y in years}, itc={y: 0.0 for y in years}, grant_usd_per_kw={y: 0.0 for y in years},
                          supported={y: False for y in years}, ptc_usd_per_mwh=0.0, ptc_years=10, ptc_eligible=lambda y: False,
                          ptc_value=lambda y: 0.0)
    design = SimpleNamespace(fom_usd_per_kwe_yr=150.0, vom_usd_per_mwh=3.0, fuel_usd_per_mwh=11.0)
    seg = lambda sid, region, arrival: dict(segment_id=sid, region=region, buyer_class="other", price_bin=80.0,  # noqa: E731
                                            arrival_year=arrival, kind="announced", volume_mw=600.0, wholesale_usd_per_mwh=45.0,
                                            price_level_usd_per_mwh=80.0)
    segs = pd.DataFrame([seg("S1", "R", 2038), seg("S2", "R", 2037), seg("S3", "Q", 2036)])
    wtp = pd.DataFrame([dict(segment_id=s, year=y, wtp_green=90.0, wtp_full=80.0, tail_price=40.0)
                        for s in ("S1", "S2", "S3") for y in range(2030, 2071)])
    regions = pd.DataFrame([dict(region="R", lead_grid=4.0), dict(region="Q", lead_grid=4.0)])
    pools = pd.DataFrame([dict(pool_id="R#1", mode="colo:R#1", region="R", n_clusters=1, n_sites=1, earliest_order_year=2032, lead_years=6.0,
                               max_plants=2, colo_mw=300.0, cap_mw=300.0),
                          dict(pool_id="R#2", mode="colo:R#2", region="R", n_clusters=1, n_sites=1, earliest_order_year=2031, lead_years=2.0,
                               max_plants=1, colo_mw=300.0, cap_mw=300.0),
                          dict(pool_id="R#3", mode="colo:R#3", region="R", n_clusters=1, n_sites=1, earliest_order_year=2030, lead_years=2.0,
                               max_plants=1, colo_mw=50.0, cap_mw=0.0)])
    cells = pd.DataFrame([dict(segment_id="S1", mode="colo:R#1", cap_mw=300.0), dict(segment_id="S2", mode="colo:R#2", cap_mw=300.0)])
    return load_config(overrides=overrides or None), years, pol, design, segs, wtp, regions, pools, cells, {2022: 118.023, 2024: 125.428}


def test_build_tables_gives_each_pool_its_own_rows():
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = _tables_case()
    plants, contracts, _ = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    assert set(plants["mode"]) == {"grid", "colo:R#1", "colo:R#2"}                 # R#3 has no cell: no rows; Q has no pool
    p = plants.set_index(["region", "mode"]).sort_index()
    assert sorted(p.loc[("R", "colo:R#1")].year) == [2032, 2033] and sorted(p.loc[("R", "colo:R#2")].year) == [2031, 2032, 2033]
    assert sorted(p.loc[("R", "grid")].year) == years and sorted(p.loc[("Q", "grid")].year) == years
    assert (p.loc[("R", "colo:R#1")].delivery_year == p.loc[("R", "colo:R#1")].year + 6).all()   # pool lead 6 > construction 5
    assert (p.loc[("R", "colo:R#2")].delivery_year == p.loc[("R", "colo:R#2")].year + 5).all()
    assert (p.loc[("R", "colo:R#1")].lead_years == 6.0).all() and (p.loc[("R", "colo:R#2")].merchant_pv_usd_per_mw == 0.0).all()
    colo = contracts[contracts["mode"] != "grid"]
    assert set(zip(colo.segment_id, colo["mode"], strict=True)) == {("S1", "colo:R#1"), ("S2", "colo:R#2")}   # only (segment, pool) pairs with a cell
    assert sorted(colo[colo["mode"] == "colo:R#1"].year) == [2032, 2033] and sorted(colo[colo["mode"] == "colo:R#2"].year) == [2031, 2032, 2033]
    assert (colo.window == "green").all()                      # S1 arrives 2038: the 2032 order of R#1 delivers in 2038 (lead 6)
    assert (colo.haircut == float(cfg["delivery"]["colo"]["haircut"])).all()
    # a pool plant is priced on the private-wire basis: upgrade 150 USD/kW of the colo mode instead of 300 (fixed_pv_usd is a cost)
    st = ec.Settings.from_cfg(cfg, design, pi)
    fixed = {m: -ec.pv_of(*ec.plant_fixed_cash(ec.plant_fixed_components_for(2033, m, st, pol)), order_year=2033, wacc=0.07,
                          base_year=2030, base_wacc=0.07) for m in ("grid", "colo")}
    assert fixed["colo"] < fixed["grid"]
    assert p.loc[("R", "colo:R#1")].set_index("year").fixed_pv_usd[2033] == pytest.approx(fixed["colo"], rel=1e-12)
    assert p.loc[("R", "grid")].set_index("year").fixed_pv_usd[2033] == pytest.approx(fixed["grid"], rel=1e-12)
    # the pool's lead sets its contracts' delivery year: the 2032 order of R#1 serves S1 from 2038 at adder 2 (variable 14 + 2),
    # 20 contract years at wtp_green 90 with standby, then the tail price 40 until retirement in 2067
    row = contracts[(contracts["mode"] == "colo:R#1") & (contracts.year == 2032)].iloc[0]
    years_on = range(2038, 2067)
    net = [((90.0 if y < 2058 else 40.0) - 16.0) * 8760.0 - (st.standby_per_mw_yr if y < 2058 else 0.0) for y in years_on]
    pv = sum(v * 1.07 ** -(y - 2032 + 1) * 1.07 ** -2 for v, y in zip(net, years_on, strict=True))
    assert row.delivery_year == 2038 and row.coef_pv_usd_per_mw == pytest.approx(pv, rel=1e-9)


def test_build_tables_grid_rows_do_not_depend_on_the_pools():
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = _tables_case()
    # an empty pool table means no private wire anywhere
    none_p, none_c, none_capex = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools.iloc[:0], cells=cells.iloc[:0])
    new_p, new_c, new_capex = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    assert set(none_p["mode"]) == {"grid"} and set(none_c["mode"]) == {"grid"}
    grid = lambda df: df[df["mode"] == "grid"].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(none_p, grid(new_p), check_exact=True)             # bit for bit
    pd.testing.assert_frame_equal(none_c, grid(new_c), check_exact=True)
    assert none_capex == new_capex
    no_cells = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells.iloc[:0])
    assert set(no_cells[0]["mode"]) == {"grid"} and set(no_cells[1]["mode"]) == {"grid"}      # pools without cells contract nothing


def test_private_wire_bypass_value_prices_its_contract_years_only():
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = _tables_case()
    _, base, _ = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    cfg_b = _tables_case(delivery={"colo": {"bypass_value_usd_per_mwh": 10.0}})[0]
    _, bypass, _ = ec.build_tables(segs, wtp, regions, cfg_b, pol, design, years, pi, pools=pools, cells=cells)
    grid = base["mode"] == "grid"
    pd.testing.assert_frame_equal(base[grid], bypass[grid], check_exact=True)    # grid contracts do not move
    # the 2032 order of R#1 serves S1 (arrival 2038) for 20 contract years from 2038: each earns 10 USD/MWh more
    row = lambda df: df[(df["mode"] == "colo:R#1") & (df.year == 2032)].iloc[0]  # noqa: E731
    gain = sum(10.0 * 8760.0 * 1.07 ** -(y - 2032 + 1) * 1.07 ** -2 for y in range(2038, 2058))
    assert row(bypass).coef_pv_usd_per_mw - row(base).coef_pv_usd_per_mw == pytest.approx(gain, rel=1e-9)
    # the cash components (the ledger's source) carry it in the contract years only, never in the tail years
    st, st_b = ec.Settings.from_cfg(cfg, design, pi), ec.Settings.from_cfg(cfg_b, design, pi)
    fns = ec.series_lookup(wtp)["S1"]
    a = ec.contract_components_for(2032, 2038, 2038, "green", "colo:R#1", st, pol, fns)
    b = ec.contract_components_for(2032, 2038, 2038, "green", "colo:R#1", st_b, pol, fns)
    assert all(b["revenue_contract"][y] - a["revenue_contract"][y] == pytest.approx(10.0 * 8760.0) for y in range(2038, 2058))
    assert b["revenue_tail"] == a["revenue_tail"] and b["revenue_pre"] == a["revenue_pre"] == {}
    g = ec.contract_components_for(2032, 2037, 2038, "green", "grid", st_b, pol, fns)
    assert g == ec.contract_components_for(2032, 2037, 2038, "green", "grid", st, pol, fns)   # not on the grid


def test_cyclic_recontract_rows_are_open_rows_inside_a_re_tender_window():
    case = _tables_case(years=range(2030, 2061))
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = case
    _, cyc, _ = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    cfg_open = _tables_case(wtp={"window": {"recontract": "open"}})[0]
    _, opn, _ = ec.build_tables(segs, wtp, regions, cfg_open, pol, design, years, pi, pools=pools, cells=cells)
    both = cyc.merge(opn, on=["segment_id", "mode", "year"], how="left", suffixes=("", "_open"))
    assert both.window_open.notna().all() and (both.window == both.window_open).all()
    assert (both.coef_pv_usd_per_mw == both.coef_pv_usd_per_mw_open).all()             # a subset, priced the same
    r = cyc[cyc.window == "recontract"]
    g, lock = int(cfg["wtp"]["window"]["wait_years"]), int(cfg["wtp"]["window"]["lock_years"])
    k = (r.delivery_year - r.arrival_year) // (g + lock)                              # d in [R_k, R_k + g], R_k = a + k (g + L)
    assert len(r) and (k >= 1).all() and (r.delivery_year - r.arrival_year - k * (g + lock) <= g).all()
    assert len(r) < (opn.window == "recontract").sum()
    # complete: the open table's rows that window_class keeps under the cyclic rule are exactly the cyclic table
    w = cfg["wtp"]["window"]
    cls = [ec.window_class(int(a), int(d), early=w["early_years"], wait=w["wait_years"], lock=w["lock_years"], recontract="cyclic")
           for a, d in zip(opn.arrival_year, opn.delivery_year, strict=True)]
    kept = opn[[c is not None for c in cls]].reset_index(drop=True)
    assert list(kept.window) == [c for c in cls if c is not None]
    pd.testing.assert_frame_equal(kept, cyc.reset_index(drop=True), check_exact=True)


def test_extended_windows_add_rows_only_after_each_window_close():
    case = _tables_case(years=range(2030, 2061))
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = case
    _, base, _ = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    cfg_x = _tables_case(wtp={"window": {"extend_years": 2}})[0]
    _, ext, _ = ec.build_tables(segs, wtp, regions, cfg_x, pol, design, years, pi, pools=pools, cells=cells)
    key = ["segment_id", "mode", "year"]
    both = base.merge(ext, on=key, how="left", suffixes=("", "_x"))
    assert both.window_x.notna().all() and (both.window == both.window_x).all()          # every base row is kept, priced the same
    assert (both.coef_pv_usd_per_mw == both.coef_pv_usd_per_mw_x).all()
    extra = ext.merge(base[key], on=key, how="left", indicator=True)
    extra = extra[extra._merge == "left_only"]
    w = cfg["wtp"]["window"]
    g, lock = int(w["wait_years"]), int(w["lock_years"])
    green = extra[extra.window == "green"]
    assert len(green) and ((green.delivery_year - green.arrival_year).between(g + 1, g + 2)).all()
    rec = extra[extra.window == "recontract"]
    assert ((rec.delivery_year - rec.arrival_year - g - lock) % (g + lock)).between(g + 1, g + 2).all()


def test_private_wire_plant_rows_need_a_contract_row():
    # to 2036: the later pool orders deliver after their segment's green window (R#1: 2034 -> 2040 > 2039; R#2: 2034 -> 2039 >
    # 2038) and before any recontract window, so they could only idle and get no plant row; grid rows exist in every year
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = _tables_case(years=range(2030, 2037))
    plants, contracts, _ = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    p = plants.set_index(["region", "mode"]).sort_index()
    assert sorted(p.loc[("R", "colo:R#1")].year) == [2032, 2033] and sorted(p.loc[("R", "colo:R#2")].year) == [2031, 2032, 2033]
    assert sorted(p.loc[("R", "grid")].year) == years and sorted(p.loc[("Q", "grid")].year) == years
    colo = plants[plants["mode"] != "grid"]
    signed = set(zip(contracts.region, contracts["mode"], contracts.year, strict=True))
    assert all(k in signed for k in zip(colo.region, colo["mode"], colo.year, strict=True))


def test_a_pool_of_a_region_without_sites_gets_its_own_rows():
    cfg, years, pol, design, segs, wtp, regions, pools, cells, pi = _tables_case()
    # pool Z#1 serves segment S4 of region Z, which has no usable site of its own (not in the supply table): Z gets pool
    # rows (counted against Z's own plant slots in the MILP) but no grid rows
    segs = pd.concat([segs, segs[segs.segment_id == "S1"].assign(segment_id="S4", region="Z")], ignore_index=True)
    wtp = pd.concat([wtp, wtp[wtp.segment_id == "S1"].assign(segment_id="S4")], ignore_index=True)
    pools = pd.concat([pools, pd.DataFrame([dict(pool_id="Z#1", mode="colo:Z#1", region="Z", n_clusters=1, n_sites=1,
                                                 earliest_order_year=2032, lead_years=2.0, max_plants=4, colo_mw=200.0,
                                                 cap_mw=200.0)])], ignore_index=True)
    cells = pd.concat([cells, pd.DataFrame([dict(segment_id="S4", mode="colo:Z#1", cap_mw=200.0)])], ignore_index=True)
    plants, contracts, _ = ec.build_tables(segs, wtp, regions, cfg, pol, design, years, pi, pools=pools, cells=cells)
    assert list(plants.columns) == [*PLANT_COLUMNS, "lead_years"] and list(plants.region.unique()) == ["R", "Q", "Z"]
    z = plants[plants.region == "Z"]
    assert set(z["mode"]) == {"colo:Z#1"} and sorted(z.year) == [2032, 2033]            # S4 arrives 2038: 2033 + 5 = 2038
    assert set(contracts[contracts.region == "Z"]["mode"]) == {"colo:Z#1"}

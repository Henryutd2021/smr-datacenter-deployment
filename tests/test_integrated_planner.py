"""Annual national planning: module orders, manufacturing ceilings and fuel supply."""
import pytest

from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import ledgers as lg
from tests.test_integrated_model import ROOT, build, coordinator, tiny_cfg, tiny_tables

pytest.importorskip("gurobipy")


def _two_module_tables():
    tables = tiny_tables(outside_price=200.0, demand_mw=2 * 77 * 0.93)
    tables["sites"] = tables["sites"][tables["sites"].site_id == "s_good"].copy()
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 2}'
    tables["edges"] = tables["edges"][tables["edges"].site_id == "s_good"].copy()
    return tables


def _two_modules_over_two_years(**model):
    """Two fully used 77 MWe modules wanted, at most one new module order each year."""
    cfg = tiny_cfg(decision_years=2, lookahead_years=8, manufacturing_limits={"ipwr77": 1}, manufacturing_growth=0.0, **model)
    return cfg, _two_module_tables()


def test_supply_paths_interpolate_and_hold():
    path = ls.interpolate_path({2030: 100, 2040: 300}, range(2028, 2046))
    assert path[2028] == 100 and path[2030] == 100 and path[2035] == 200 and path[2040] == 300 and path[2045] == 300
    caps = ls.manufacturing_caps(["ipwr77"], 2030, 0.2, range(2030, 2036), paths={"ipwr77": {2030: 2, 2034: 6}})
    assert [caps["ipwr77"][y] for y in range(2030, 2036)] == [2, 3, 4, 5, 6, 6]
    fuel = ls.fuel_supply_paths({"enabled": True, "classes": {"leu": {"supply_path_thm_per_yr": {2030: 10, 2032: 30}}}}, range(2030, 2034), multiplier=2.0)
    assert fuel == {"leu": {2030: 20.0, 2031: 40.0, 2032: 60.0, 2033: 60.0}}
    assert ls.fuel_supply_paths({"enabled": False, "classes": {}}, range(2030, 2031)) == {}
    with pytest.raises(ValueError):
        ls.fuel_supply_paths({"enabled": True, "classes": {"mox": {"supply_path_thm_per_yr": {2030: 1}}}}, range(2030, 2031))


def test_lookahead_order_is_not_committed_before_its_execution_year():
    cfg, tables = _two_modules_over_two_years()
    cfg["model"]["decision_years"] = 1
    data, state = build(cfg, tables)
    rec = coordinator(data, state).run()
    assert [c.order_year for c in rec.commitments] == [2030]
    assert len(rec.solves) == 1 and len(rec.learning) == 1
    assert rec.learning[0]["batch_start"] == rec.learning[0]["batch_end"] == 2030
    assert state.ordered["ipwr77"] == 1
    led = lg.build_ledgers(rec, data, "annual")
    assert led["objective_audit"].residual_usd.abs().max() < 1.0
    assert set(led["manufacturer_orderbook"].year) == {2030}


def test_annual_batches_let_the_second_order_learn_from_the_first():
    cfg, tables = _two_modules_over_two_years()
    data, state = build(cfg, tables)
    rec = coordinator(data, state).run()
    orders = sorted(c.order_year for c in rec.commitments)
    assert orders == [2030, 2031]
    assert len(rec.solves) == 2 and [r["year"] for r in rec.learning] == [2030, 2031]
    capex = {c.order_year: c.capex_factory_usd_per_kwe for c in rec.commitments}
    assert capex[2031] < capex[2030]                                             # order clock advanced between batches


def test_national_manufacturing_ceiling_limits_mwe_per_year():
    cfg = tiny_cfg(decision_years=2, lookahead_years=8, national_manufacturing_cap_mwe_per_yr={2030: 77, 2040: 77})
    data, state = build(cfg, _two_module_tables())
    rec = coordinator(data, state).run()
    assert sorted(c.order_year for c in rec.commitments) == [2030, 2031]
    ob = lg.build_ledgers(rec, data, "cap")["manufacturer_orderbook"]
    assert (ob.national_cap_mwe == 77).all() and (ob.national_ordered_mwe <= 77 + 1e-9).all()


def test_fuel_supply_caps_first_cores_and_reloads():
    fuel = {"enabled": True, "classes": {"leu": {"supply_path_thm_per_yr": {2030: 11, 2040: 11}}}}
    cfg = tiny_cfg(decision_years=2, lookahead_years=8, fuel_supply=fuel)
    data, state = build(cfg, _two_module_tables())
    d = data.params.designs["ipwr77"]
    assert d.fuel_class == "leu" and d.cap_mwe * d.first_core_thm_per_mwe == pytest.approx(9.24)
    rec = coordinator(data, state).run()
    cods = sorted(c.cod_year for c in rec.commitments)
    assert cods == [2035, 2036]                         # two 9.24 tHM first cores exceed one year's supply
    led = lg.build_ledgers(rec, data, "fuel")
    f = led["fuel_ledger"].set_index("year")
    assert f.loc[2035, "first_core_thm"] == pytest.approx(9.24)
    assert f.loc[2036, "demand_thm"] == pytest.approx(9.24 + 77 * 0.022)
    assert (f.demand_thm <= f.supply_thm + 1e-9).all() and f.loc[2036, "binding"]
    # Without the fuel constraint both modules can be ordered together in 2030.
    cfg2 = tiny_cfg(decision_years=2, lookahead_years=8, fuel_supply={"enabled": False})
    data2, state2 = build(cfg2, _two_module_tables())
    rec2 = coordinator(data2, state2).run()
    assert sorted(c.order_year for c in rec2.commitments) == [2030, 2030]
    assert lg.build_ledgers(rec2, data2, "nofuel")["fuel_ledger"].empty


def test_planner_variants_are_configuration_not_cases():
    cfg = tiny_cfg()
    data, state = build(cfg, tiny_tables(outside_price=200.0), "no_smr")
    planner = coordinator(data, state)
    assert planner.mode == "no_smr" and not planner.smr_allowed and not planner.participation
    assert not planner.run().commitments
    data, state = build(cfg, tiny_tables(outside_price=200.0), "technical")
    planner = coordinator(data, state)
    assert planner.mode == "central" and planner.smr_allowed and not planner.participation
    data, state = build(cfg, tiny_tables(outside_price=200.0), "central")
    assert coordinator(data, state).participation


def test_default_configuration_carries_the_supply_chain_paths():
    from smr_dc_learning.integrated import demand
    from smr_dc_learning.integrated import params as P
    from smr_dc_learning.integrated import policy as pol
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    p = P.build_params(ROOT, cfg, pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")["P0_48e"],
                       migration_cases=P.load_yaml(ROOT / "config/integrated/migration_cases.yaml"))
    assert p.batch_years == 1 and p.smr_allowed and p.participation_enabled
    assert set(p.designs) == {"ipwr77"} and p.designs["ipwr77"].cap_mwe == 77
    assert set(p.fuel_supply) == {"leu"} and p.fuel_supply["leu"][2031] > p.fuel_supply["leu"][2030]
    assert p.national_cap_mwe[2031] > p.national_cap_mwe[2030]
    assert all(v.fuel_class == "leu" for v in p.designs.values())
    assert "haleu_cross_cap_modules" not in p.cfg and "mode" not in p.cfg and "design_sensitivity" not in p.cfg

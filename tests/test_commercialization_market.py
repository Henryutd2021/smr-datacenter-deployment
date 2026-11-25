from dataclasses import replace

import pandas as pd
import pytest

gp = pytest.importorskip("gurobipy")
from smr_dc_learning.integrated.solver import gurobi_available  # noqa: E402

pytestmark = pytest.mark.skipif(not gurobi_available(), reason="Gurobi unavailable")

from smr_dc_learning.commercialization import market, model  # noqa: E402
from smr_dc_learning.commercialization.market import solve_market  # noqa: E402
from tests.test_commercialization_model import tie_toy, toy  # noqa: E402


def test_market_does_not_build_the_loss_leader():
    sol = solve_market(toy(), scale=1.0)
    assert sol.lens == "market" and sol.status == "optimal"
    assert sol.plants.empty and sol.objective_usd == pytest.approx(0.0)


def test_market_builds_when_each_year_pays():
    sol = solve_market(toy(g=(0.0, 8.0, 14.0)), scale=1.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0}
    assert sol.objective_usd == pytest.approx(6.0)
    assert sol.meta["statuses"] == {2030: "optimal", 2031: "optimal"} and sol.meta["first_entry_year"] == 2030
    assert sol.bound_usd is None and sol.mip_gap is None                 # bounds and gaps belong to single years
    assert sol.meta["ledger_npv_usd"] == pytest.approx(6.0)
    ys = sol.meta["year_solves"]                                         # a year solve prices only its own year
    assert ys[2031]["cohort_npv_usd"] == pytest.approx(4.0) and ys[2031]["objective_usd"] == pytest.approx(4.0)
    assert ys[2031]["bound_usd"] == pytest.approx(4.0) and ys[2031]["abs_gap_usd"] == pytest.approx(0.0, abs=1e-6)
    assert ys[2030]["status"] == "optimal" and ys[2030]["tie_break_status"] == "optimal"   # the accepted plant's contracts


def test_sequential_entry_stops_the_cross_subsidy():
    # the first plant alone loses 2 (10 - 12); a two-plant cohort earns 2 (20 - 18) only because plant 2 pays for plant 1
    d = toy(cap={2030: 2.0, 2031: 2.0})
    seq = solve_market(d, scale=1.0)
    assert seq.meta["entry_rule"] == "sequential" and seq.plants.empty and seq.objective_usd == pytest.approx(0.0)
    batch = solve_market(d, scale=1.0, entry_rule="batch")
    assert batch.plants.set_index("year").n_plants.to_dict() == {2030: 2.0} and batch.objective_usd == pytest.approx(2.0)
    with pytest.raises(ValueError, match="entry rule"):
        solve_market(d, scale=1.0, entry_rule="average")


def test_sequential_entry_admits_plants_that_pay_their_own_increment():
    d = toy(g=(0.0, 8.0, 14.0, 18.0), volume=3.0, cap={2030: 3.0, 2031: 1.0})    # increments 8, 6, 4 against 10 each
    sol = solve_market(d, scale=1.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 3.0} and sol.objective_usd == pytest.approx(12.0)
    assert sol.meta["year_solves"][2030]["n_solves"] == 4                     # three entries and the contract tie-break


def test_sequential_entry_keeps_the_plants_already_accepted():
    # one 2 MW segment: a grid plant signs it all at haircut 2 (11 - 10 = 1); two private wires sign 1 MW each at 9. Both
    # private wires together earn 2 (18 - 16), but next to the accepted grid plant a second plant loses (5.5 + 9 - 16)
    d = toy(g=(0.0, 10.0, 16.0), years=(2030,), cap={2030: 2.0})
    rows = (("grid", 5.5, 2.0), ("colo:p1", 9.0, 1.0), ("colo:p2", 9.0, 1.0))
    d = replace(d, plants=pd.concat([d.plants.assign(mode=md) for md, _, _ in rows], ignore_index=True),
                contracts=pd.concat([d.contracts.assign(mode=md, coef_pv_usd_per_mw=c, haircut=h) for md, c, h in rows], ignore_index=True),
                colo_cells=pd.DataFrame([dict(segment_id="S", mode=md, cap_mw=1.0) for md, _, _ in rows[1:]]))
    seq = solve_market(d, scale=1.0)
    assert seq.plants.set_index("mode").n_plants.to_dict() == {"grid": 1.0} and seq.objective_usd == pytest.approx(1.0)
    batch = solve_market(d, scale=1.0, entry_rule="batch")
    assert batch.plants.set_index("mode").n_plants.to_dict() == {"colo:p1": 1.0, "colo:p2": 1.0}
    assert batch.objective_usd == pytest.approx(2.0)


def test_first_entry_only_stops_after_the_first_entry_year():
    d = toy(g=(0.0, 8.0, 14.0, 19.0), years=(2030, 2031, 2032), volume=3.0, cap={2030: 0.0, 2031: 1.0, 2032: 1.0})
    full, first = solve_market(d, scale=1.0), solve_market(d, scale=1.0, first_entry_only=True)
    assert full.plants.set_index("year").n_plants.to_dict() == {2031: 1.0, 2032: 1.0}
    assert full.meta["first_entry_year"] == first.meta["first_entry_year"] == 2031
    assert list(first.meta["statuses"]) == [2030, 2031] and first.plants.set_index("year").n_plants.to_dict() == {2031: 1.0}
    none = solve_market(toy(), scale=1.0, first_entry_only=True)
    assert none.meta["first_entry_year"] is None and list(none.meta["statuses"]) == [2030, 2031]


def test_market_keeps_the_history_when_a_year_fails(monkeypatch):
    real = market.solve_platform

    def flaky(sub, **kw):
        return model._empty("platform", "interrupted", 0.0) if sub.years[-1] == 2032 else real(sub, **kw)
    monkeypatch.setattr(market, "solve_platform", flaky)
    sol = solve_market(toy(g=(0.0, 8.0, 14.0, 19.0), years=(2030, 2031, 2032), volume=3.0), scale=1.0)
    assert sol.lens == "market" and sol.status == "interrupted" and sol.meta["failed_year"] == 2032
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0} and sol.objective_usd == pytest.approx(6.0)
    assert sol.meta["statuses"] == {2030: "optimal", 2031: "optimal", 2032: "interrupted"}
    monkeypatch.undo()
    first = solve_market(toy(), scale=1.0, time_limit=0.0)               # nothing succeeded: the failed solve is returned
    assert first.status == "time_limit" and first.objective_usd is None and first.meta["failed_year"] == 2030


def test_sequential_entry_flags_a_year_whose_decision_rests_on_a_stopped_solve(monkeypatch):
    real = market.solve_platform

    def stopped_at_two(sub, **kw):
        sol = real(sub, **kw)
        if sub.years[-1] == 2030 and sub.manufacturing_cap_modules[2030] == 2.0:
            sol.status = "time_limit"                                # the two-plant solve of 2030 hit the time limit
        return sol
    monkeypatch.setattr(market, "solve_platform", stopped_at_two)
    sol = solve_market(toy(g=(0.0, 8.0, 14.0, 18.0), volume=3.0, cap={2030: 3.0, 2031: 1.0}), scale=1.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 3.0}         # the decisions themselves are unchanged
    assert sol.meta["statuses"] == {2030: "time_limit", 2031: "optimal"} and sol.status == "time_limit"


def test_a_failed_sequential_tie_break_keeps_its_status(monkeypatch):
    real = market.solve_platform

    def tie_fails(sub, **kw):                                        # the tie-break solve fails, the entry solves do not
        return model._empty("platform", "infeasible", 0.0) if kw.get("tie_break_year") is not None else real(sub, **kw)
    monkeypatch.setattr(market, "solve_platform", tie_fails)
    sol = solve_market(toy(g=(0.0, 8.0, 14.0)), scale=1.0)
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(6.0)   # the entry solves' plans are kept
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0}
    assert {t: r["tie_break_status"] for t, r in sol.meta["year_solves"].items()} == {2030: "infeasible", 2031: "infeasible"}


@pytest.mark.parametrize("rule", ["sequential", "batch"])
def test_a_stopped_year_sets_the_market_status(monkeypatch, rule):
    real = market.solve_platform

    def stopped_2030(sub, **kw):
        sol = real(sub, **kw)
        if sub.years[-1] == 2030:
            sol.status = "time_limit"
        return sol
    monkeypatch.setattr(market, "solve_platform", stopped_2030)
    sol = solve_market(toy(g=(0.0, 8.0, 14.0)), scale=1.0, entry_rule=rule)
    assert sol.status == "time_limit" and sol.meta["year_solves"][2031]["status"] == "optimal" and "failed_year" not in sol.meta


@pytest.mark.parametrize("rule", ["sequential", "batch"])
def test_market_runs_through_years_without_contract_rows(rule):
    sol = solve_market(toy(g=(0.0, 8.0, 14.0), contract_years=(2030,)), scale=1.0, entry_rule=rule)
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0}
    d = toy(g=(0.0, 8.0, 14.0, 19.0), years=(2030, 2031, 2032), volume=3.0, contract_years=(2030, 2032))
    sol = solve_market(d, scale=1.0, entry_rule=rule)
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(6.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2032: 1.0}


def test_market_year_solves_price_their_own_year_at_a_tight_gap(monkeypatch):
    real, calls = market.solve_platform, []

    def spy(sub, **kw):
        calls.append((sub.years[-1], kw))
        return real(sub, **kw)
    monkeypatch.setattr(market, "solve_platform", spy)
    d = toy(g=(0.0, 8.0, 14.0, 18.0), volume=3.0, cap={2030: 3.0, 2031: 1.0})
    sol = solve_market(d, scale=1.0, mip_gap=1e-3)                    # a looser global gap is not used for year solves
    assert len(calls) == sol.meta["solves"] and sol.meta["market_mip_gap"] == 1e-6
    for t, kw in calls:
        assert kw["objective_from_year"] == t and kw["mip_gap"] == 1e-6
    assert [t for t, kw in calls if "tie_break_year" in kw] == [2030]     # once, after the year's last entry
    for r in sol.meta["year_solves"].values():
        assert r["objective_usd"] == pytest.approx(r["cohort_npv_usd"])
    assert sol.objective_usd == pytest.approx(sol.meta["ledger_npv_usd"]) and sol.objective_usd == pytest.approx(12.0)
    assert solve_market(d, scale=1.0, mip_gap=1e-9).meta["market_mip_gap"] == 1e-9   # a tighter gap is kept


def test_sequential_entry_rejects_a_plant_that_lowers_the_cohort_value():
    # the second plant lowers the 2030 cohort by 1 USD
    d = toy(g=(0.0, 8.0, 19.0), volume=2.0, cap={2030: 2.0, 2031: 0.0}, years=(2030, 2031))   # increments 8, 11 against 10
    sol = solve_market(d, scale=1.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0} and sol.objective_usd == pytest.approx(2.0)


def test_market_ties_go_to_the_earliest_arrival_whatever_the_row_order():
    for order in (("A", "B"), ("B", "A")):
        for rule in ("sequential", "batch"):
            sol = solve_market(tie_toy(order), scale=1.0, entry_rule=rule)
            assert sol.objective_usd == pytest.approx(6.0) and sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0}
            assert sorted(map(tuple, sol.contracts[["segment_id", "year"]].values.tolist())) == [("A", 2030), ("B", 2031)]



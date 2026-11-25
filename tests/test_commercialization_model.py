from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

gp = pytest.importorskip("gurobipy")
from smr_dc_learning.integrated.solver import gurobi_available  # noqa: E402

pytestmark = pytest.mark.skipif(not gurobi_available(), reason="Gurobi unavailable")

from smr_dc_learning.commercialization import criteria, model  # noqa: E402
from smr_dc_learning.commercialization.criteria import evaluate, next_plant_capex_usd, takeoff_year  # noqa: E402
from smr_dc_learning.commercialization.model import (  # noqa: E402
    clip_to_plants,
    solve_platform,
    solve_public_min_support,
    window_starts,
)
from smr_dc_learning.commercialization.schema import CriterionSpec, ModelData, is_colo  # noqa: E402


def toy(coef=10.0, g=(0.0, 12.0, 18.0), years=(2030, 2031), volume=2.0, merchant=0.0, cap=None, slots=10.0,
        sunset=None, line=1.0, consecutive=1, mode="grid", cell=None, contract_years=None):
    """One region, one segment, 1-module plants of output 1; G given on 0, 1, 2, ... modules. A private-wire ``mode`` gets
    one (segment, pool) cell of ``cell`` MW (default: the whole volume)."""
    plants = pd.DataFrame([dict(region="R", mode=mode, year=y, delivery_year=y, fixed_pv_usd=0.0, merchant_pv_usd_per_mw=merchant,
                                project_supported=False) for y in years])
    contracts = pd.DataFrame([dict(segment_id="S", region="R", mode=mode, year=y, delivery_year=y, window="green",
                                   coef_pv_usd_per_mw=coef, haircut=1.0) for y in (contract_years or years)])
    segments = pd.DataFrame([dict(segment_id="S", region="R", buyer_class="other", price_bin=50.0, arrival_year=years[0],
                                  kind="announced", volume_mw=volume, wholesale_usd_per_mwh=40.0)])
    cells = pd.DataFrame([dict(segment_id="S", mode=mode, cap_mw=volume if cell is None else cell)] if is_colo(mode) else [],
                         columns=["segment_id", "mode", "cap_mw"])
    return ModelData(years=list(years), base_year=years[0], modules_per_plant=1, plant_output_mw=1.0, plants=plants,
                     contracts=contracts, segments=segments, colo_cells=cells,
                     region_slots=pd.DataFrame([dict(region="R", year=y, cum_plants=slots) for y in years]),
                     manufacturing_cap_modules={y: (cap or {}).get(y, 1.0) for y in years},
                     capex_pv_factor={y: 1.0 for y in years}, learning_modules=np.arange(len(g), dtype=float),
                     learning_cost_usd=np.array(g, dtype=float), criterion=CriterionSpec(line, consecutive, sunset))


def cutoff_toy(coef=(8.0, 8.0, 9.0, 10.0)):
    """L3 with window starts 2031-2033 and one 1 MW segment that only the first plant (capex 8) can contract; by default
    the earlier the window plant, the less its contract earns."""
    d = toy(g=(0.0, 8.0, 14.0), years=(2030, 2031, 2032, 2033), volume=1.0, sunset=2030)
    d.contracts["coef_pv_usd_per_mw"] = d.contracts.year.map(dict(zip((2030, 2031, 2032, 2033), coef, strict=True)))
    return d


def solve(data, lens="platform", **kw):
    return solve_platform(data, lens=lens, scale=1.0, **kw)


def test_foresight_builds_the_loss_leader():
    sol = solve(toy())
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0}
    coh = sol.cohorts.set_index("year").npv_pv_usd
    assert coh[2030] == pytest.approx(-2.0) and coh[2031] == pytest.approx(4.0)
    assert sol.learning.set_index("year").capex_increment_usd.to_dict() == pytest.approx({2030: 12.0, 2031: 6.0})
    assert sol.learning.set_index("year").cum_modules.to_dict() == {2030: 1.0, 2031: 2.0}
    assert sol.meta["ledger_npv_usd"] == pytest.approx(2.0) and sol.meta["n_vars"] > 0


def test_no_build_without_enough_learning():
    sol = solve(toy(g=(0.0, 12.0, 24.0)))
    assert sol.objective_usd == pytest.approx(0.0) and sol.plants.empty


def test_limited_volume_and_merchant_do_not_pay():
    sol = solve(toy(volume=1.5, merchant=3.0))
    assert sol.objective_usd == pytest.approx(0.0) and sol.plants.empty


def test_manufacturing_cap_moves_orders():
    sol = solve(toy(cap={2030: 0.0, 2031: 2.0}))
    assert sol.plants.set_index("year").n_plants.to_dict() == {2031: 2.0}
    assert sol.objective_usd == pytest.approx(2.0)


def test_regional_slots_bind():
    sol = solve(toy(slots=1.0))
    assert sol.plants.empty


def test_merchant_share_cap_ties_sales_to_contracts():
    free = solve(toy(volume=0.5, merchant=20.0))
    assert free.objective_usd == pytest.approx(22.0) and free.contracts.empty
    assert solve(replace(toy(volume=0.5, merchant=20.0), merchant_share_max=0.2)).plants.empty
    capped = solve(replace(toy(volume=2.0, merchant=20.0), merchant_share_max=0.2))
    assert capped.objective_usd == pytest.approx(6.0)
    assert capped.merchant.mw.sum() == pytest.approx(0.25 * capped.contracts.mw.sum())


def test_min_fill_rules_out_near_idle_plants():
    # 0.1 MW of valuable demand (100 per MW) plus merchant sales capped at a quarter of it: the plant pays (10.025 - 1)
    # at a fill of 0.125, below a minimum fill of 0.2
    d = replace(toy(coef=100.0, volume=0.1, g=(0.0, 1.0, 2.0), merchant=1.0), merchant_share_max=0.2)
    sol = solve(d)
    assert sol.objective_usd == pytest.approx(9.025) and sol.plants.fill.tolist() == pytest.approx([0.125])
    assert solve(replace(d, min_fill=0.2)).plants.empty
    history = {"n": {("R", "grid", 2030): 1.0}, "u": {("R", "grid", 2030): 0.0}, "x": {("S", "grid", 2030): 0.1}}
    assert solve(replace(d, min_fill=0.2), fix=history).status == "optimal"     # a fixed history row is not checked again


def test_colo_plants_sell_no_merchant_power():
    sol = solve(toy(merchant=20.0, mode="colo"))
    assert sol.objective_usd == pytest.approx(2.0) and sol.merchant.empty
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0}


def test_statuses_and_the_model_size():
    inf = solve(toy(coef=5.0, sunset=2030), lens="public_min_support")
    assert inf.status == "infeasible" and inf.objective_usd is None
    assert inf.meta["n_vars"] > 0 and inf.meta["n_constrs"] > 0
    stop = solve(toy(), time_limit=0.0)
    assert stop.status == "time_limit" and stop.objective_usd is None and "n_int" in stop.meta


def test_cutoff_prunes_plans_that_cannot_beat_it():
    assert solve(toy(), cutoff=1.0).objective_usd == pytest.approx(2.0)
    cut = solve(toy(), cutoff=3.0)                                   # the optimum (2) cannot beat 3
    assert cut.status == "cutoff" and cut.objective_usd is None
    assert cut.bound_usd == pytest.approx(3.0)                       # proven: no plan beats the cutoff


def test_two_stage_cutoff_applies_to_the_first_stage():
    d = toy(g=(0.0, 12.0, 23.0, 30.0, 36.0), volume=4.0, cap={2030: 2.0, 2031: 2.0}, sunset=2030)   # minimum support 2
    cut = solve(d, lens="public_min_support", objective="min_presunset_support", cutoff=1.5)
    assert cut.status == "cutoff" and cut.objective_usd is None and cut.bound_usd is None
    assert cut.meta["min_support_status"] == "cutoff" and cut.meta["min_support_lower_bound_usd"] == pytest.approx(1.5)
    tie = solve(d, lens="public_min_support", objective="min_presunset_support", cutoff=2.0 + 1e-6)
    assert tie.status == "optimal" and tie.meta["min_support_no_recovery_usd"] == pytest.approx(2.0)
    assert tie.objective_usd == pytest.approx(0.0) and tie.meta["stage2_status"] == "optimal"   # the cutoff is lifted in stage 2


def test_public_min_support_feasible_and_self_financing_after_sunset():
    sol = solve(toy(sunset=2030), lens="public_min_support")
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0)
    assert sol.cohorts.set_index("year").npv_pv_usd[2031] >= -1e-9
    assert sol.meta["window_start"] == 2031 and sol.meta["presunset_support_usd"] == pytest.approx(2.0)


def test_public_min_support_infeasible_when_post_sunset_cohort_loses():
    sol = solve(toy(coef=5.0, sunset=2030), lens="public_min_support")
    assert sol.status == "infeasible" and sol.objective_usd is None


def test_public_min_support_window_floats_after_sunset():
    # no contract can be signed in 2031, so the line window cannot start the year after the sunset
    d = toy(g=(0.0, 12.0, 18.0, 22.0), years=(2030, 2031, 2032), volume=3.0, sunset=2030, contract_years=(2030, 2032))
    sol = solve(d, lens="public_min_support")
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2032: 1.0}
    assert sol.meta["window_start"] == 2032


def test_window_start_fixes_the_criterion_window():
    d = toy(g=(0.0, 12.0, 18.0, 22.0), years=(2030, 2031, 2032), volume=3.0, sunset=2030, contract_years=(2030, 2032))
    assert window_starts(d) == [2031, 2032]
    assert solve(d, lens="public_min_support", window_start=2031).status == "infeasible"
    sol = solve(d, lens="public_min_support", window_start=2032)
    assert sol.objective_usd == pytest.approx(2.0) and sol.meta["window_start"] == 2032
    with pytest.raises(ValueError, match="window_start"):
        solve(d, lens="public_min_support", window_start=2030)
    with pytest.raises(ValueError, match="window_start"):
        solve(d, window_start=2032)


def test_min_presunset_support_beats_the_npv_plan():
    d = toy(g=(0.0, 12.0, 23.0, 30.0, 36.0), volume=4.0, cap={2030: 2.0, 2031: 2.0}, sunset=2030)
    npv_plan = solve(d, lens="public_min_support")
    assert npv_plan.objective_usd == pytest.approx(4.0)
    assert npv_plan.cohorts.set_index("year").npv_pv_usd[2030] == pytest.approx(-3.0)
    low = solve(d, lens="public_min_support", objective="min_presunset_support")
    # two single-objective stages, each with its own status and bound (the multi-objective solve had none)
    assert low.meta["min_support_no_recovery_usd"] == pytest.approx(2.0) and low.meta["min_support_lower_bound_usd"] == pytest.approx(2.0)
    assert low.meta["min_support_status"] == "optimal" and low.meta["min_support_gap"] == pytest.approx(0.0)
    assert low.status == "optimal" and low.objective_usd == pytest.approx(0.0) and low.bound_usd == pytest.approx(0.0)
    assert low.mip_gap == pytest.approx(0.0) and low.meta["presunset_support_usd"] == pytest.approx(2.0)
    assert low.meta["stage2_status"] == "optimal" and low.meta["ledger_npv_usd"] == pytest.approx(0.0)
    assert low.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 2.0}
    with pytest.raises(ValueError, match="min_presunset_support"):
        solve(d, objective="min_presunset_support")
    stop = solve(d, lens="public_min_support", objective="min_presunset_support", time_limit=0.0)
    assert stop.status == "time_limit" and stop.objective_usd is None
    assert stop.meta["min_support_status"] == "time_limit" and stop.meta["min_support_no_recovery_usd"] is None


def test_min_postsunset_gap_prices_an_infeasible_case():
    # the 2031 line plant earns 5: after a 2030 plant (5 - 12 = -7) it misses 1 (5 - 6), alone it would miss 7 (5 - 12)
    d = toy(coef=5.0, sunset=2030)
    sol = solve(d, lens="public_min_support", objective="min_postsunset_gap")
    assert sol.status == "optimal" and sol.meta["postsunset_gap_status"] == "optimal"
    assert sol.meta["postsunset_gap_usd"] == pytest.approx(1.0) and sol.meta["postsunset_gap_lower_bound_usd"] == pytest.approx(1.0)
    assert sol.meta["postsunset_gap_by_year"] == pytest.approx({2031: 1.0}) and sol.meta["window_start"] == 2031
    assert sol.meta["presunset_support_usd"] == pytest.approx(7.0) and sol.objective_usd == pytest.approx(-8.0)
    with pytest.raises(ValueError, match="min_postsunset_gap"):
        solve(d, objective="min_postsunset_gap")


def test_min_postsunset_gap_unsupported_pays_no_presunset_support():
    # without pre-sunset support no 2030 plant is built (5 - 12 < 0), so the 2031 line plant misses 7 instead of 1
    d = toy(coef=5.0, sunset=2030)
    keys = model.STAGE1_KEYS["min_postsunset_gap_unsupported"]
    sol = solve(d, lens="public_min_support", objective="min_postsunset_gap_unsupported")
    assert sol.status == "optimal" and sol.meta[keys[2]] == "optimal" and sol.meta[keys[3]] == pytest.approx(0.0)
    assert sol.meta[keys[0]] == pytest.approx(7.0) and sol.meta[keys[1]] == pytest.approx(7.0)
    assert sol.meta["postsunset_gap_no_support_by_year"] == pytest.approx({2031: 7.0}) and "postsunset_gap_by_year" not in sol.meta
    assert sol.plants.set_index("year").n_plants.to_dict() == {2031: 1.0} and sol.meta["presunset_support_usd"] == 0.0
    assert sol.objective_usd == pytest.approx(-7.0)                  # stage 2 maximises the NPV at that gap
    gap = solve(d, lens="public_min_support", objective="min_postsunset_gap")
    assert gap.meta["postsunset_gap_usd"] == pytest.approx(1.0)      # with pre-sunset support (7) the gap is 1
    dec = solve_public_min_support(d, objective="min_postsunset_gap_unsupported", scale=1.0)
    assert dec.status == "optimal" and dec.meta[keys[0]] == pytest.approx(7.0) and dec.meta[keys[2]] == "optimal"
    with pytest.raises(ValueError, match="min_postsunset_gap_unsupported"):
        solve(d, objective="min_postsunset_gap_unsupported")


def test_objective_from_year_prices_only_the_later_cohorts():
    # with 2030 fixed (the market's history), the 2031 objective is the 2031 cohort (10 - 6); the ledger keeps both years
    sol = solve(toy(), fix={"n": {("R", "grid", 2030): 1.0}, "x": {("S", "grid", 2030): 1.0}}, objective_from_year=2031)
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(4.0) and sol.bound_usd == pytest.approx(4.0)
    assert sol.meta["ledger_npv_usd"] == pytest.approx(2.0) and sol.mip_gap == pytest.approx(0.0)
    with pytest.raises(ValueError, match="objective_from_year"):
        solve(toy(sunset=2030), lens="public_min_support", objective_from_year=2031)
    with pytest.raises(ValueError, match="tie_break_year"):
        solve(toy(sunset=2030), lens="public_min_support", tie_break_year=2031)


def tie_toy(order=("A", "B")):
    """Segments A (arrival 2030, signable in 2030 only) and B (arrival 2031, signable in 2030 and 2031), both worth 10 in
    2030; one 1 MW plant a year, G = 0, 8, 14. A 2030 plant on A leaves B to a 2031 plant (2 + 4); on B it leaves nothing."""
    years = (2030, 2031)
    plants = pd.DataFrame([dict(region="R", mode="grid", year=y, delivery_year=y, fixed_pv_usd=0.0, merchant_pv_usd_per_mw=0.0,
                                project_supported=False) for y in years])
    rows = {"A": [dict(segment_id="A", region="R", mode="grid", year=2030, delivery_year=2030, window="green", coef_pv_usd_per_mw=10.0,
                       haircut=1.0)],
            "B": [dict(segment_id="B", region="R", mode="grid", year=y, delivery_year=y, window="green", coef_pv_usd_per_mw=10.0,
                       haircut=1.0) for y in years]}
    segments = pd.DataFrame([dict(segment_id=s, region="R", buyer_class="other", price_bin=50.0, arrival_year=a, kind="announced",
                                  volume_mw=1.0, wholesale_usd_per_mwh=40.0) for s, a in (("A", 2030), ("B", 2031))])
    return ModelData(years=list(years), base_year=2030, modules_per_plant=1, plant_output_mw=1.0, plants=plants,
                     contracts=pd.DataFrame([r for s in order for r in rows[s]]), segments=segments,
                     region_slots=pd.DataFrame([dict(region="R", year=y, cum_plants=10.0) for y in years]),
                     manufacturing_cap_modules={y: 1.0 for y in years}, capex_pv_factor={y: 1.0 for y in years},
                     learning_modules=np.arange(3, dtype=float), learning_cost_usd=np.array([0.0, 8.0, 14.0]),
                     criterion=CriterionSpec(1.0, 1, None))


def test_tie_break_signs_the_earliest_arrival_among_equal_contracts():
    for order in (("A", "B"), ("B", "A")):
        d = model.restrict(tie_toy(order), 2030)
        sol = solve(d, objective_from_year=2030, tie_break_year=2030)
        assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0) and sol.bound_usd == pytest.approx(2.0)
        assert sol.contracts.set_index("segment_id").mw.to_dict() == pytest.approx({"A": 1.0})
        assert sol.meta["tie_break_status"] == "optimal"


def test_window_decomposition_prunes_with_the_cutoff():
    sol = solve_public_min_support(cutoff_toy(), scale=1.0)                  # latest start first: 2033 earns 10 - 8
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0) and sol.bound_usd == pytest.approx(2.0)
    assert {s: r["status"] for s, r in sol.meta["window_starts"].items()} == {2031: "cutoff", 2032: "cutoff", 2033: "optimal"}
    assert sol.meta["window_start"] == 2033 and sol.meta["decomposed"] and sol.mip_gap == pytest.approx(0.0)


def test_window_decomposition_in_parallel_gives_the_sequential_answer():
    for objective in ("npv", "min_presunset_support"):
        seq = solve_public_min_support(cutoff_toy(), objective=objective, scale=1.0)
        par = solve_public_min_support(cutoff_toy(), objective=objective, scale=1.0, workers=2)
        assert seq.meta["window_workers"] == 1 and par.meta["window_workers"] == 2
        assert par.status == seq.status == "optimal" and par.objective_usd == pytest.approx(seq.objective_usd)
        assert par.meta["window_start"] == seq.meta["window_start"] == 2033 and par.bound_usd == pytest.approx(seq.bound_usd)
        assert {r["status"] for r in par.meta["window_starts"].values()} == {"optimal"}     # no cutoff: each start in full
        if objective == "npv":                                       # where the sequential loop cut the earlier starts off
            assert {s: r["status"] for s, r in seq.meta["window_starts"].items()} == {2031: "cutoff", 2032: "cutoff", 2033: "optimal"}
        else:
            assert par.meta["min_support_no_recovery_usd"] == pytest.approx(seq.meta["min_support_no_recovery_usd"])


def test_window_decomposition_keeps_the_best_start_found_last():
    # starts solved latest first: 2033 earns 0, 2032 earns 1, 2031 earns 2; each beats the cutoff set by the one before
    for objective in ("npv", "min_presunset_support"):
        sol = solve_public_min_support(cutoff_toy((8.0, 10.0, 9.0, 8.0)), objective=objective, scale=1.0)
        assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0) and sol.meta["window_start"] == 2031
        assert {s: r["objective_usd"] for s, r in sol.meta["window_starts"].items()} == pytest.approx({2031: 2.0, 2032: 1.0, 2033: 0.0})
    # the min-support starts tie in stage 1 (no support needed), so stage 2 (NPV) decides
    assert sol.meta["min_support_no_recovery_usd"] == pytest.approx(0.0) and sol.meta["min_support_status"] == "optimal"


@pytest.mark.parametrize("objective", ["npv", "min_presunset_support", "min_postsunset_gap", "min_postsunset_gap_unsupported"])
@pytest.mark.parametrize("case", ["float", "cutoff", "falling", "support", "gap"])
def test_window_decomposition_matches_the_undecomposed_optimum(case, objective):
    d = {"float": toy(g=(0.0, 12.0, 18.0, 22.0), years=(2030, 2031, 2032), volume=3.0, sunset=2030, contract_years=(2030, 2032)),
         "cutoff": cutoff_toy(),
         "falling": cutoff_toy((8.0, 10.0, 9.0, 8.0)),
         "support": toy(g=(0.0, 12.0, 23.0, 30.0, 36.0), volume=4.0, cap={2030: 2.0, 2031: 2.0}, sunset=2030),
         "gap": toy(coef=5.0, sunset=2030)}[case]
    one = solve(d, lens="public_min_support", objective=objective)
    dec = solve_public_min_support(d, objective=objective, scale=1.0)
    assert dec.status == one.status
    assert dec.objective_usd == (None if one.objective_usd is None else pytest.approx(one.objective_usd, abs=1e-6))
    for key in model.STAGE1_KEYS.get(objective, ())[:2]:
        assert dec.meta[key] == (None if one.meta.get(key) is None else pytest.approx(one.meta[key], abs=1e-6))


def test_two_stage_decomposition_cuts_off_ties_that_cannot_beat_the_best_npv():
    # no start needs support (stage 1 ties at 0); 2033, solved first, earns 2, more than 2032 (1) and 2031 (0) can
    sol = solve_public_min_support(cutoff_toy(), objective="min_presunset_support", scale=1.0)
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(2.0) and sol.meta["window_start"] == 2033
    recs = sol.meta["window_starts"]
    assert {s: (r["status"], r["min_support_status"]) for s, r in recs.items()} == {
        2031: ("cutoff", "optimal"), 2032: ("cutoff", "optimal"), 2033: ("optimal", "optimal")}


def test_tie_starts_keep_a_stage2_bound_without_a_plan(monkeypatch):
    # starts 2031 and 2032 tie stage 1 (gap 0) with 2033 (NPV 2, solved first), so their stage 2 must beat NPV 2; it drops
    # its stage-1 start (worse than the cutoff) and can end without a plan, yet the start keeps a stage-2 bound (the L3
    # bound, runner._zero_gap_bound, needs one from every start that can still reach a zero gap)
    real_opt, real_bound, inf = model._optimize, model._bound, gp.GRB.INFINITY

    def ties(sol):
        return {s: (r["status"], r["bound_usd"]) for s, r in sol.meta["window_starts"].items() if s < 2033}

    def first_stops(m):                  # every stage 1 (a minimisation) reports a stop at the limit, with its plan
        status = real_opt(m)
        return "time_limit" if m.ModelSense == 1 and status == "optimal" else status
    monkeypatch.setattr(model, "_optimize", first_stops)
    sol = solve_public_min_support(cutoff_toy(), objective="min_postsunset_gap", scale=1.0)
    assert ties(sol) == {2031: ("time_limit", pytest.approx(2.0)), 2032: ("time_limit", pytest.approx(2.0))}   # cut off: c

    def tie_stage2(m):                   # a tie's stage 2: a maximisation under a finite cutoff
        return m.ModelSense == -1 and m.Params.Cutoff < inf

    def tie_stops(m):                    # ... stops at the limit before it finds a plan above the cutoff
        status = real_opt(m)
        return "time_limit" if tie_stage2(m) and status in ("cutoff", "infeasible") else status
    monkeypatch.setattr(model, "_optimize", tie_stops)
    monkeypatch.setattr(model, "_bound", lambda m: 2.5 if tie_stage2(m) else real_bound(m))   # Gurobi's bound at the stop
    sol = solve_public_min_support(cutoff_toy(), objective="min_postsunset_gap", scale=1.0)
    assert ties(sol) == {2031: ("time_limit", pytest.approx(2.5)), 2032: ("time_limit", pytest.approx(2.5))}
    assert sol.status == "time_limit" and sol.objective_usd == pytest.approx(2.0) and sol.meta["window_start"] == 2033


def test_window_decomposition_flags_starts_that_could_still_win(monkeypatch):
    real = model.solve_platform

    def stopped(bound):
        def fake(data, *, window_start=None, **kw):
            if window_start == 2031:
                return model._empty("public_min_support", "time_limit", 0.0, {}, bound)
            return real(data, window_start=window_start, **kw)
        return fake
    monkeypatch.setattr(model, "solve_platform", stopped(5.0))       # the stopped start might still beat NPV 2
    sol = solve_public_min_support(cutoff_toy(), scale=1.0)
    assert sol.status == "time_limit" and sol.objective_usd == pytest.approx(2.0) and sol.bound_usd == pytest.approx(5.0)
    assert sol.meta["unresolved_starts"] == [2031] and sol.meta["window_start"] == 2033
    monkeypatch.setattr(model, "solve_platform", stopped(1.5))       # its bound shows it cannot
    sol = solve_public_min_support(cutoff_toy(), scale=1.0)
    assert sol.status == "optimal" and sol.bound_usd == pytest.approx(2.0) and sol.meta["unresolved_starts"] == []


def test_window_decomposition_without_a_plan(monkeypatch):
    real = model.solve_platform

    def fake(data, *, window_start=None, **kw):                      # 2031 stops without a plan, 2032 is infeasible
        if window_start == 2031:
            return model._empty("public_min_support", "time_limit", 0.0, {}, None)
        return real(data, window_start=window_start, **kw)
    d = toy(coef=5.0, sunset=2030, years=(2030, 2031, 2032))
    monkeypatch.setattr(model, "solve_platform", fake)
    sol = solve_public_min_support(d, scale=1.0)
    assert sol.status == "time_limit" and sol.objective_usd is None and sol.meta["window_starts"][2032]["status"] == "infeasible"
    monkeypatch.undo()
    inf = solve_public_min_support(d, scale=1.0)
    assert inf.status == "infeasible" and inf.meta["unresolved_starts"] == []


def test_two_stage_status_stays_with_a_stopped_first_stage(monkeypatch):
    real, calls = model._optimize, []

    def first_stops(m):                                              # stage 1 reports a stop at the limit (with a plan)
        status = real(m)
        calls.append(status)
        return "time_limit" if len(calls) == 1 else status
    monkeypatch.setattr(model, "_optimize", first_stops)
    d = toy(g=(0.0, 12.0, 23.0, 30.0, 36.0), volume=4.0, cap={2030: 2.0, 2031: 2.0}, sunset=2030)
    sol = solve(d, lens="public_min_support", objective="min_presunset_support")
    assert sol.status == "time_limit" and sol.meta["min_support_status"] == "time_limit"
    assert sol.meta["stage2_status"] == "optimal"


def test_stage1_status_ignores_stopped_starts_that_can_only_tie(monkeypatch):
    real, keys = model.solve_platform, model.STAGE1_KEYS["min_presunset_support"]

    def stopped(bound):
        def fake(data, *, window_start=None, **kw):
            if window_start == 2031:
                meta = {keys[0]: None, keys[1]: bound, keys[2]: "time_limit", keys[3]: None}
                return model._empty("public_min_support", "time_limit", 0.0, meta, None)
            return real(data, window_start=window_start, **kw)
        return fake
    d = cutoff_toy((8.0, 10.0, 9.0, 8.0))                           # no start needs support: the stage-1 value is 0
    for bound in (0.0, None):                                        # it can only tie: 0 bounds every stage-1 value
        monkeypatch.setattr(model, "solve_platform", stopped(bound))
        sol = solve_public_min_support(d, objective="min_presunset_support", scale=1.0)
        assert sol.meta["min_support_status"] == "optimal" and sol.meta["min_support_gap"] == 0.0
        assert sol.meta["min_support_lower_bound_usd"] == 0.0
        assert sol.status == "time_limit" and sol.meta["unresolved_starts"] == [2031]   # the tie may still win stage 2
    # each window plant can sign only 7, one MW short of the 8 its first plant costs: a 2030 plant that signs 1/7 MW
    # (support 8 - 8/7) leaves the window plant 6/7 MW at 7 against 6
    d = cutoff_toy((8.0, 7.0, 7.0, 7.0))
    v1 = solve_public_min_support(d, objective="min_presunset_support", scale=1.0).meta[keys[0]]
    assert v1 == pytest.approx(8.0 - 8.0 / 7.0)
    for bound, status in ((None, "time_limit"), (0.5 * v1, "time_limit"), (v1, "optimal")):
        monkeypatch.setattr(model, "solve_platform", stopped(bound))
        sol = solve_public_min_support(d, objective="min_presunset_support", scale=1.0)
        assert sol.meta["min_support_status"] == status and sol.meta[keys[0]] == pytest.approx(v1)


def test_clip_to_plants_holds_capacity_and_merchant_share_exactly():
    # plant rows: n = 0 with a sliver, over-full grid, over-full private wire, grid with too much merchant, grid whose
    # second contract becomes a sliver once scaled
    n, rowp, colo = [0.0, 1.0, 1.0, 1.0, 1.0], [0, 1, 1, 2, 3, 4, 4], [False, False, True, False, False]
    x, u = [1e-5, 0.7, 0.5, 2.0, 0.8, 2.0, 0.0015], [1e-5, 0.3, 0.4, 0.5, 0.5]
    cx, cu = clip_to_plants(n, x, u, rowp, [1.0] * 7, 1.0, 0.2, colo, tol=1e-3)
    assert cx == pytest.approx([0.0, 0.7 / 1.2, 0.5 / 1.2, 1.0, 0.8, 2.0 / 2.0015, 0.0])
    assert cu == pytest.approx([0.0, 0.0, 0.0, 0.2, 0.0])
    cx, cu = clip_to_plants(n, x, u, rowp, [1.0] * 7, 1.0, 0.2, colo)
    assert cx[0] == 0.0 and cu[0] == 0.0                             # nothing stays on a row with no plant


def test_clip_to_plants_without_contracts():
    # a year without contract rows: np.bincount of an empty array is int64, which the float division must not inherit
    cx, cu = clip_to_plants([1.0, 0.0, 2.0], [], [0.3, 0.1, 0.5], [], [], 1.0, 0.2, [False, False, True])
    assert cx.size == 0 and cu.tolist() == [0.0, 0.0, 0.0]          # no contract: the share cap allows no merchant sales
    assert clip_to_plants([1.0], [], [0.3], [], [], 1.0, 1.0, [False])[1].tolist() == [0.3]


def test_fixed_year_fixes_every_row_of_the_year():
    sol = model._empty("platform", "optimal", 0.0)
    sol.plants = pd.DataFrame([dict(region="R", mode="grid", year=2031, n_plants=1.0)])
    sol.contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=2031, mw=0.8)])
    sol.merchant = pd.DataFrame([dict(region="R", mode="grid", year=2031, mw=0.2)])
    d = toy()
    assert model.fixed_year(d, sol, 2030) == {"n": {("R", "grid", 2030): 0.0}, "x": {("S", "grid", 2030): 0.0}, "u": {("R", "grid", 2030): 0.0}}
    assert model.fixed_year(d, sol, 2031) == {"n": {("R", "grid", 2031): 1.0}, "x": {("S", "grid", 2031): 0.8}, "u": {("R", "grid", 2031): 0.2}}


def test_platform_without_contract_rows_sells_merchant_power():
    d = toy(g=(0.0, 1.0, 2.0), merchant=3.0)
    sol = solve(replace(d, contracts=d.contracts.iloc[:0]))
    assert sol.status == "optimal" and sol.objective_usd == pytest.approx(4.0) and sol.contracts.empty
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0}
    assert sol.plants.fill.tolist() == pytest.approx([1.0, 1.0]) and sol.meta["idle_plants"] == 0.0


def test_plants_report_contracts_fill_and_idle_plants():
    sol = solve(toy(contract_years=(2031,)), fix={"n": {("R", "grid", 2030): 1.0}})    # a 2030 plant with nothing to sign
    p = sol.plants.set_index("year")
    assert p.n_plants.to_dict() == {2030: 1.0, 2031: 1.0} and p.contracted_mw.to_dict() == pytest.approx({2030: 0.0, 2031: 1.0})
    assert p.fill.to_dict() == pytest.approx({2030: 0.0, 2031: 1.0}) and sol.meta["idle_plants"] == 1.0
    capped = solve(replace(toy(volume=2.0, merchant=20.0), merchant_share_max=0.2))       # 0.8 MW signed + 0.2 MW sold
    assert capped.plants.contracted_mw.tolist() == pytest.approx([0.8, 0.8]) and capped.plants.fill.tolist() == pytest.approx([1.0, 1.0])


def test_ledgers_drop_tolerance_slivers():
    # a contract fixed at 5e-7 MW on a plant row fixed at zero passes Gurobi's feasibility tolerance (1e-6)
    sol = solve(toy(), fix={"n": {("R", "grid", 2030): 0.0}, "x": {("S", "grid", 2030): 5e-7}})
    assert sol.objective_usd == pytest.approx(5e-6) and sol.contracts.empty
    assert sol.cohorts.revenue_pv_usd.sum() == 0.0 and sol.meta["ledger_npv_usd"] == 0.0


def test_fixed_history_is_respected():
    sol = solve(toy(), fix={"n": {("R", "grid", 2030): 0.0}})
    assert sol.plants.set_index("year").n_plants.get(2030, 0.0) == 0.0


@pytest.mark.parametrize("mode, volume, cell", [("grid", 0.5, None), ("colo:p1", 2.0, 0.5)])
def test_a_history_over_a_cap_by_the_solver_tolerance_stays_feasible(mode, volume, cell):
    # a ledger contract 3e-6 MW above the segment volume (or the pool cell cap), inside the tolerance of the solve that
    # chose it, is fixed in the next year's solve: the cap admits it and leaves no room, the year stays feasible
    held = {"n": {("R", mode, 2030): 1.0}, "x": {("S", mode, 2030): 0.5 + 3e-6}, "u": {("R", mode, 2030): 0.0}}
    sol = solve(toy(mode=mode, volume=volume, cell=cell), fix=held, objective_from_year=2031)
    assert sol.status == "optimal"
    assert sol.contracts[sol.contracts.year == 2031].mw.sum() == 0.0 and (sol.plants.year == 2031).sum() == 0


def test_a_history_well_over_a_cap_is_an_error():
    held = {"n": {("R", "grid", 2030): 1.0}, "x": {("S", "grid", 2030): 0.51}, "u": {("R", "grid", 2030): 0.0}}
    with pytest.raises(ValueError, match="segment S"):
        solve(toy(volume=0.5), fix=held, objective_from_year=2031)


def test_takeoff_tests_a_year_after_a_history_over_a_volume_by_the_solver_tolerance():
    # 2030: one plant fills segment S (0.5 MW) up to 3e-6 MW over; 2031: a fresh 10 MW segment T pays one more plant
    d = toy(g=(0.0, 8.0, 14.0), volume=0.5, contract_years=(2030,))
    late = dict(segment_id="T", region="R", mode="grid", year=2031, delivery_year=2031, window="green", coef_pv_usd_per_mw=10.0,
                haircut=1.0)
    d = replace(d, contracts=pd.concat([d.contracts, pd.DataFrame([late])], ignore_index=True),
                segments=pd.concat([d.segments, d.segments.assign(segment_id="T", arrival_year=2031, volume_mw=10.0)], ignore_index=True))
    sol = model._empty("platform", "optimal", 0.0)
    sol.objective_usd = 0.0
    sol.plants = pd.DataFrame([dict(region="R", mode="grid", year=2030, n_plants=1.0)])
    sol.contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=2030, mw=0.5 + 3e-6)])
    assert criteria._takeoff(sol, d, None, dict(threads=1)) == (2031, [])


def test_private_wire_pool_caps_and_slots():
    d = toy(mode="colo:p1", volume=2.0)
    sol = solve(toy(mode="colo:p1", volume=2.0, cell=1.0))   # the pool can contract only 1 MW, so the loss leader cannot pay
    assert sol.plants.empty
    late = replace(d, colo_slots=pd.DataFrame([dict(mode="colo:p1", year=2030, cum_plants=0.0), dict(mode="colo:p1", year=2031, cum_plants=1.0)]))
    sol = solve(late)                                     # no private-wire site before 2031
    assert sol.plants.set_index("year").n_plants.get(2030, 0.0) == 0.0


def test_next_plant_capex_is_the_milp_increment():
    d = toy(g=(0.0, 12.0, 18.0))
    assert [next_plant_capex_usd(d, N) for N in (0.0, 1.0, 2.0)] == pytest.approx([12.0, 6.0, 6.0])   # past the end: last slope
    assert next_plant_capex_usd(replace(d, modules_per_plant=2), 0.0) == pytest.approx(18.0)


def test_takeoff_holds_private_wires_to_their_pool_cell_and_sites():
    # a 10 MW segment of which only 0.5 MW may sign this private wire: the MILP builds nothing, so takeoff must not fire
    cell = toy(g=(0.0, 8.0, 14.0), volume=10.0, mode="colo:p1", cell=0.5)
    sol = solve(cell)
    assert sol.plants.empty and takeoff_year(sol, cell) is None     # the pool cell caps what the plant can sign
    grid = toy(g=(0.0, 8.0, 14.0), volume=10.0)
    assert takeoff_year(solve(grid), grid) == 2030                   # the same plant on the grid pays 10 - 8
    wide = toy(g=(0.0, 8.0, 14.0), volume=10.0, mode="colo:p1", cell=1.0)
    assert takeoff_year(solve(wide), wide) == 2030
    late = replace(wide, colo_slots=pd.DataFrame([dict(mode="colo:p1", year=2030, cum_plants=0.0),
                                                  dict(mode="colo:p1", year=2031, cum_plants=1.0)]))
    assert takeoff_year(solve(late), late) == 2031                   # no free private-wire site in 2030


def test_a_private_wire_row_without_a_cell_contracts_nothing_anywhere():
    from smr_dc_learning.commercialization.results import contractable_mw
    wide = toy(g=(0.0, 8.0, 14.0), volume=10.0, mode="colo:p1", cell=1.0)
    bare = replace(wide, colo_cells=wide.colo_cells.iloc[0:0])          # same rows, no (segment, pool) cell
    sol = solve(bare)
    assert sol.plants.empty and sol.contracts.empty                     # the MILP: only the cell lets a private wire sign
    assert takeoff_year(sol, bare) is None                              # takeoff: no cell, no room
    assert contractable_mw(bare.contracts, bare).mw.tolist() == [0.0, 0.0]   # timing table: no cell, nothing contractable
    assert contractable_mw(wide.contracts, wide).mw.tolist() == [1.0, 1.0]


def test_takeoff_skips_supported_years():
    d = toy(g=(0.0, 8.0, 14.0))
    sol = solve(d)                                                   # orders in 2030 (10 - 8) and 2031 (10 - 6)
    assert takeoff_year(sol, d) == 2030
    assert takeoff_year(sol, d, {2030: True, 2031: False}) == 2031   # an L3 support year is not tested
    assert takeoff_year(sol, d, {2030: True, 2031: True}) is None
    assert evaluate(sol, d, {2030: True, 2031: False})["takeoff_year"] == 2031


def test_a_takeoff_solve_stopped_at_the_time_limit_leaves_its_year_undecided(monkeypatch):
    from smr_dc_learning.commercialization import criteria
    d = toy(g=(0.0, 8.0, 14.0))
    sol, seen = solve(d), []

    def stopped(data, **kw):
        seen.append(kw)
        return model._empty("platform", "time_limit", 1.0, {})
    monkeypatch.setattr(criteria.model, "solve_platform", stopped)
    res = evaluate(sol, d, {}, solver_kw=dict(threads=1, mip_gap=1e-3, time_limit=7.0))
    assert res["takeoff_year"] is None and res["takeoff_undecided_years"] == [2030, 2031]      # not "no takeoff"
    assert all(kw["time_limit"] == 7.0 and kw["mip_gap"] == 1e-3 and kw["scale"] == 1.0 for kw in seen)
    seen.clear()                                    # without a whole plan the run skips the takeoff solves (runner.run)
    res = evaluate(sol, d, {}, solver_kw=dict(threads=1), takeoff=False)
    assert not seen and res["takeoff_year"] is None and res["takeoff_undecided_years"] == [] and res["total_modules"] > 0


def test_takeoff_nets_the_solution_earlier_private_wire_contracts():
    # 1.5 MW may sign a private wire: the 2030 plant signs 1 MW, so a 2031 plant could sign only 0.5 MW (5 - 6 < 0)
    d = toy(g=(0.0, 8.0, 14.0), volume=10.0, mode="colo:p1", cell=1.5)
    sol = solve(d)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0} and sol.contracts.mw.sum() == pytest.approx(1.0)
    assert takeoff_year(sol, d) == 2030 and takeoff_year(sol, d, {2030: True}) is None


def split_toy(parts, merchant=0.0, g=(0.0, 8.0, 14.0), share=1.0):
    """toy() with its segment S split into segments (id, MW, coefficient)."""
    d = toy(g=g, merchant=merchant)
    segs = pd.concat([d.segments.assign(segment_id=s, volume_mw=v) for s, v, _ in parts], ignore_index=True)
    cons = pd.concat([d.contracts.assign(segment_id=s, coef_pv_usd_per_mw=c) for s, _, c in parts], ignore_index=True)
    return replace(d, segments=segs, contracts=cons, merchant_share_max=share)


def test_takeoff_fills_the_plant_from_several_segments():
    # two 0.5 MW segments: the plant signs both (10 - 8 > 0); one segment alone (5 - 8) would not pay
    d = split_toy([("S1", 0.5, 10.0), ("S2", 0.5, 10.0)])
    sol = solve(d)
    assert sol.plants.set_index("year").n_plants.get(2030) == 1.0 and takeoff_year(sol, d) == 2030
    # merchant 5 within u <= delivered (share 0.5): S1 (0.5 MW at 10) plus 0.5 MW merchant earns 7.5 - 6; filling the
    # plant with the cheap S2 instead (coefficient 1) would leave no merchant room and lose
    d = split_toy([("S1", 0.5, 10.0), ("S2", 1.0, 1.0)], merchant=5.0, g=(0.0, 6.0, 10.0), share=0.5)
    assert takeoff_year(solve(d), d) == 2030
    assert takeoff_year(solve(d), replace(d, contracts=d.contracts.assign(coef_pv_usd_per_mw=d.contracts.coef_pv_usd_per_mw - 3.0))) is None


def test_takeoff_at_full_merchant_share_needs_contract_room():
    # contracts (3 per MW) are worth less than merchant sales (10): without a share cap the plant sells all its output as
    # merchant power (10 - 8) and takes off, as an arbitrarily small contract would; without contract room it does not
    d = toy(g=(0.0, 8.0, 14.0), coef=3.0, merchant=10.0, volume=1.0)
    sol = solve(d)
    assert sol.plants.set_index("year").n_plants.to_dict() == {2030: 1.0, 2031: 1.0} and sol.contracts.empty
    assert takeoff_year(sol, d) == 2030
    assert takeoff_year(sol, replace(d, segments=d.segments.assign(volume_mw=0.0))) is None


def test_evaluate_reports_the_main_planner_windows():
    d = replace(toy(years=tuple(range(2038, 2051))), meta={"module_mwe": 150.0})     # one-module plants of 0.15 GWe
    sol = model._empty("platform", "optimal", 0.0)
    sol.plants = pd.DataFrame([dict(region="R", mode="grid", year=y, n_plants=1.0) for y in (2040, 2041, 2043, 2046)])
    late = {y: y <= 2040 for y in d.years}                            # the 2040 plant is supported
    res = evaluate(sol, d, late)
    assert res["main_window_gwe"] == pytest.approx({"2040_2044": 0.3, "2045_2049": 0.15}) and res["main_criterion_passed"] is False
    sol.plants = pd.concat([sol.plants, sol.plants.iloc[:1].assign(year=2048)], ignore_index=True)
    assert evaluate(sol, d, late)["main_criterion_passed"] is True
    assert evaluate(sol, d, {y: y <= 2044 for y in d.years})["main_criterion_passed"] is None   # 2040-2044 all supported
    assert evaluate(sol, replace(d, meta={}), late)["main_criterion_passed"] is None            # module size unknown


def test_takeoff_is_the_first_year_with_an_unsupported_market_order():
    from smr_dc_learning.commercialization.market import solve_market

    for d in (split_toy([("S1", 0.5, 10.0), ("S2", 0.5, 10.0)]),
              split_toy([("S1", 0.5, 10.0), ("S2", 1.0, 1.0)], merchant=5.0, g=(0.0, 6.0, 10.0), share=0.5),
              toy(g=(0.0, 8.0, 14.0), cap={2030: 0.0, 2031: 1.0})):
        sol = solve_market(d, scale=1.0)
        first = int(sol.plants.year.min())
        assert takeoff_year(sol, d) == first


def test_takeoff_needs_a_plant_under_the_year_manufacturing_cap():
    d = toy(g=(0.0, 8.0, 14.0), cap={2030: 0.0, 2031: 1.0})
    sol = solve(d)                                                   # no plant can be ordered in 2030
    assert sol.plants.set_index("year").n_plants.to_dict() == {2031: 1.0} and takeoff_year(sol, d) == 2031


def test_solution_limit_stops_at_the_first_plan():
    d = toy(g=(0.0, 12.0, 23.0, 30.0, 36.0), volume=4.0, cap={2030: 2.0, 2031: 2.0}, sunset=2030)
    sol = solve(d, lens="public_min_support", solution_limit=1)
    assert sol.status == "solution_limit" and sol.objective_usd < solve(d, lens="public_min_support").objective_usd
    with pytest.raises(ValueError, match="solution_limit"):
        solve(d, lens="public_min_support", objective="min_presunset_support", solution_limit=1)

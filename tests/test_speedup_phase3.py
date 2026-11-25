"""Rolling split-window equivalence with real Gurobi solves and committed SMR."""
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated.coordination import Coordinator, ModelData
from smr_dc_learning.integrated.batch_window import BatchWindow
from smr_dc_learning.integrated.window_partition import budget_certificate
from tests.test_integrated_model import build, tiny_cfg, tiny_tables
from tests.test_integrated_supply_paths import technology


def _coordinator(split, *, edges=True, engine="matrix", objective="private_cost"):
    tables = tiny_tables(outside_price=500, demand_mw=200)
    tables["demand"] = pd.concat([tables["demand"], tables["demand"].assign(
        cluster_id="c2", grid_node_id="cluster-c2")], ignore_index=True)
    if not edges:
        tables["edges"] = tables["edges"].iloc[:0]
    cohorts = pd.DataFrame([dict(cluster_id=c, cohort_id=c, load_mw=200,
                                available_from_year=2026, contract_end_year=2030,
                                current_supply="grid", exit_cost_usd_per_kw=0,
                                conversion_cost_usd_per_kw=0, evidence_status="synthetic_test")
                            for c in ["c1", "c2"]])
    tables["supply_cohorts"] = cohorts
    cfg = tiny_cfg(decision_years=2, lookahead_years=1, separable_blocks=split,
                   parallel_counterfactual=False, engine=engine, objective=objective,
                   adequacy_states={"pack_outage": False, "seasonal_peak_factor": 1.},
                   existing_load_turnover={"case": "cohort"},
                   outside_options={"grid": {"available_from_year": 2026,
                       "clean_firm": False, "adder_usd_per_mwh": 0.}},
                   supply_paths={"enabled": True, "technologies": {"grid": technology()},
                       "new_capacity_mw_by_cluster_by_kind": {"grid": {"c1": 300, "c2": 300}},
                       "national_new_capacity_mw_by_kind": {"grid": 600}},
                   wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 0}, "speed_premium_usd_per_mwh": 0})
    data, learning = build(cfg, tables)
    data.params.designs["ipwr77"] = replace(data.params.designs["ipwr77"], lifetime_years=10)
    data = ModelData(data.demand, data.sites, data.edges, data.params, supply_cohorts=cohorts)
    return Coordinator(data, learning)


def _equivalent(reference, candidate):
    assert len(reference.solves) == len(candidate.solves)
    np.testing.assert_allclose([r["objective_usd"] for r in candidate.solves],
                               [r["objective_usd"] for r in reference.solves], rtol=1e-9, atol=1e-6)
    for key in ("commitments", "contracts"):
        a = pd.DataFrame([asdict(x) for x in getattr(reference, key)])
        b = pd.DataFrame([asdict(x) for x in getattr(candidate, key)])
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-9)
    a = pd.DataFrame(reference.bridge_investments).groupby(["cluster_id", "year_started"]).mw.sum()
    b = pd.DataFrame(candidate.bridge_investments).groupby(["cluster_id", "year_started"]).mw.sum()
    pd.testing.assert_series_equal(a, b, check_exact=False, rtol=0, atol=1e-6)
    for ledger, keys, columns in (
        ("objective_audit", ["year"], ["objective_usd", "reconstructed_pv_usd"]),
        ("window_costs", ["decision_year", "year"], ["forecast_objective_pv_usd"]),
        ("buyer_counterfactual", ["cluster_id", "year"], ["start_year_cost_usd", "end_year_cost_usd"])):
        a = pd.DataFrame(getattr(reference, ledger)).set_index(keys)[columns].sort_index()
        b = pd.DataFrame(getattr(candidate, ledger)).set_index(keys)[columns].sort_index()
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-5)


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
@pytest.mark.parametrize("objective", ["private_cost", "resource_net_of_service_value"])
def test_split_windows_match_two_years_with_smr_commitments(engine, objective):
    reference = _coordinator(False, engine=engine, objective=objective).run()
    co = _coordinator(True, engine=engine, objective=objective)
    candidate = co.run()
    assert reference.commitments, "fixture must exercise sunk SMR capital in year two"
    _equivalent(reference, candidate)
    assert all(row["n_blocks"] == 2 for row in candidate.solves)
    assert co.separable_solve_count == 2  # each independent year once across all three windows
    cert = budget_certificate(candidate, co.data.params.cfg, co.years)
    assert (cert.slack_mw >= -1e-6).all()


def test_all_independent_loads_need_no_empty_coupled_model():
    reference = _coordinator(False, edges=False).run()
    co = _coordinator(True, edges=False)
    candidate = co.run()
    _equivalent(reference, candidate)
    assert co.separable_solve_count == 4
    assert all(row["n_blocks"] == 2 for row in candidate.solves)


def test_nonredundant_budget_keeps_original_unsplit_path():
    co = _coordinator(True)
    co.data.supply.cfg["national_active_new_capacity_mw_by_kind"] = {"grid": 250}
    # Construct after updating inputs, as production does.
    co = Coordinator(co.data, co.learning)
    assert co.partition.separable_groups == []
    assert co.separable_solve_count == 0


def test_batch_subset_filters_old_bridge_state_and_cohorts():
    co = _coordinator(False)
    first = BatchWindow(co, 2030, pd.DataFrame(), {}, {}, 2, no_new_orders=True).solve()
    first.record_dispatch([2030])
    restricted = BatchWindow(co, 2031, pd.DataFrame(), {}, {}, 2, no_new_orders=True, clusters=["c1"])
    assert restricted.data.clusters == ["c1"]
    assert set(restricted.data.supply.cohorts) == {"c1"}
    assert {r["cluster_id"] for r in restricted.bridge.assets.values()} == {"c1"}
    assert co.data.clusters == ["c1", "c2"]


def test_counterfactual_and_separable_trajectories_reused_across_runs(tmp_path, monkeypatch):
    first = _coordinator(True)
    first.data.params.cfg["run_cache_dir"] = str(tmp_path)
    reference = first.run()
    second = _coordinator(True)
    second.data.params.cfg["run_cache_dir"] = str(tmp_path)

    def unexpected_baseline():
        raise AssertionError("cached counterfactual should avoid another baseline run")

    monkeypatch.setattr(second, "baseline", unexpected_baseline)
    candidate = second.run()
    assert second.counterfactual_cache_hit
    assert second.separable_cache_hits == 1
    assert second.separable_solve_count == 0
    _equivalent(reference, candidate)


def test_independent_state_change_rejects_cached_trajectory():
    co = _coordinator(True)
    co._prepare_separable()
    block = next(iter(co._separable_runs.values()))
    co.records.bridge_investments.append(dict(block.bridge_investments[0], mw=123))
    with pytest.raises(RuntimeError, match="independent supply state changed"):
        co._merge_separable(2030, 0)


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
@pytest.mark.parametrize("objective", ["private_cost", "resource_net_of_service_value"])
def test_coupled_solver_keeps_independent_objective_constant(engine, objective):
    co = _coordinator(True, engine=engine, objective=objective)
    co._prepare_separable()
    window = BatchWindow(co, 2030, pd.DataFrame(), {}, {}, 2,
                         no_new_orders=True, clusters=co.partition.coupled).solve()
    offset = sum(r["objective_usd"] for block in co._separable_runs.values()
                 for r in block.solves if r["year"] == 2030)
    assert offset > 0
    assert window.objective_offset_usd == offset
    # The solve record subtracts the independent constant from the actual
    # optimizer objective. This checks the full objective without relying on
    # the Pyomo-only `window.model.obj` accessor.
    assert co.records.solves[-1]["objective_usd"] + offset == pytest.approx(
        window.value(window.objective_expr) * 1e6 + offset, rel=1e-12)
    # The aggregation step will add the contribution once to this local ledger.
    assert co.records.solves[-1]["objective_usd"] == pytest.approx(window.value(window.objective_expr) * 1e6)


@pytest.mark.parametrize("status,gap", [("time_limit", None), ("optimal", .01), ("optimal", float("nan"))])
def test_nonoptimal_independent_child_fails_before_cache_write(tmp_path, monkeypatch, status, gap):
    co = _coordinator(True)
    co._prepare_separable()
    block = deepcopy(next(iter(co._separable_runs.values())))
    block.solves[-1].update(status=status, mip_gap=gap)
    co._separable_runs.clear()
    co._separable_prepared = False
    co.data.params.cfg["run_cache_dir"] = str(tmp_path)
    monkeypatch.setattr(Coordinator, "run", lambda child: block)
    with pytest.raises(RuntimeError, match="independent supply.*optimal"):
        co._prepare_separable()
    assert not list(tmp_path.glob("*.json"))
    assert not co._separable_prepared


@pytest.mark.parametrize("corruption", ["empty", "missing_payload", "missing_ledger", "missing_year",
                                        "bad_row", "missing_forecast_year", "time_limit"])
def test_invalid_independent_cache_is_a_miss(tmp_path, corruption):
    co = _coordinator(True)
    co.data.params.cfg["run_cache_dir"] = str(tmp_path)
    co._prepare_separable()
    group = tuple(co.partition.separable_groups[0])
    key = co._run_cache.entry_key(co._run_fingerprint, kind="separable_trajectory", scope=repr(group))
    payload = co._run_cache.get(key)
    if corruption == "empty":
        payload = []
    elif corruption == "missing_payload":
        payload = [{}]
    elif corruption == "missing_ledger":
        del payload[0]["ledgers"]["bridge_investments"]
    elif corruption == "missing_year":
        payload[0]["ledgers"]["solves"].pop()
    elif corruption == "bad_row":
        payload[0]["ledgers"]["bridge_investments"][0] = {}
    elif corruption == "missing_forecast_year":
        payload[0]["ledgers"]["window_costs"].pop()
    else:
        payload[0]["ledgers"]["solves"][-1]["status"] = "time_limit"
    co._run_cache.put(key, payload)
    candidate = Coordinator(co.data, co.learning)
    candidate._prepare_separable()
    assert candidate.separable_cache_hits == 0
    assert candidate.separable_solve_count == 2
    assert all(row["status"] == "optimal" for block in candidate._separable_runs.values() for row in block.solves)


def test_all_independent_merge_checks_every_block_before_mutating_ledgers():
    co = _coordinator(True, edges=False)
    co._prepare_separable()
    blocks = list(co._separable_runs.values())
    blocks[-1].solves[0]["status"] = "time_limit"
    with pytest.raises(RuntimeError, match="independent supply.*optimal"):
        co._merge_separable(2030, 0)
    assert co.records.solves == []
    assert co.records.bridge_investments == []


def test_independent_offset_rejects_nonoptimal_block():
    co = _coordinator(True)
    co._prepare_separable()
    block = next(iter(co._separable_runs.values()))
    block.solves[0]["status"] = "time_limit"
    with pytest.raises(RuntimeError, match="independent supply.*optimal"):
        BatchWindow(co, 2030, pd.DataFrame(), {}, {}, 2,
                    no_new_orders=True, clusters=co.partition.coupled)


def test_merging_optimal_blocks_preserves_coupled_time_limit_and_full_objective_gap():
    co = _coordinator(True)
    co._prepare_separable()
    block = next(iter(co._separable_runs.values()))
    co.records.solves.append(dict(block.solves[0], status="time_limit", mip_gap=.125))
    co._merge_separable(2030, 0)
    assert co.records.solves[0]["status"] == "time_limit"
    assert co.records.solves[0]["mip_gap"] == .125


@pytest.mark.parametrize("corruption", ["empty", "missing_payload", "legacy_rows", "missing_row", "time_limit"])
def test_invalid_counterfactual_cache_is_a_miss(tmp_path, monkeypatch, corruption):
    co = _coordinator(False)
    baseline = co.baseline()
    co.data.params.cfg["run_cache_dir"] = str(tmp_path)
    co._prepare_run_cache()
    payload = [{"rows": deepcopy(baseline.buyer_counterfactual), "solves": deepcopy(baseline.solves)}]
    if corruption == "empty":
        payload = []
    elif corruption == "missing_payload":
        payload = [{}]
    elif corruption == "legacy_rows":
        payload = payload[0]["rows"]
    elif corruption == "missing_row":
        payload[0]["rows"].pop()
    else:
        payload[0]["solves"][-1]["status"] = "time_limit"
    co._run_cache.put(co._run_cache.entry_key(co._run_fingerprint), payload)
    calls = []
    monkeypatch.setattr(co, "baseline", lambda: (calls.append(True), baseline)[1])
    monkeypatch.setattr(co, "_decision_batch", lambda *a, **k: None)
    co.run()
    assert calls == [True]
    assert not co.counterfactual_cache_hit
    assert co.records.buyer_counterfactual == baseline.buyer_counterfactual


def test_nonoptimal_counterfactual_is_reported_but_not_cached(tmp_path, monkeypatch):
    co = _coordinator(False)
    baseline = co.baseline()
    baseline.solves[-1]["status"] = "time_limit"
    co.data.params.cfg["run_cache_dir"] = str(tmp_path)
    monkeypatch.setattr(co, "baseline", lambda: baseline)
    monkeypatch.setattr(co, "_decision_batch", lambda *a, **k: None)
    co.run()
    assert co.records.buyer_counterfactual == baseline.buyer_counterfactual
    assert not list(tmp_path.glob("*.json"))


def test_independent_children_use_private_single_thread_settings(monkeypatch):
    co = _coordinator(True)
    co.data.params.cfg["solver"]["threads"] = 8
    original = Coordinator.run
    settings = []

    def inspect(child):
        settings.append(child.data.params.cfg["solver"]["threads"])
        assert child.data.supply.p is child.data.params
        return original(child)

    monkeypatch.setattr(Coordinator, "run", inspect)
    co._prepare_separable()
    assert settings == [1]
    assert co.data.params.cfg["solver"]["threads"] == 8


def test_exact_matrix_window_reuse_reduces_real_solver_calls_without_changing_ledgers(monkeypatch):
    from smr_dc_learning.integrated import solver

    original = solver.solve_matrix
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver, "solve_matrix", counted)
    reference_co = _coordinator(False, engine="matrix")
    reference_co.data.params.cfg["same_window_cache"] = False
    reference = reference_co.run()
    reference_count = len(calls)
    calls.clear()
    co = _coordinator(False, engine="matrix")
    co.data.params.cfg["same_window_cache"] = True
    candidate = co.run()
    assert reference_count == 6 and len(calls) == 5
    assert co.same_window_cache_hits == 1
    # First-year candidate-free models match exactly; second-year SMR state
    # changes the model, so its inner baseline must be solved again.
    assert [row["year"] for row in candidate.solves if row.get("solution_cache_hit")] == [2030]
    _equivalent(reference, candidate)

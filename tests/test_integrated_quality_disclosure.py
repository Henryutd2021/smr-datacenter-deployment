"""Accepted incumbents retain their quality metadata through reporting and MC."""

import json
import importlib.util
import sys
from dataclasses import replace

import pandas as pd
import pytest

from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import monte_carlo as mc
from smr_dc_learning.integrated import suite
from smr_dc_learning.integrated import solver as sv
from tests.test_integrated_ledger_repairs import fixture
from tests.test_integrated_mc_repairs import prior_subset


def mixed_solves():
    return pd.DataFrame([
        dict(year=2030, status="optimal", mip_gap=0., objective_usd=2., objective_mode="private_cost"),
        dict(year=2030, status="time_limit", mip_gap=0.25, objective_usd=3., objective_mode="private_cost"),
    ])


def test_headline_discloses_nonoptimal_recorded_solves_and_gap():
    records, data = fixture()
    records.solves = mixed_solves().to_dict("records")
    head = lg.headline(lg.build_ledgers(records, data, "quality"), data)
    assert head["solver_quality"] == "nonoptimal"
    assert head["solver_quality_scope"] == "recorded_window_solves"
    assert head["solver_records"] == 2
    assert head["nonoptimal_solves"] == 1
    assert head["solver_statuses"] == "optimal|time_limit"
    assert head["max_mip_gap"] == 0.25


@pytest.mark.parametrize("records, quality, count", [
    ([], "unrecorded", 0),
    ([dict(status="optimal")], "optimal", 0),  # LPs need not report a MIP gap.
    ([dict(status=None)], "unknown", 1),
    ([dict(status="time_limit", mip_gap=float("inf"))], "nonoptimal", 1),
])
def test_missing_and_infinite_quality_evidence_is_not_fabricated(records, quality, count):
    result = lg.solver_quality(pd.DataFrame(records))
    assert result["solver_quality"] == quality
    assert result["nonoptimal_solves"] == count
    assert result["max_mip_gap"] is None
    assert result["mip_gap_infinite"] == any(r.get("mip_gap") == float("inf") for r in records)
    json.dumps(result, allow_nan=False)


def test_suite_audit_recomputes_quality_from_saved_solves(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps(dict(
        objective="private_cost", simulated_years=[2030, 2030], solver_quality="optimal",
        max_mip_gap=0., nonoptimal_solves=0)))
    (tmp_path / "run_meta.json").write_text(json.dumps(dict(model=dict(objective="private_cost"))))
    for name in ("anchor_demand_by_cluster_year", "coalition_ledger", "policy_ledger"):
        pd.DataFrame(dict(year=[2030])).to_csv(tmp_path / f"{name}.csv", index=False)
    for name in ("deployment_by_site_design_year", "buyer_bill_ledger", "manufacturer_orderbook",
                 "grid_delivery_constraints", "learning_clock", "window_costs", "objective_audit"):
        (tmp_path / f"{name}.csv").write_text("year\n2030\n")
    mixed_solves().to_csv(tmp_path / "solves.csv", index=False)
    head, limited = suite._audit_run(tmp_path, "private_cost", dict(model=dict(start_year=2030, decision_years=1)))
    assert limited == head["nonoptimal_solves"] == 1
    assert head["solver_quality"] == "nonoptimal"
    assert head["max_mip_gap"] == 0.25


def test_quality_metadata_does_not_change_mc_metrics_or_sample_acceptance():
    table = prior_subset("wacc")
    draws = table.sample(2, 7)
    baseline = pd.DataFrame([
        dict(draw_id=1, policy_case="A", run_status="completed", gwe_ordered=1.,
             commercialization_success_no_project_support=True),
        dict(draw_id=2, policy_case="A", run_status="completed", gwe_ordered=0.,
             commercialization_success_no_project_support=False),
    ])
    qualities = [lg.solver_quality(mixed_solves()), lg.solver_quality(mixed_solves().iloc[:1])]
    disclosed = pd.concat([baseline, pd.DataFrame(qualities)], axis=1)
    config = dict(stage="full", policy_cases=["A"])
    before = mc.summarize(baseline, draws, config, [], table)
    after = mc.summarize(disclosed, draws, config, [], table)
    assert after["policy_success_probability"].iloc[0].success_probability == 0.5
    for key in before:
        pd.testing.assert_frame_equal(before[key], after[key])


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
def test_real_incumbent_disclosure_reaches_full_mc_without_changing_orders(tmp_path, monkeypatch, engine):
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    cfg = tiny_cfg(engine=engine, decision_years=1, lookahead_years=0)
    tables = dict(tiny_tables(outside_price=400.), dir=tmp_path)
    cases = mc.validate_policy_cases(dict(policy_cases=["P1_no_support"]))
    args = (cfg, tables, pd.Series(dict(draw_id=1, draw_kind="sample")), "P1_no_support",
            {}, tmp_path / "optimal", cases, 1)
    optimal = mc._full_job(args)
    assert optimal["run_status"] == "completed", optimal
    original = getattr(sv, "solve_" + engine)

    def limited(*args, **kwargs):
        # The real backend supplies the feasible vector; inject only termination
        # metadata so the acceptance/propagation path is deterministic.
        result = original(*args, **kwargs)
        assert result.n_solutions > 0
        return replace(result, status="time_limit", mip_gap=0.25)

    monkeypatch.setattr(sv, "solve_" + engine, limited)
    nonoptimal = mc._full_job((*args[:5], tmp_path / "limited", *args[6:]))
    assert nonoptimal["run_status"] == "completed", nonoptimal
    assert nonoptimal["solver_quality"] == "nonoptimal"
    assert nonoptimal["solver_statuses"] == "time_limit"
    assert nonoptimal["nonoptimal_solves"] == nonoptimal["solver_records"] > 0
    assert nonoptimal["max_mip_gap"] == 0.25
    for name in optimal.keys() - lg.SOLVER_QUALITY_FIELDS - {"wall_s"}:
        assert nonoptimal[name] == optimal[name], name
    for name in ("deployment_by_site_design_year", "policy_ledger", "anchor_demand_by_cluster_year"):
        relative = f"draw0001_P1_no_support/{name}.csv"
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "optimal" / relative),
                                      pd.read_csv(tmp_path / "limited" / relative))


def test_suite_quality_is_separate_from_completed_and_keeps_gap_evidence():
    head = lg.solver_quality(mixed_solves())
    result = suite._suite_solver_quality([dict(run_status="completed", headline=head)], complete=True)
    assert result["solver_quality"] == "nonoptimal"
    assert result["max_mip_gap"] == 0.25
    assert result["solver_statuses"] == "optimal|time_limit"
    assert suite._suite_solver_quality([], complete=False)["solver_quality"] == "unknown"


def test_suite_mc_executor_transports_quality_fields(tmp_path, monkeypatch):
    head = lg.solver_quality(mixed_solves())
    task_id = "monte_carlo/runs/draw0001_P1_no_support"
    task = dict(task_id=task_id, overrides={})
    row = dict(headline=head, draw_id=1, policy_case="P1_no_support", run_status="completed")
    monkeypatch.setattr(suite, "_execute_tasks", lambda *args: [row])
    executor = suite._MCExecutor(dict(objective="private_cost"), [task])
    job = ({}, {}, pd.Series(dict(draw_id=1, draw_kind="sample")), "P1_no_support",
           dict(objective="private_cost"), tmp_path, {}, 1)
    actual = executor(mc._full_job, [job], 1, lambda _: None)[0]
    assert actual["run_status"] == "completed"
    for field in lg.SOLVER_QUALITY_FIELDS:
        assert actual[field] == head[field]


@pytest.mark.parametrize("stage", ["full", "screening"])
def test_unknown_mc_policy_fails_before_sampling_or_output_creation(tmp_path, monkeypatch, stage):
    from tests.test_integrated_model import tiny_cfg

    def no_prior_loading(*args, **kwargs):
        pytest.fail("invalid policy reached prior loading / sampling")

    monkeypatch.setattr(mc, "runtime_priors", no_prior_loading)
    target = tmp_path / "invalid"
    with pytest.raises(ValueError, match="unknown.*policy.*P0_typo"):
        mc.run_monte_carlo(tiny_cfg(), dict(policy_cases=["P0_typo"], stage=stage, n_draws=1, seed=7),
                           dict(dir=tmp_path), target)
    assert not target.exists()


def test_mc_cli_rejects_unknown_policy_before_loading_inputs(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_integrated_mc_quality_test", mc.ROOT / "scripts/run_integrated_mc.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def no_input_loading(*args, **kwargs):
        pytest.fail("invalid CLI policy reached input loading")

    monkeypatch.setattr(script.runner, "load_tables", no_input_loading)
    monkeypatch.setattr(sys, "argv", ["run_integrated_mc.py", "--policy-cases", "P0_typo"])
    with pytest.raises(ValueError, match="unknown.*policy.*P0_typo"):
        script.main()

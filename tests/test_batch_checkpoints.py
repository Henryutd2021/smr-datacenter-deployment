"""Batch entrypoints retain committed years without changing their default execution."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from smr_dc_learning.integrated import ROOT, monte_carlo as mc, policy, runner, suite
from smr_dc_learning.integrated.coordination import Coordinator
from tests.test_integrated_model import tiny_cfg
from tests.test_integrated_planner import _two_module_tables
from tests.test_integrated_mc_repairs import prior_subset


def task(policy_id="P0_48e", family="policies", draw_id=None):
    name = (f"monte_carlo/runs/draw{draw_id:04d}_{policy_id}" if family == "monte_carlo"
            else f"policies/{policy_id}")
    return dict(task_id=name, relative_dir=name, family=family, policy_id=policy_id,
                draw_id=draw_id, overrides={"objective": "private_cost"})


def task_context(tmp_path, *, enabled=False):
    cfg = tiny_cfg(objective="private_cost", engine="matrix", decision_years=2,
                   manufacturing_limits={"ipwr77": 1}, manufacturing_growth=0.)
    return dict(out_dir=str(tmp_path), fingerprint="one-scientific-identity", threads=1,
                config=cfg, objective="private_cost", tables=_two_module_tables(),
                policy_cases=policy.load_policy_cases(ROOT/"config/integrated/policy_cases.yaml"),
                annual_checkpoints=enabled)


@pytest.mark.parametrize("enabled", [False, True])
def test_suite_checkpoint_is_opt_in_stable_and_separate_from_attempts(tmp_path, monkeypatch, enabled):
    context = task_context(tmp_path, enabled=enabled)
    monkeypatch.setattr(suite, "_CONTEXT", context)
    calls = []

    def stop(*args, **kwargs):
        calls.append(kwargs)
        if enabled:
            directory = kwargs["checkpoint_dir"]
            assert directory.parent == tmp_path/".checkpoints"
            assert directory not in kwargs["out_dir"].parents
            directory.mkdir(parents=True, exist_ok=True)
            (directory/"checkpoint.json").write_text("preserve and attempt resume")
        raise RuntimeError("isolated task interruption")

    monkeypatch.setattr(runner, "run_case", stop)
    for _ in range(2):
        assert suite._run_task(task())["run_status"] == "failed"
    assert calls[0]["out_dir"] != calls[1]["out_dir"]
    if enabled:
        assert calls[0]["checkpoint_dir"] == calls[1]["checkpoint_dir"]
        assert [call["resume"] for call in calls] == [False, True]
        suite._run_task(task("P1_no_support"))
        assert calls[-1]["checkpoint_dir"] != calls[0]["checkpoint_dir"]
    else:
        assert all("checkpoint_dir" not in call and "resume" not in call for call in calls)
        assert not (tmp_path/".checkpoints").exists()


def test_suite_mc_dispatch_retains_annual_flag(tmp_path, monkeypatch):
    context = task_context(tmp_path, enabled=True)
    target = task(family="monte_carlo", draw_id=1)
    calls = []

    def execute(tasks, used_context, workers, log):
        calls.append(used_context["annual_checkpoints"])
        return [dict(task_id=t["task_id"], headline={}, draw_id=1, policy_case="P0_48e",
                     run_status="completed") for t in tasks]

    monkeypatch.setattr(suite, "_execute_tasks", execute)
    executor = suite._MCExecutor(context, [target])
    executor(mc._full_job, [(None, None, pd.Series(dict(draw_id=1, draw_kind="sampled")),
                           "P0_48e", {"objective": "private_cost"})], 1, None)
    assert calls == [True]


def settings_and_tables(tmp_path):
    inputs = tmp_path/"inputs"
    inputs.mkdir()
    prior_subset("foak_escalation").to_frame().to_csv(inputs/"uncertainty_priors.csv", index=False)
    tables = dict(_two_module_tables(), dir=inputs)
    settings = dict(seed=71, n_draws=1, workers=1, solver_threads=1, stage="full",
                    policy_cases=["P0_48e", "P1_no_support"], prior_source="csv",
                    parameter_ids=["foak_escalation"])
    return settings, tables


@pytest.mark.parametrize("enabled", [False, True])
def test_mc_jobs_have_independent_stable_checkpoints_and_same_draws(tmp_path, monkeypatch, enabled):
    settings, tables = settings_and_tables(tmp_path)
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        if enabled:
            directory = kwargs["checkpoint_dir"]
            assert directory.parent == tmp_path/"mc/.checkpoints"
            directory.mkdir(parents=True, exist_ok=True)
            (directory/"checkpoint.json").write_text("manifest")
        return {"headline": {}}

    monkeypatch.setattr(runner, "run_case", run)
    for attempt in range(2):
        res = mc.run_monte_carlo(tiny_cfg(), settings, tables, tmp_path/"mc",
                                 activity=False, log=None, annual_checkpoints=enabled)
        assert res["results"].run_status.eq("completed").all()
        assert res["draws"].draw_id.tolist() == [0, 1]
    if enabled:
        paths = [c["checkpoint_dir"] for c in calls]
        assert len(set(paths[:4])) == 4 and paths[:4] == paths[4:]
        assert [c["resume"] for c in calls] == [False]*4 + [True]*4
    else:
        assert all("checkpoint_dir" not in call and "resume" not in call for call in calls)
        assert not (tmp_path/"mc/.checkpoints").exists()


def test_screening_annual_checkpoint_request_fails_before_output_mutation(tmp_path):
    target = tmp_path/"out"
    with pytest.raises(ValueError, match="full"):
        mc.run_monte_carlo(tiny_cfg(), {"stage": "screening"}, {}, target, annual_checkpoints=True)
    assert not target.exists()


def test_suite_corrupt_manifest_is_a_failed_task_without_fresh_solves(tmp_path, monkeypatch):
    import hashlib

    context = task_context(tmp_path, enabled=True)
    monkeypatch.setattr(suite, "_CONTEXT", context)
    token = hashlib.sha256(task()["task_id"].encode()).hexdigest()[:20]
    directory = tmp_path/".checkpoints"/token
    directory.mkdir(parents=True)
    manifest = directory/"checkpoint.json"
    manifest.write_text("{truncated")
    monkeypatch.setattr(Coordinator, "_decision_batch", lambda *a, **k: pytest.fail("must not restart"))
    result = suite._run_task(task())
    assert result["run_status"] == "failed" and "checkpoint" in result["error_message"].lower()
    assert manifest.read_text() == "{truncated"
    assert not (tmp_path/task()["relative_dir"]).exists()


def csv_ledgers_equal(reference, resumed):
    a, b = sorted(reference.glob("*.csv")), sorted(resumed.glob("*.csv"))
    assert [p.name for p in a] == [p.name for p in b]
    for path_a, path_b in zip(a, b):
        try:
            before, after = pd.read_csv(path_a), pd.read_csv(path_b)
        except pd.errors.EmptyDataError:
            assert path_a.read_bytes() == path_b.read_bytes()
            continue
        pd.testing.assert_frame_equal(before.drop(columns="wall_s", errors="ignore"),
                                      after.drop(columns="wall_s", errors="ignore"), check_exact=True,
                                      obj=path_a.name)


@pytest.mark.parametrize("kind", ["suite", "mc"])
def test_real_gurobi_positive_orders_interrupt_and_automatically_resume(tmp_path, monkeypatch, kind):
    context = task_context(tmp_path/"retry", enabled=True)
    cfg, tables = context["config"], context["tables"]
    calls = []
    original = Coordinator._decision_batch
    interrupt = False

    def year(co, batch, **kwargs):
        if interrupt and batch[0] == 2031:
            raise RuntimeError("interrupted after a committed positive order")
        calls.append(batch[0])
        return original(co, batch, **kwargs)

    monkeypatch.setattr(Coordinator, "_decision_batch", year)
    if kind == "suite":
        context["out_dir"] = str(tmp_path/"continuous")
        monkeypatch.setattr(suite, "_CONTEXT", context)
        assert suite._run_task(task())["run_status"] == "completed"
        continuous = Path(context["out_dir"])/task()["relative_dir"]
        context["out_dir"] = str(tmp_path/"retry")

        def execute():
            return suite._run_task(task())

        resumed = Path(context["out_dir"])/task()["relative_dir"]
        checkpoints = Path(context["out_dir"])/".checkpoints"
    else:
        row = pd.Series(dict(draw_id=1, draw_kind="sampled", foak_escalation=0.))
        job = (cfg, tables, row, "P0_48e", {}, tmp_path/"continuous/runs", context["policy_cases"], 1)
        assert mc._full_job(job)["run_status"] == "completed"
        continuous = tmp_path/"continuous/runs/draw0001_P0_48e"
        checkpoints = tmp_path/"retry/.checkpoints"
        job = (*job[:5], tmp_path/"retry/runs", *job[6:], checkpoints)

        def execute():
            return mc._full_job(job)

        resumed = tmp_path/"retry/runs/draw0001_P0_48e"
    interrupt = True
    assert execute()["run_status"] == "failed"
    manifest = next(checkpoints.glob("*/checkpoint.json"))
    assert json.loads(manifest.read_text())["payload"]["next_index"] == 1
    interrupt = False
    calls.clear()
    result = execute()
    assert result["run_status"] == "completed", result.get("error_message", result)
    assert calls == [2031]
    meta = json.loads((resumed/"run_meta.json").read_text())
    assert meta["checkpoint"]["resumed"] is True and meta["checkpoint"]["restored_years"] == 1
    commitments = pd.read_csv(resumed/"deployment_by_site_design_year.csv")
    assert commitments.order_year.tolist() == [2030, 2031]
    assert commitments.modules.sum() == 2
    assert meta["model"]["solver"]["name"] == "gurobi"
    assert meta["model"]["solver"]["threads"] == 1
    csv_ledgers_equal(continuous, resumed)


@pytest.mark.parametrize("problem", ["truncated", "mismatch", "broken_symlink"])
def test_mc_rejects_invalid_checkpoint_without_solving_or_replacing_it(tmp_path, monkeypatch, problem):
    context = task_context(tmp_path)
    row = pd.Series(dict(draw_id=1, draw_kind="sampled", foak_escalation=0.))
    job = (context["config"], context["tables"], row, "P0_48e", {}, tmp_path/"runs",
           context["policy_cases"], 1, tmp_path/".checkpoints")
    result = mc._full_job(job)
    assert result["run_status"] == "completed", result.get("error_message", result)
    manifest = next((tmp_path/".checkpoints").glob("*/checkpoint.json"))
    if problem == "truncated":
        manifest.write_text("{truncated")
    elif problem == "mismatch":
        job = (*job[:4], {"wacc": .099}, *job[5:])
    else:
        manifest.unlink()
        manifest.symlink_to(tmp_path/"missing_manifest")
    before = None if manifest.is_symlink() else manifest.read_bytes()
    monkeypatch.setattr(Coordinator, "_decision_batch", lambda *a, **k: pytest.fail("must not restart"))
    result = mc._full_job(job)
    assert result["run_status"] == "failed" and "checkpoint" in result["error_message"].lower()
    assert manifest.is_symlink() if problem == "broken_symlink" else manifest.read_bytes() == before


def test_suite_cli_transports_annual_flag_and_keeps_default_off(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(suite, "run_suite", lambda *a, **k: calls.append(k) or {"status": "completed"})
    for argv in ([], ["--annual-checkpoints"]):
        assert suite.main("private_cost", ["--output-root", str(tmp_path), *argv]) == 0
    assert [call["annual_checkpoints"] for call in calls] == [False, True]


def test_suite_api_passes_annual_flag_to_tasks_without_changing_the_plan(tmp_path, monkeypatch):
    from copy import deepcopy
    from tests.test_integrated_suite import small_suite

    plan, tables = small_suite(tmp_path, "private_cost")
    plan["tasks"] = [t for t in plan["tasks"] if t["family"] == "policies"]
    plan["counts"] = {"policies": 1, "matrix": 0, "frontier": 0, "monte_carlo": 0, "total": 1}
    before = deepcopy(plan)
    calls = []

    def stop(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("test stops before optimization")

    monkeypatch.setattr(runner, "run_case", stop)
    report = suite.run_suite(plan, tables=tables, output_root=tmp_path/"out", workers=1,
                             annual_checkpoints=True, log=lambda _: None)
    assert report["annual_checkpoints"] is True and report["failed"] == 1
    assert calls[0]["checkpoint_dir"].parent == tmp_path/"out/private_cost/.checkpoints"
    assert plan == before


@pytest.mark.parametrize("enabled", [False, True])
def test_mc_cli_transports_annual_flag(monkeypatch, enabled):
    spec = importlib.util.spec_from_file_location("mc_checkpoint_cli", ROOT/"scripts/run_integrated_mc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from smr_dc_learning.integrated import demand
    monkeypatch.setattr(demand, "load_config", lambda _: tiny_cfg())
    monkeypatch.setattr(module, "_guarded_outputs", lambda *a: nullcontext())
    monkeypatch.setattr(runner, "load_tables", lambda _: {})
    calls = []
    empty = {name: pd.DataFrame() for name in ("policy_comparison_quantiles", "policy_success_probability",
                                              "sensitivity_rank", "policy_paired_comparison")}
    monkeypatch.setattr(mc, "run_monte_carlo", lambda *a, **k: calls.append(k) or empty)
    monkeypatch.setattr(sys, "argv", ["run_integrated_mc.py", "--stage", "full",
                                      *(["--annual-checkpoints"] if enabled else [])])
    module.main()
    assert calls[0]["annual_checkpoints"] is enabled

"""Admission, sequential defaults and bounded dispatch at public run entry points."""
import copy
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager

import pandas as pd
import pytest

from smr_dc_learning.integrated import demand, experiments, monte_carlo as mc, params as P, priors as pr, resources, runner
from tests.test_integrated_model import ROOT, tiny_cfg, tiny_tables


class RecordingGuard:
    def __init__(self):
        self.checks = 0

    def check(self):
        self.checks += 1

    def set_output_dir(self, output_dir):
        pass


def install_guard(monkeypatch, *, reject=False):
    events = []
    guard = RecordingGuard()

    @contextmanager
    def enter(settings, output_dir=None):
        events.append(("guard", copy.deepcopy(settings), output_dir))
        if reject:
            raise RuntimeError("admission rejected")
        yield guard
        events.append(("exit",))

    monkeypatch.setattr(resources, "run_guard", enter)
    return events, guard


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script_name", ["run_integrated_model", "run_integrated_mc", "run_integrated_experiments"])
@pytest.mark.parametrize("reject", [False, True])
def test_cli_guards_effective_overrides_before_loading_tables(monkeypatch, tmp_path, script_name, reject):
    script = load_script(script_name)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    cfg = tiny_cfg()
    cfg["model"]["solver"].update(run_memory_gb=180, memory_reserve_gb=100)
    monkeypatch.setattr(demand, "load_config", lambda path: cfg)
    monkeypatch.setattr(P, "load_yaml", lambda path: {"n_draws": 1, "seed": 1, "stage": "full", "workers": 1})
    monkeypatch.setattr(experiments, "load_experiments", lambda path: {"experiments": {}})
    events, _ = install_guard(monkeypatch, reject=reject)

    def tables(config):
        assert events and events[0][0] == "guard"
        events.append(("tables",))
        return {}

    monkeypatch.setattr(runner, "load_tables", tables)
    monkeypatch.setattr(runner, "run_case", lambda *args, **kwargs: {"wall_seconds": 0, "headline": {}})
    monkeypatch.setattr(mc, "run_monte_carlo", lambda *args, **kwargs: {
        key: pd.DataFrame() for key in ("policy_comparison_quantiles", "policy_success_probability", "sensitivity_rank", "policy_paired_comparison")})

    def matrix(*args, **kwargs):
        assert kwargs["workers"] == 1
        return pd.DataFrame()

    monkeypatch.setattr(experiments, "run_matrix", matrix)
    monkeypatch.setattr(sys, "argv", [script_name, "--policy", "P1_no_support"] if script_name == "run_integrated_model" else [script_name])
    monkeypatch.setattr(sys, "argv", sys.argv + ["--set", "solver.run_memory_gb=12", "--set", "solver.memory_reserve_gb=7"])
    if reject:
        with pytest.raises(RuntimeError, match="admission rejected"):
            script.main()
        assert len(events) == 1
    else:
        script.main()
        assert [event[0] for event in events] == ["guard", "tables", "exit"]
    assert events[0][1]["run_memory_gb"] == 12
    assert events[0][1]["memory_reserve_gb"] == 7


@pytest.mark.parametrize("explicit_threads,expected_request", [(None, None), (3, 3)])
def test_model_cli_resolves_solver_threads_inside_guard_before_loading(monkeypatch, tmp_path, explicit_threads, expected_request):
    from smr_dc_learning.integrated import solver as sv

    script = load_script("run_integrated_model")
    monkeypatch.setattr(script, "ROOT", tmp_path)
    cfg = tiny_cfg()
    cfg["model"]["solver"].update(threads=0, run_memory_gb=12, memory_limit_gb=20)
    monkeypatch.setattr(demand, "load_config", lambda path: cfg)
    events, _ = install_guard(monkeypatch)

    def sizing(workers, **kwargs):
        assert events[0][0] == "guard"
        assert workers == 1 and kwargs["threads"] == expected_request
        assert kwargs["memory_limit_gb"] == 20
        events.append(("sizing",))
        return 1, 3 if explicit_threads else 64

    def tables(config):
        assert [event[0] for event in events] == ["guard", "sizing"]
        return {}

    def case(*args, **kwargs):
        assert kwargs["overrides"]["solver"]["threads"] == (3 if explicit_threads else 64)
        return {"wall_seconds": 0, "headline": {}}

    monkeypatch.setattr(sv, "size_fan_out", sizing)
    monkeypatch.setattr(runner, "load_tables", tables)
    monkeypatch.setattr(runner, "run_case", case)
    argv = ["run_integrated_model", "--policy", "P1_no_support"]
    if explicit_threads:
        argv.extend(["--threads", str(explicit_threads)])
    monkeypatch.setattr(sys, "argv", argv)
    script.main()


def no_pool(*args, **kwargs):
    raise AssertionError("one worker must not construct a process pool")


def mc_inputs(tmp_path, stage="full"):
    priors = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    priors.priors = priors.priors[priors.priors.parameter_id.eq("wacc")].copy()
    priors.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    settings = dict(seed=71, n_draws=1, stage=stage, policy_cases=["P1_no_support"],
                    prior_source="csv", parameter_ids=["wacc"])
    return dict(tiny_tables(), dir=tmp_path), settings


@pytest.mark.parametrize("stage", ["screening", "full"])
def test_mc_default_executes_tiny_jobs_without_pool(monkeypatch, tmp_path, stage):
    monkeypatch.setattr(experiments, "ProcessPoolExecutor", no_pool)
    monkeypatch.setattr(mc, "ProcessPoolExecutor", no_pool)
    events, guard = install_guard(monkeypatch)
    tables, settings = mc_inputs(tmp_path, stage)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "execution_failure.json").write_text('{"run_status": "aborted"}')
    result = mc.run_monte_carlo(tiny_cfg(decision_years=1, lookahead_years=2), settings, tables,
                                tmp_path / "out", activity=False, log=None)
    assert result["results"].run_status.tolist() == ["completed", "completed"]
    assert guard.checks >= 2
    assert [event[0] for event in events] == ["guard", "exit"]
    assert json.loads((tmp_path / "out" / "mc_meta.json").read_text())["workers"] == 1
    assert not (tmp_path / "out" / "execution_failure.json").exists()


def test_matrix_default_executes_tiny_cells_without_pool(monkeypatch, tmp_path):
    monkeypatch.setattr(experiments, "ProcessPoolExecutor", no_pool)
    events, guard = install_guard(monkeypatch)
    (tmp_path / "execution_failure.json").write_text('{"run_status": "aborted"}')
    spec = {"experiments": {"A": {"cells": {"baseline": {"smr_allowed": False}}}}}
    result = experiments.run_matrix(tiny_cfg(decision_years=1, lookahead_years=2), tiny_tables(), spec,
                                    tmp_path, log=None)
    assert result.cell.tolist() == ["baseline"]
    assert guard.checks >= 1
    assert [event[0] for event in events] == ["guard", "exit"]
    assert not (tmp_path / "execution_failure.json").exists()


def test_bounded_dispatch_uses_spawn_and_retains_worker_limit(monkeypatch):
    submitted, consumed, contexts = [], [], []

    class TrackedFuture(Future):
        def result(self, *args, **kwargs):
            consumed.append(self)
            return super().result(*args, **kwargs)

    class Pool:
        def __init__(self, max_workers, mp_context):
            contexts.append(mp_context.get_start_method())
            assert max_workers == 2

        def submit(self, worker, job):
            assert len(submitted) - len(consumed) < 2
            future = TrackedFuture()
            future.set_result(worker(job))
            submitted.append(future)
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(experiments, "ProcessPoolExecutor", Pool)
    result = list(experiments._iter_job_results(abs, list(range(-8, 0)), 2, RecordingGuard()))
    assert sorted(result) == list(range(1, 9))
    assert contexts == ["spawn"]


def test_explicit_spawn_dispatch_executes_small_jobs():
    assert sorted(experiments._iter_job_results(abs, [-1, -2, -3], 2, None)) == [1, 2, 3]


@pytest.mark.parametrize("abort", ["consumer_closed", "broken_pool"])
def test_aborted_pool_kills_term_ignoring_worker_without_unbounded_join(monkeypatch, abort):
    events = []

    class Guard:
        def stop_descendants(self):
            events.append("descendants")

    monkeypatch.setattr(resources, "current_guard", Guard)

    class Process:
        alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")
            self.alive = False

        def join(self, timeout):
            assert 0 <= timeout <= 2
            events.append("join")

    class Pool:
        def __init__(self, **kwargs):
            self._processes = {1: Process()}

        def submit(self, worker, job):
            future = Future()
            if abort == "broken_pool":
                future.set_exception(BrokenProcessPool("worker exited"))
            else:
                future.set_result(worker(job))
            return future

        def shutdown(self, *, wait, cancel_futures):
            assert wait is False and cancel_futures is True
            events.append("shutdown")

    monkeypatch.setattr(experiments, "ProcessPoolExecutor", Pool)
    jobs = experiments._iter_job_results(abs, [-1, -2, -3], 2, None)
    if abort == "broken_pool":
        with pytest.raises(BrokenProcessPool):
            next(jobs)
    else:
        next(jobs)
        jobs.close()
    assert events == ["descendants", "terminate", "join", "kill", "join", "shutdown"]


def test_abort_captures_actual_grandchild_without_monitor_sample(monkeypatch, tmp_path):
    monkeypatch.setattr(resources, "_lock_path", lambda: tmp_path / "lock")
    monkeypatch.setattr(resources, "memory_snapshot", lambda: resources.MemorySnapshot(500.0, None, 500.0))
    settings = dict(run_memory_gb=1, memory_reserve_gb=1, memory_limit_gb=400, memory_poll_s=600)
    child_pid = None
    worker = None

    class Process:
        def is_alive(self):
            return worker.poll() is None

        def terminate(self):
            worker.terminate()

        def kill(self):
            worker.kill()

        def join(self, timeout):
            try:
                worker.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass

    class Pool:
        _processes = {1: Process()}

        def shutdown(self, **kwargs):
            pass

    try:
        with resources.run_guard(settings) as guard:
            worker = subprocess.Popen([sys.executable, "-c", "import subprocess,sys; "
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                "print(p.pid,flush=True); p.wait()"], stdout=subprocess.PIPE, text=True)
            child_pid = int(worker.stdout.readline())
            assert child_pid not in guard._known
            experiments._abort_pool(Pool())
            child = resources._process(child_pid)
            assert child is None or child.state == "Z"
            assert worker.poll() is not None
    finally:
        if child_pid is not None:
            child = resources._process(child_pid)
            if child is not None and child.state != "Z":
                import os
                import signal
                os.kill(child_pid, signal.SIGKILL)
        if worker is not None and worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)


@pytest.mark.parametrize("entrypoint", ["matrix", "mc"])
def test_library_admission_rejects_before_jobs_or_prior_loading(monkeypatch, tmp_path, entrypoint):
    install_guard(monkeypatch, reject=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("admission must precede preparation and execution")

    monkeypatch.setattr(mc, "runtime_priors", unexpected)
    monkeypatch.setattr(experiments, "_cell_job", unexpected)
    with pytest.raises(RuntimeError, match="admission rejected"):
        if entrypoint == "matrix":
            experiments.run_matrix(tiny_cfg(), {}, {"experiments": {"A": {"cells": {"x": {}}}}}, tmp_path)
        else:
            mc.run_monte_carlo(tiny_cfg(), {"seed": 1, "n_draws": 1}, {}, tmp_path, activity=False)


@pytest.mark.parametrize("overrides", [{"batch_years": 5}, {"designs": ["lwr300"]}])
def test_matrix_rejects_removed_model_modes_before_creating_outputs(tmp_path, overrides):
    target = tmp_path / "invalid_matrix"
    with pytest.raises(ValueError, match=r"annual|ipwr77"):
        experiments.run_matrix(tiny_cfg(), {}, {"experiments": {}}, target, common_overrides=overrides)
    assert not target.exists()


def test_mc_broken_pool_aborts_and_saves_only_completed_rows(monkeypatch, tmp_path):
    tables, settings = mc_inputs(tmp_path)

    def broken_jobs(worker, jobs, workers, guard, on_error=None, executor_factory=None):
        yield dict(draw_id=0, policy_case="P1_no_support", run_status="completed", test_value=5)
        raise BrokenProcessPool("worker exited")

    monkeypatch.setattr(mc, "_iter_job_results", broken_jobs)
    install_guard(monkeypatch)
    with pytest.raises(BrokenProcessPool, match="worker exited"):
        mc.run_monte_carlo(tiny_cfg(decision_years=1), settings, tables, tmp_path / "out", workers=2, activity=False, log=None)
    partial = pd.read_csv(tmp_path / "out" / "draw_results.csv")
    assert partial.draw_id.tolist() == [0]
    assert partial.run_status.tolist() == ["completed"]
    failure = json.loads((tmp_path / "out" / "execution_failure.json").read_text())
    assert failure["error_type"] == "BrokenProcessPool"
    assert failure["completed_rows"] == 1


@pytest.mark.parametrize("entrypoint", ["matrix", "screening", "full"])
def test_effective_memory_settings_reach_fan_out(monkeypatch, tmp_path, entrypoint):
    from smr_dc_learning.integrated import solver as sv

    install_guard(monkeypatch)
    calls = []

    def sizing(workers, **kwargs):
        calls.append((workers, kwargs))
        return 1, 1

    monkeypatch.setattr(sv, "size_fan_out", sizing)
    overrides = {"solver": {"run_memory_gb": 12, "memory_fraction": 0.6, "memory_reserve_gb": 7, "memory_limit_gb": 15}}
    if entrypoint == "matrix":
        experiments.run_matrix(tiny_cfg(), {}, {"experiments": {}}, tmp_path, workers=3,
                               common_overrides=overrides, log=None)
    else:
        tables, settings = mc_inputs(tmp_path, entrypoint)
        cfg = tiny_cfg(decision_years=1)
        # tiny_cfg replaces the solver block; the production base config defines these resource keys, and the Monte Carlo
        # entry point now validates override keys before any draw (as build_params does for every draw).
        cfg["model"]["solver"].update(run_memory_gb=180, memory_fraction=0.8, memory_reserve_gb=100, memory_limit_gb=400)
        mc.run_monte_carlo(cfg, settings, tables, tmp_path / "out", overrides=overrides,
                          workers=3, activity=False, log=None, execute_jobs=lambda worker, jobs, workers, log: [
                              dict(draw_id=int(job[2]["draw_id"]), policy_case=job[3], run_status="completed") for job in jobs])
    assert calls == [(3, dict(memory_gb_per_worker=12, memory_fraction=0.6, reserve_gb=7,
                             memory_limit_gb=15, threads=None, solves_per_worker=1))]


@pytest.mark.parametrize("stage", ["screening", "full"])
@pytest.mark.parametrize("error_type", [resources.ResourceLimitExceeded, MemoryError])
def test_resource_failure_bypasses_per_draw_failure_handling(monkeypatch, tmp_path, stage, error_type):
    tables, settings = mc_inputs(tmp_path, stage)
    calls = []
    install_guard(monkeypatch)

    def interrupted(*args, **kwargs):
        calls.append(1)
        raise error_type("test resource breach")

    monkeypatch.setattr(mc, "screen_draw", interrupted)
    monkeypatch.setattr(runner, "run_case", interrupted)
    with pytest.raises(error_type, match="test resource breach"):
        mc.run_monte_carlo(tiny_cfg(decision_years=1), settings, tables, tmp_path / "out", activity=False, log=None)
    assert calls == [1]
    assert pd.read_csv(tmp_path / "out" / "draw_results.csv").empty
    failure = json.loads((tmp_path / "out" / "execution_failure.json").read_text())
    assert failure["error_type"] == error_type.__name__


@pytest.mark.parametrize("phase", ["preparation", "summary"])
def test_mc_retry_archives_prior_aggregates_and_records_any_phase_failure(monkeypatch, tmp_path, phase):
    tables, settings = mc_inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    old = {"mc_meta.json": "old metadata", "policy_comparison_quantiles.csv": "old summary", "draw_results.csv": "old results"}
    for name, content in old.items():
        (out / name).write_text(content)
    raw = out / "runs" / "draw0000_P1_no_support" / "headline.json"
    raw.parent.mkdir(parents=True)
    raw.write_text("keep raw case")
    (out / "user_notes.csv").write_text("keep user notes")
    install_guard(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError(f"{phase} failed")

    monkeypatch.setattr(mc, "runtime_priors" if phase == "preparation" else "summarize", fail)
    with pytest.raises(RuntimeError, match=f"{phase} failed"):
        mc.run_monte_carlo(tiny_cfg(), settings, tables, out, activity=False, log=None,
                          execute_jobs=lambda worker, jobs, workers, log: [dict(draw_id=int(job[2]["draw_id"]),
                              policy_case=job[3], run_status="completed") for job in jobs])
    assert not (out / "mc_meta.json").exists()
    assert not (out / "policy_comparison_quantiles.csv").exists()
    archived = list((out / ".attempts").iterdir())
    assert len(archived) == 1
    for name, content in old.items():
        assert (archived[0] / name).read_text() == content
    assert raw.read_text() == "keep raw case"
    assert (out / "user_notes.csv").read_text() == "keep user notes"
    failure = json.loads((out / "execution_failure.json").read_text())
    assert failure["error_message"] == f"{phase} failed"
    if phase == "summary":
        assert pd.read_csv(out / "draw_results.csv").draw_id.tolist() == [0, 1]


@pytest.mark.parametrize("phase", ["preparation", "summary"])
def test_matrix_retry_archives_old_summary_on_any_phase_failure(monkeypatch, tmp_path, phase):
    from smr_dc_learning.integrated import solver as sv

    old = tmp_path / "matrix_summary.csv"
    old.write_text("old summary")
    raw = tmp_path / "A" / "x" / "headline.json"
    raw.parent.mkdir(parents=True)
    raw.write_text("keep raw")
    install_guard(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError(f"{phase} failed")

    if phase == "preparation":
        monkeypatch.setattr(sv, "size_fan_out", fail)
    else:
        monkeypatch.setattr(experiments, "_cell_job", lambda args: {"experiment": "A", "cell": "x"})
        monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(RuntimeError, match=f"{phase} failed"):
        experiments.run_matrix(tiny_cfg(), {}, {"experiments": {"A": {"cells": {"x": {}}}}}, tmp_path, log=None)
    assert list((tmp_path / ".attempts").glob("*/matrix_summary.csv"))[0].read_text() == "old summary"
    assert raw.read_text() == "keep raw"
    assert not old.exists()
    assert json.loads((tmp_path / "execution_failure.json").read_text())["error_message"] == f"{phase} failed"


@pytest.mark.parametrize("link_kind", ["output_directory", "generated_file", "archive_directory"])
def test_archive_rejects_symlinks_before_moving_outputs(tmp_path, link_kind):
    out = tmp_path / "out"
    out.mkdir()
    old = out / "mc_meta.json"
    old.write_text("old metadata")
    external = tmp_path / "external"
    external.mkdir()
    target = out
    if link_kind == "output_directory":
        target = tmp_path / "linked_out"
        target.symlink_to(out, target_is_directory=True)
    elif link_kind == "generated_file":
        (external / "user_data.json").write_text("user data")
        (out / "resource_usage.json").symlink_to(external / "user_data.json")
    else:
        (out / ".attempts").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|regular file"):
        experiments._archive_generated_outputs(target, mc.MC_GENERATED_OUTPUTS)
    assert old.read_text() == "old metadata"
    assert not list(external.glob("run_*"))


def test_nested_mc_archive_preserves_current_guard_telemetry(monkeypatch, tmp_path):
    tables, settings = mc_inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "mc_meta.json").write_text("prior metadata")
    (out / "resource_usage.json").write_text("current telemetry")
    _, guard = install_guard(monkeypatch)
    monkeypatch.setattr(resources, "current_guard", lambda: guard)
    mc.run_monte_carlo(tiny_cfg(), settings, tables, out, activity=False, log=None,
                      execute_jobs=lambda worker, jobs, workers, log: [dict(draw_id=int(job[2]["draw_id"]),
                          policy_case=job[3], run_status="completed") for job in jobs])
    assert (out / "resource_usage.json").read_text() == "current telemetry"
    assert len(list((out / ".attempts").glob("*/mc_meta.json"))) == 1
    assert not list((out / ".attempts").glob("*/resource_usage.json"))


@pytest.mark.parametrize("script_name", ["run_integrated_mc", "run_integrated_experiments"])
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, MemoryError])
def test_cli_input_failure_archives_previous_summaries(monkeypatch, tmp_path, script_name, error_type):
    script = load_script(script_name)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(demand, "load_config", lambda path: tiny_cfg())
    monkeypatch.setattr(P, "load_yaml", lambda path: {"n_draws": 1, "seed": 1, "stage": "full", "workers": 1})
    monkeypatch.setattr(experiments, "load_experiments", lambda path: {"experiments": {}})
    out = tmp_path / "results" / ("integrated_mc_full" if script_name == "run_integrated_mc" else "integrated_matrix")
    filename = "mc_meta.json" if script_name == "run_integrated_mc" else "matrix_summary.csv"
    out.mkdir(parents=True)
    (out / filename).write_text("previous result")
    install_guard(monkeypatch)

    def interrupted(config):
        raise error_type("input loading interrupted")

    monkeypatch.setattr(runner, "load_tables", interrupted)
    monkeypatch.setattr(sys, "argv", [script_name])
    with pytest.raises(error_type, match="input loading interrupted"):
        script.main()
    assert not (out / filename).exists()
    assert list((out / ".attempts").glob(f"*/{filename}"))[0].read_text() == "previous result"
    assert json.loads((out / "execution_failure.json").read_text())["error_type"] == error_type.__name__

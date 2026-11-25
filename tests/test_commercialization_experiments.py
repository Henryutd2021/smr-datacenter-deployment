import json
import math
import os
import signal
import time
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml

from smr_dc_learning.commercialization import ROOT, experiments, frontier, runner
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.experiments import (
    THREAD_VARIABLES,
    _one,
    _row,
    admit_workers,
    expand,
    load_scenarios,
    run_config,
    run_experiments,
)
from smr_dc_learning.integrated.solver import physical_cores

needs_git = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="records git provenance: needs a git checkout")


def test_expand_cartesian_product_and_ids():
    spec = {"lens": ["platform", "market"], "base": {"policy": {"case": "P1_no_support"}},
            "grid": {"cost.tier": ["low", "mid", "high"], "wtp.speed_value_usd_per_mwh": [0, 20]}}
    runs = expand("demo", spec)
    assert len(runs) == 12 and len({r["run_id"] for r in runs}) == 12
    first, second = runs[0], runs[1]
    assert first["lens"] == "platform" and first["overrides"]["policy"]["case"] == "P1_no_support"
    assert first["overrides"]["cost"]["tier"] == "low" and first["overrides"]["wtp"]["speed_value_usd_per_mwh"] == 0
    assert second["overrides"]["cost"]["tier"] == "low" and second["overrides"]["wtp"]["speed_value_usd_per_mwh"] == 20
    assert runs[6]["lens"] == "market"                                          # keys sorted, last key varies fastest
    assert first["grid"] == {"cost.tier": "low", "wtp.speed_value_usd_per_mwh": 0}
    assert all(r["oat_key"] is None and r["oat_level"] is None for r in runs)
    for r in runs:
        load_config(overrides=dict(r["overrides"], lens=r["lens"]))


def test_expand_adds_one_at_a_time_cells_on_each_grid_combination():
    spec = {"base": {"policy": {"case": "P0_48e"}}, "grid": {"cost.tier": ["low", "mid"]},
            "oat": {"wtp.window.lock_years": [5, 99], "finance.wacc": [0.09]}}
    runs = expand("oat", spec)
    assert [(r["grid"]["cost.tier"], r["oat_key"], r["oat_level"]) for r in runs] == [
        (t, k, v) for t in ("low", "mid") for k, v in ((None, None), ("wtp.window.lock_years", 5), ("wtp.window.lock_years", 99),
                                                      ("finance.wacc", 0.09))]
    base, shifted = runs[0], runs[2]
    assert shifted["overrides"] == dict(base["overrides"], wtp={"window": {"lock_years": 99}})    # one key on top of the cell
    assert "wtp" not in base["overrides"] and runs[4]["overrides"]["cost"]["tier"] == "mid"
    assert expand("only", {"oat": {"finance.wacc": [0.09]}})[1]["overrides"] == {"finance": {"wacc": 0.09}}   # no grid: the base


def test_a_frontier_spec_takes_a_known_target_and_known_keys():
    assert expand("f", {"frontier": {"target": "deploy", "hi": 150.0, "tol": 2.0, "report_plan": True}})[0]["frontier"]["report_plan"]
    for spec in ({"target": "criterion"}, {"target": "deploy", "retry_factor": 2.0}):
        with pytest.raises(ValueError, match="frontier spec"):
            expand("f", {"frontier": spec})


def test_nested_keys_with_years():
    from smr_dc_learning.commercialization.config import nested
    assert nested("manufacturing.national_cap_mwe_per_yr.2030", 900) == {"manufacturing": {"national_cap_mwe_per_yr": {2030: 900}}}


def test_expand_puts_each_listed_cell_on_the_base():
    spec = {"base": {"policy": {"case": "P1_no_support"}, "cost": {"tier": "mid"}}, "grid": {"public_support.sunset_year": [2035, 2040]},
            "cells": [{"cost": {"tier": "low"}, "wtp": {"uplift_usd_per_mwh": 26.0}}, {"wtp": {"uplift_usd_per_mwh": 73.0}}]}
    runs = expand("cells", spec)
    assert [(r["overrides"]["cost"]["tier"], r["overrides"]["wtp"]["uplift_usd_per_mwh"], r["grid"]["public_support.sunset_year"])
            for r in runs] == [("low", 26.0, 2035), ("low", 26.0, 2040), ("mid", 73.0, 2035), ("mid", 73.0, 2040)]
    assert all(r["overrides"]["policy"]["case"] == "P1_no_support" for r in runs) and spec["base"]["cost"]["tier"] == "mid"


def test_repository_scenarios_are_valid():
    """Every run's configuration loads (an unknown or removed key fails); frontier cells differ; a one-at-a-time experiment
    has (1 + its levels) runs per base, and each level changes its base's configuration."""
    for name, spec in load_scenarios().items():
        runs = expand(name, spec)
        cfgs = [run_config(r) for r in runs]
        if spec.get("frontier"):
            assert len({json.dumps([r["lens"], r["overrides"]], sort_keys=True) for r in runs}) == len(runs), name   # every cell differs
        if spec.get("oat"):
            n_bases = len(spec.get("lens", ["platform"])) * len(spec.get("cells") or [{}]) * math.prod(map(len, spec.get("grid", {}).values()))
            per_base = 1 + sum(map(len, spec["oat"].values()))
            assert len(runs) == n_bases * per_base, name
            for i, (r, cfg) in enumerate(zip(runs, cfgs, strict=True)):
                base = i - i % per_base
                assert (r["oat_key"] is None) == (i == base), r["run_id"]
                assert i == base or cfg != cfgs[base], r["run_id"]                # a level equal to the base's value is a wasted cell


def test_run_config_keeps_spec_solver_overrides_and_forces_one_thread():
    run = dict(run_id="x-0000", experiment="x", lens="public_min_support",
               overrides={"solver": {"time_limit_s": 600, "threads": 8}, "policy": {"case": "P1_no_support"}})
    cfg = run_config(run)
    assert cfg["solver"]["time_limit_s"] == 600 and cfg["solver"]["threads"] == 1 and cfg["lens"] == "public_min_support"


def test_one_records_a_failed_run_without_stopping(tmp_path):
    run = dict(run_id="x-0000", experiment="x", lens="platform", overrides={"cost": {"tier": "nope"}})
    row = _one(run, str(tmp_path))
    assert row["status"] == "error" and row["error"].startswith("ValueError") and row["run_id"] == "x-0000"
    assert row["traceback"] and row["wall_s"] >= 0.0


def test_a_run_row_carries_every_scalar_of_its_summary(monkeypatch, tmp_path):
    summary = dict(lens="platform", status="optimal", objective_usd=1.5, total_modules=12, criterion_passed=False, takeoff_year=None,
                   market_support=["P0_48e", "P5"], ordered_gwe_by_year={2049: 1.0, 2050: 2.0}, funnel_mw={"a": 1.0}, solver_meta={"x": 1})
    monkeypatch.setattr(runner, "run", lambda root, cfg, out, inputs=None: dict(summary))
    row = _one(dict(run_id="x-0000", experiment="x", lens="platform", overrides={}, oat_key="finance.wacc", oat_level=0.09), str(tmp_path))
    assert {k: row[k] for k in ("status", "objective_usd", "total_modules", "criterion_passed", "takeoff_year")} == \
        {k: summary[k] for k in ("status", "objective_usd", "total_modules", "criterion_passed", "takeoff_year")}
    assert row["market_support"] == "P0_48e,P5" and row["ordered_gwe_2050"] == 2.0
    assert "funnel_mw" not in row and "solver_meta" not in row and "ordered_gwe_by_year" not in row
    assert row["oat_key"] == "finance.wacc" and row["oat_level"] == 0.09


def _frontier_result(probes, required=10.0):
    return dict(required=required, below=5.0, n_probes=len(probes), n_undecided=1, bracket_proven=False, undecided_at=150.0,
                fingerprint="abcdef0123456789", probes=probes)


def test_a_frontier_row_times_the_whole_bisection(monkeypatch, tmp_path):
    clock = [0.0]
    monkeypatch.setattr(experiments, "time", types.SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(experiments, "_INPUTS", types.SimpleNamespace(hashes={}))

    def fake(root, overrides, target, inputs=None, *, hi=150.0, tol=2.0):
        clock[0] += 120.0
        return _frontier_result([dict(uplift=10.0, met=True, status="optimal", modules=6.0, npv_usd=1.0, gap=0.0, wall_s=100.0,
                                      time_limit_hit=False)])
    monkeypatch.setattr(frontier, "required_uplift", fake)
    row = _one(dict(run_id="f-0000", experiment="f", lens="platform", overrides={}, frontier={"target": "deploy"}), str(tmp_path))
    assert row["status"] == "optimal" and row["wall_s"] == 120.0 and row["wall_s"] >= row["solve_wall_s"] == 100.0


PROBES = [dict(uplift=0.0, met=False, status="cutoff", modules=0.0, npv_usd=None, gap=None, wall_s=1.0, time_limit_hit=False),
          dict(uplift=150.0, met=None, status="time_limit", modules=6.0, npv_usd=1.0, gap=0.1, wall_s=2.0, time_limit_hit=True)]


@needs_git
def test_a_frontier_cell_writes_its_config_and_provenance(monkeypatch, tmp_path):
    monkeypatch.setattr(experiments, "_INPUTS", types.SimpleNamespace(hashes={"data/x.parquet": "abc"}))
    seen = {}

    def fake(root, overrides, target, inputs=None, **kw):
        seen.update(kw, target=target, inputs=inputs)
        return _frontier_result(PROBES)
    monkeypatch.setattr(frontier, "required_uplift", fake)
    row = _one(dict(run_id="f-0000", experiment="f", lens="platform", overrides={"cost": {"tier": "low"}},
                    frontier={"target": "deploy", "hi": 150.0, "tol": 2.0}), str(tmp_path))
    assert seen == dict(hi=150.0, tol=2.0, target="deploy", inputs=experiments._INPUTS)
    out = tmp_path / "f-0000"
    assert {"probes.csv", "config.yaml", "run_meta.json"} <= {p.name for p in out.iterdir()}
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["cost"]["tier"] == "low" and cfg["solver"]["threads"] == 1 and load_config(overrides=cfg) == cfg   # a loadable config
    meta = json.loads((out / "run_meta.json").read_text())
    assert len(meta["git_commit"]) == 40 and meta["frontier"] == {"target": "deploy", "hi": 150.0, "tol": 2.0}
    assert meta["result"]["required_uplift_usd_per_mwh"] == 10.0
    assert row["n_undecided"] == 1 and row["bracket_proven"] is False and row["time_limit_hit"]
    assert row["model_fingerprint"] == "abcdef0123456789" and row["status"] == "cutoff,time_limit"
    assert not any(k.startswith("threshold_") for k in row)                      # no report_plan: no threshold plan


def test_report_plan_runs_the_lens_at_the_required_uplift(monkeypatch, tmp_path):
    monkeypatch.setattr(experiments, "_INPUTS", types.SimpleNamespace(hashes={}))
    required, calls = [10.0], []
    monkeypatch.setattr(frontier, "required_uplift", lambda root, overrides, target, inputs=None, **kw: _frontier_result(PROBES, required[0]))

    def fake_run(root, cfg, out, inputs=None):
        calls.append((cfg["wtp"]["uplift_usd_per_mwh"], cfg["lens"], Path(out).name))
        return dict(status="optimal", total_modules=6.0, objective_usd=3.0, public_support_pv_usd=2.0, takeoff_year=2040)
    monkeypatch.setattr(runner, "run", fake_run)
    run = dict(run_id="f-0000", experiment="f", lens="platform", overrides={"policy": {"case": "P3_ptc"}},
               frontier={"target": "deploy", "report_plan": True})
    row = _one(run, str(tmp_path))
    assert calls == [(10.0, "platform", "threshold_plan")]
    assert row["threshold_total_modules"] == 6.0 and row["threshold_objective_usd"] == 3.0 and row["threshold_status"] == "optimal"
    assert row["threshold_public_support_pv_usd"] == 2.0 and row["threshold_guarantee_value_pv_usd"] is None
    assert "threshold_takeoff_year" not in row
    required[0] = math.nan                                                         # nothing to report below hi
    row = _one(run, str(tmp_path))
    assert len(calls) == 1 and "threshold_total_modules" not in row

    def failing_run(root, cfg, out, inputs=None):
        raise RuntimeError("licence lost")
    monkeypatch.setattr(runner, "run", failing_run)
    required[0] = 10.0
    row = _one(run, str(tmp_path))                                                 # the bisection result survives
    assert row["required_uplift_usd_per_mwh"] == 10.0 and row["threshold_status"] == "error"
    assert row["threshold_error"] == "RuntimeError: licence lost" and row["status"] != "error"
    meta = json.loads((tmp_path / "f-0000" / "run_meta.json").read_text())
    assert meta["result"]["threshold_status"] == "error" and (tmp_path / "f-0000" / "config.yaml").exists()


def test_admit_workers_respects_the_physical_cores_and_the_memory_budget(monkeypatch):
    assert admit_workers(1) == 1
    assert 1 <= admit_workers(10 ** 6) <= physical_cores()
    seen = {}

    def fake(workers, **kw):
        seen.update(workers=workers, **kw)
        return 3, 1
    monkeypatch.setattr(experiments, "size_fan_out", fake)
    assert admit_workers(200) == 3 and seen == dict(workers=200, memory_gb_per_worker=2.0, threads=1, solves_per_worker=1)
    admit_workers(200, solves_per_worker=16)                                       # an L3 run's window-start processes count
    assert seen == dict(workers=200, memory_gb_per_worker=32.0, threads=1, solves_per_worker=16)


def test_a_batch_with_parallel_l3_runs_admits_workers_for_their_window_processes(tmp_path):
    out = tmp_path / "out"
    scen = _scenarios(tmp_path, l3={"lens": ["public_min_support"], "base": {"policy": {"case": "P1_no_support"}, "solver": {"l3_workers": 16}}})
    run_experiments(ROOT, ["demo", "l3"], out, scenarios_path=scen, worker=_logging_worker, initializer=None)
    meta = json.loads((out / "experiments_meta.json").read_text())
    assert meta["solves_per_worker"] == min(16, physical_cores()) and meta["workers"] * meta["solves_per_worker"] <= physical_cores()


# fan-out: these workers stand in for _one inside the spawned processes (imported there by module name)

def _scenarios(tmp_path, **experiments_):
    p = tmp_path / "scen.yaml"
    demo = {"demo": {"lens": ["platform"], "grid": {"cost.tier": ["low", "mid", "high"]}}}
    p.write_text(yaml.safe_dump({"experiments": dict(demo, **experiments_)}))
    return p


def _meta_worker(run, out_dir):
    """Reads the batch meta while the batch runs; low and mid share a model fingerprint."""
    meta = json.loads((Path(out_dir) / "experiments_meta.json").read_text())
    return _row(run, 0.0, status="optimal", meta_status=meta["status"],
                model_fingerprint="fp_high" if run["overrides"]["cost"]["tier"] == "high" else "fp_low_mid")


@needs_git
def test_batch_metadata_records_git_state_and_shared_models(tmp_path):
    out = tmp_path / "out"
    df = run_experiments(ROOT, ["demo"], out, workers=1, scenarios_path=_scenarios(tmp_path), worker=_meta_worker, initializer=None)
    assert (df.meta_status == "running").all()                                 # written before the first run
    meta = json.loads((out / "experiments_meta.json").read_text())
    assert meta["status"] == "done" and meta["n_runs"] == meta["n_done"] == 3 and meta["n_error"] == 0 and meta["n_worker_died"] == 0
    assert len(meta["git_commit"]) == 40 and len(meta["git_commit_end"]) == 40 and isinstance(meta["git_dirty"], bool)
    assert meta["n_distinct_models"] == {"demo": 2} and meta["duplicate_models"] == {"fp_low_mid": ["demo-0000", "demo-0001"]}
    assert len(meta["scenarios_sha256"]) == 64 and len(meta["plan_sha256"]) == 64 and meta["workers_requested"] == 1
    plan = pd.read_csv(out / "plan.csv")
    assert [json.loads(g) for g in plan.grid] == [{"cost.tier": t} for t in ("low", "mid", "high")]
    assert plan.frontier.isna().all() and plan.oat_key.isna().all()
    assert list(pd.read_csv(out / "summary.csv").run_id) == ["demo-0000", "demo-0001", "demo-0002"]


def _dying_worker(run, out_dir):
    tier = run["overrides"]["cost"]["tier"]
    if tier == "mid":
        raise ValueError("boom")                               # a Python error inside the worker
    if tier == "high":
        os._exit(1)                                            # the worker process dies (segfault / OOM-kill stand-in)
    return _row(run, 0.0, status="optimal", objective_usd=1.0)


def _logging_worker(run, out_dir):
    with open(Path(out_dir) / "ran.txt", "a") as fh:
        fh.write(run["run_id"] + "\n")
    return _row(run, 0.0, status="optimal", objective_usd=2.0)


def test_a_dead_worker_marks_its_runs_and_resume_runs_only_the_missing_ones(tmp_path):
    out, scen = tmp_path / "out", _scenarios(tmp_path)
    df = run_experiments(ROOT, ["demo"], out, workers=1, scenarios_path=scen, worker=_dying_worker, initializer=None)
    rows = df.set_index("run_id")
    assert rows.status["demo-0000"] == "optimal" and rows.status["demo-0001"] == "error" and "ValueError" in rows.error["demo-0001"]
    assert rows.status["demo-0002"] == "error" and rows.error["demo-0002"] == "worker died"
    meta = json.loads((out / "experiments_meta.json").read_text())
    assert meta["status"] == "done" and meta["n_error"] == 2 and meta["worker_died"] == ["demo-0002"]
    partial = [json.loads(line) for line in (out / "summary.partial.jsonl").read_text().splitlines()]
    assert sorted(r["run_id"] for r in partial) == ["demo-0000", "demo-0001"]     # a dead worker's run stays to be resumed
    df = run_experiments(ROOT, ["demo"], out, workers=1, scenarios_path=scen, worker=_logging_worker, initializer=None, resume=True)
    assert (out / "ran.txt").read_text().split() == ["demo-0002"]
    assert list(df.status) == ["optimal", "error", "optimal"] and df.objective_usd.tolist()[0::2] == [1.0, 2.0]
    meta = json.loads((out / "experiments_meta.json").read_text())
    assert meta["n_resumed"] == 2 and meta["resumed_from"]["git_commit"] == meta["git_commit"]
    scen = _scenarios(tmp_path, extra={"grid": {"cost.tier": ["low"]}})
    with pytest.raises(ValueError, match="cannot resume"):                       # another plan in the same directory
        run_experiments(ROOT, ["demo", "extra"], out, workers=1, scenarios_path=scen, worker=_logging_worker, initializer=None, resume=True)


def test_runs_are_submitted_slowest_first_and_recorded_in_plan_order(tmp_path):
    out = tmp_path / "out"
    l3_base = {"policy": {"case": "P1_no_support"}}
    scen = _scenarios(tmp_path, l3={"lens": ["public_min_support"], "base": l3_base},
                      fl3={"lens": ["public_min_support"], "frontier": {"target": "l3"}, "base": l3_base},
                      fdeploy={"lens": ["platform"], "frontier": {"target": "deploy"}})
    names = ["demo", "fdeploy", "l3", "fl3"]
    df = run_experiments(ROOT, names, out, workers=1, scenarios_path=scen, worker=_logging_worker, initializer=None)
    assert (out / "ran.txt").read_text().split() == ["fl3-0000", "l3-0000", "fdeploy-0000", "demo-0000", "demo-0001", "demo-0002"]
    assert list(df.run_id) == list(pd.read_csv(out / "plan.csv").run_id) == [
        "demo-0000", "demo-0001", "demo-0002", "fdeploy-0000", "l3-0000", "fl3-0000"]


def _slow_worker(run, out_dir):
    if run["overrides"]["cost"]["tier"] != "low":
        time.sleep(120.0)
    return _row(run, 0.0, status="optimal")


def test_an_interrupted_batch_records_what_finished_without_waiting(monkeypatch, tmp_path):
    real = experiments.as_completed

    def first_then_signal(fs):
        it = real(fs)
        yield next(it)
        raise SystemExit(128 + signal.SIGTERM)
    monkeypatch.setattr(experiments, "as_completed", first_then_signal)
    out, t0 = tmp_path / "out", time.perf_counter()
    with pytest.raises(SystemExit):
        run_experiments(ROOT, ["demo"], out, workers=3, scenarios_path=_scenarios(tmp_path), worker=_slow_worker, initializer=None)
    assert time.perf_counter() - t0 < 60.0                                        # the slow runs were not waited for
    meta = json.loads((out / "experiments_meta.json").read_text())
    assert meta["status"] == "interrupted" and meta["n_done"] == 1
    assert list(pd.read_csv(out / "summary.csv").run_id) == ["demo-0000"]


def _env_worker(run, out_dir):
    Path(out_dir, run["run_id"] + ".env").write_text(json.dumps({k: os.environ.get(k) for k in THREAD_VARIABLES}))
    return _row(run, 0.0, status="optimal")


def test_workers_inherit_one_thread_pools_and_the_caller_keeps_its_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    out = tmp_path / "out"
    run_experiments(ROOT, ["demo"], out, workers=1, scenarios_path=_scenarios(tmp_path), worker=_env_worker, initializer=None)
    for rid in ("demo-0000", "demo-0001", "demo-0002"):
        assert set(json.loads((out / f"{rid}.env").read_text()).values()) == {"1"}
    assert os.environ["OMP_NUM_THREADS"] == "8" and "MKL_NUM_THREADS" not in os.environ


def test_the_launcher_passes_resume_and_turns_sigterm_into_an_exit(monkeypatch, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("launcher_under_test", ROOT / "scripts/run_commercialization_experiments.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    seen, handlers = {}, {}

    def fake(root, names, out_dir, **kw):
        seen.update(names=names, **kw)
        return pd.DataFrame([dict(experiment="demo", status="optimal")])
    monkeypatch.setattr(launcher, "run_experiments", fake)
    monkeypatch.setattr(launcher, "suppress_core_dumps", lambda: None)
    monkeypatch.setattr(launcher.signal, "signal", lambda sig, fn: handlers.update({sig: fn}))
    inherited = {signal.SIGTERM: signal.SIG_DFL, signal.SIGHUP: signal.SIG_DFL}
    monkeypatch.setattr(launcher.signal, "getsignal", inherited.get)
    launcher.main(["demo", "--out-dir", str(tmp_path / "o"), "--resume", "--workers", "2"])
    assert seen["resume"] is True and seen["workers"] == 2 and seen["names"] == ["demo"]
    with pytest.raises(SystemExit) as exc:
        handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert exc.value.code == 128 + signal.SIGTERM and signal.SIGHUP in handlers
    handlers.clear()
    inherited[signal.SIGHUP] = signal.SIG_IGN                                      # started under nohup
    launcher.main(["demo", "--out-dir", str(tmp_path / "o")])
    assert seen["resume"] is False and set(handlers) == {signal.SIGTERM}


def test_resume_rejects_changed_base_config_even_with_the_same_overrides(monkeypatch, tmp_path):
    from smr_dc_learning.commercialization import config
    base = tmp_path / "base.yaml"
    base.write_text(config.DEFAULT_CONFIG.read_text())
    monkeypatch.setattr(config, "DEFAULT_CONFIG", base)
    out, scen = tmp_path / "out", _scenarios(tmp_path)
    run_experiments(ROOT, ["demo"], out, workers=1, scenarios_path=scen, worker=_logging_worker, initializer=None)
    changed = yaml.safe_load(base.read_text())
    changed["finance"]["wacc"] = 0.09
    base.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="cannot resume"):
        run_experiments(ROOT, ["demo"], out, workers=1, scenarios_path=scen,
                        worker=_logging_worker, initializer=None, resume=True)
    assert len((out / "ran.txt").read_text().splitlines()) == 3


def test_resume_repairs_a_torn_partial_line_before_appending(tmp_path):
    out, scen = tmp_path / "out", _scenarios(tmp_path)
    kw = dict(workers=1, scenarios_path=scen, worker=_logging_worker, initializer=None)
    run_experiments(ROOT, ["demo"], out, **kw)
    partial = out / "summary.partial.jsonl"
    first = partial.read_text().splitlines()[0]
    partial.write_text(first + '\n{"run_id":"demo-0001","status":')
    run_experiments(ROOT, ["demo"], out, resume=True, **kw)
    recovered = experiments._read_partial(partial, {f"demo-{i:04}" for i in range(3)})
    assert len(recovered) == 3
    before = (out / "ran.txt").read_text()
    run_experiments(ROOT, ["demo"], out, resume=True, **kw)
    assert (out / "ran.txt").read_text() == before


def test_partial_reader_ignores_non_objects_and_rows_without_a_result(tmp_path):
    path = tmp_path / "partial.jsonl"
    path.write_text('null\n[]\n{"run_id":"demo-0000"}\n{"run_id":"demo-0001","status":"optimal"}\n')
    assert set(experiments._read_partial(path, {"demo-0000", "demo-0001"})) == {"demo-0001"}


def _mutating_worker(run, out_dir):
    (Path(out_dir).parent / "root/src/model.py").write_text("changed during run")
    return _row(run, 0.0, status="optimal")


def test_batch_marks_results_invalid_when_source_changes_during_execution(tmp_path):
    root = tmp_path / "root"
    (root / "src").mkdir(parents=True)
    (root / "src/model.py").write_text("original")
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="changed during"):
        run_experiments(root, ["demo"], out, workers=1, scenarios_path=_scenarios(tmp_path),
                        worker=_mutating_worker, initializer=None)
    meta = json.loads((out / "experiments_meta.json").read_text())
    assert meta["status"] == "invalidated" and meta["execution_identity_unchanged"] is False
    assert len(pd.read_csv(out / "summary.csv")) == 3  # retain evidence without certifying it as one frozen batch


@pytest.mark.parametrize("marker", ["status", "execution_identity_unchanged"])
def test_resume_rejects_invalidated_results_even_after_source_is_restored(tmp_path, marker):
    root = tmp_path / "root"
    (root / "src").mkdir(parents=True)
    source = root / "src/model.py"
    source.write_text("original")
    out = tmp_path / "out"
    kw = dict(workers=1, scenarios_path=_scenarios(tmp_path), worker=_mutating_worker, initializer=None)
    with pytest.raises(RuntimeError, match="changed during"):
        run_experiments(root, ["demo"], out, **kw)
    source.write_text("original")  # matching the original bytes cannot make the saved results valid again
    meta_path = out / "experiments_meta.json"
    meta = json.loads(meta_path.read_text())
    if marker == "status":
        meta.pop("execution_identity_unchanged")
    else:
        meta["status"] = "interrupted"  # either persisted invalidation marker must independently block resume
    meta_path.write_text(json.dumps(meta))
    partial = (out / "summary.partial.jsonl").read_bytes()
    with pytest.raises(ValueError, match=r"cannot resume.*invalidated"):
        run_experiments(root, ["demo"], out, resume=True, **kw)
    assert json.loads(meta_path.read_text()) == meta
    assert (out / "summary.partial.jsonl").read_bytes() == partial


@pytest.mark.parametrize("changed_path", ["src/model.py", "data/input.parquet"])
def test_resume_rejects_changed_source_or_input_contents(tmp_path, changed_path):
    root = tmp_path / "root"
    artifact = root / changed_path
    artifact.parent.mkdir(parents=True)
    artifact.write_text("original")
    scen = _scenarios(tmp_path, custom={"base": {"inputs": {"processed_dir": "data"}}})
    # The input filename is one of the four runtime inputs, even for this fake worker.
    if changed_path.startswith("data"):
        artifact = artifact.rename(artifact.with_name("anchor_demand.parquet"))
    out = tmp_path / "out"
    kw = dict(workers=1, scenarios_path=scen, worker=_logging_worker, initializer=None)
    run_experiments(root, ["custom"], out, **kw)
    artifact.write_text("changed")
    with pytest.raises(ValueError, match="cannot resume"):
        run_experiments(root, ["custom"], out, resume=True, **kw)

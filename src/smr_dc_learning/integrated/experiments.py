"""Experiment matrix A-R and the policy frontier D.

Cells are central-planner runs with model overrides; the matrix defaults to sequential execution and supports
explicit memory-admitted process fan-out. The policy frontier generates cells from a
support-level ladder x ITC case x WACC reduction and records the post-sunset fresh unsupported orders.
"""
from __future__ import annotations

import copy
import gc
import json
import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from smr_dc_learning.integrated import ROOT, demand, resources, runner
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated import policy as pol

MATRIX_GENERATED_OUTPUTS = ("matrix_summary.csv", "execution_failure.json", "resource_usage.json")


def load_experiments(path: Path | str) -> dict:
    cfg = demand.load_config(path)
    for spec in cfg.get("experiments", {}).values():
        spec["cells"] = {key: value for key, value in spec["cells"].items() if value is not None}
        for cell in spec["cells"].values():
            P.validate_active_model_config({"designs": ["ipwr77"], **cell})
    return cfg


def frontier_cells(spec: dict) -> dict[str, dict]:
    """Policy-frontier cells: clean-firm premium level x ITC case x loan-guarantee WACC reduction."""
    cells = {}
    for prem in spec["support_levels_usd_per_mwh"]:
        for case in spec["itc_cases"]:
            for red in spec["wacc_reductions"]:
                key = f"prem{int(prem)}_{case}_wacc{int(round(red * 100))}"
                cells[key] = dict(policy=case, policy_overrides=dict(clean_firm_premium_usd_per_mwh=float(prem), wacc_reduction=float(red)))
                if "success_windows" in spec:
                    cells[key]["success_windows"] = {"calendar_years": copy.deepcopy(spec["success_windows"])}
    return cells


def validate_cell_overrides(cfg: dict, model_overrides: dict | None = None,
                            demand_overrides: dict | None = None) -> None:
    """Apply the same runtime-only override contract to matrix and suite cells."""
    if demand_overrides is not None:
        if not isinstance(demand_overrides, dict):
            raise ValueError("demand overrides must be a mapping")
        if "inventory" in demand_overrides:
            raise ValueError("inventory source/radius changes require rebuilding inputs, not a model-only experiment")
        screening_fields = {"screening_start_year", "screening_end_year", "sustained_years",
                            "background_below_avg_mw", "watchlist_min_avg_mw", "explicit_min_avg_mw",
                            "standalone_min_avg_mw", "priority_min_avg_mw", "large_group_audit_mw"}
        grouping = demand_overrides.get("grouping", {})
        if not isinstance(grouping, dict):
            raise ValueError("demand.grouping overrides must be a mapping")
        if set(grouping) - screening_fields:
            raise ValueError("group membership/radius changes require rebuilding demand, sites and edges; only screening thresholds can change at run time")
        P.validate_override_keys(cfg.get("demand", {}), demand_overrides, "demand")
    if model_overrides is not None:
        if not isinstance(model_overrides, dict):
            raise ValueError("model overrides must be a mapping")
        P.validate_override_keys(cfg.get("model", {}), model_overrides)


def _cell_job(args):
    cfg, tables, exp, cell, spec, base_policy, common, out_dir, threads = args
    spec = dict(spec)
    demand_overrides = spec.pop("demand_overrides", None)
    validate_cell_overrides(cfg, demand_overrides=demand_overrides)
    if demand_overrides:
        cfg = copy.deepcopy(cfg)
        P._deep_update(cfg["demand"], demand_overrides)
    policy_id = spec.pop("policy", base_policy)
    policy_overrides = spec.pop("policy_overrides", None)
    siting = spec.pop("siting_scenario", None)
    overrides = copy.deepcopy(common or {})
    P._deep_update(overrides, copy.deepcopy(spec))
    validate_cell_overrides(cfg, model_overrides=overrides)
    overrides.setdefault("solver", {})
    overrides["solver"] = dict(overrides["solver"], threads=int(threads))
    cases = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    if policy_overrides:
        from dataclasses import replace
        cases = dict(cases, **{policy_id: replace(cases[policy_id], **policy_overrides)})
    run_id = f"{exp}__{cell}"
    t0 = time.time()
    res = runner.run_case(cfg, tables, run_id=run_id, out_dir=Path(out_dir) / exp / cell, policy_id=policy_id,
                          overrides=overrides, siting_scenario=siting, write=True, policy_cases=cases,
                          clusters=common.get("_clusters") if common else None, max_clusters=common.get("_max_clusters") if common else None)
    head = {k: v for k, v in res["headline"].items() if not isinstance(v, (dict, list))}
    head.update(experiment=exp, cell=cell, policy=policy_id, planner="no_smr" if overrides.get("smr_allowed") is False else "central",
                wall_s=round(time.time() - t0, 1))
    return head


def run_matrix(cfg: dict, tables: dict, experiments: dict, out_dir: Path, *, names: list[str] | None = None, base_policy: str = "P0_48e",
               common_overrides: dict | None = None, workers: int = 1, threads: int | None = None, log=print,
               include_frontier: bool = False) -> pd.DataFrame:
    active_cfg = P._deep_update(copy.deepcopy(cfg["model"]), common_overrides or {})
    P.validate_active_model_config(active_cfg)
    with _guarded_outputs(active_cfg.get("solver", {}), Path(out_dir), MATRIX_GENERATED_OUTPUTS) as guard:
        result = _run_matrix(cfg, tables, experiments, out_dir, names=names, base_policy=base_policy,
                             common_overrides=common_overrides, workers=workers, threads=threads,
                             log=log, include_frontier=include_frontier, guard=guard)
    (Path(out_dir) / "execution_failure.json").unlink(missing_ok=True)
    return result


def _abort_pool(pool):
    """Bound teardown even when a worker ignores SIGTERM."""
    guard = resources.current_guard()
    if guard is not None:
        # Discover solver grandchildren while their worker parents still exist.
        guard.stop_descendants()
    processes = list((getattr(pool, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 2.0
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    deadline = time.monotonic() + 1.0
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    pool.shutdown(wait=False, cancel_futures=True)


def _archive_generated_outputs(out_dir, filenames):
    """Move only known aggregate artifacts aside; preserve nested case outputs."""
    out_dir = Path(out_dir)
    if any(path.is_symlink() for path in (out_dir, *out_dir.parents)):
        raise ValueError(f"output directory must not traverse a symlink: {out_dir}")
    paths = []
    for name in filenames:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"generated output must be a direct filename: {name!r}")
        path = out_dir / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"generated output must be a regular file: {path}")
        if path.exists():
            paths.append(path)
    if not paths:
        return None
    attempts = out_dir / ".attempts"
    if attempts.is_symlink():
        raise ValueError(f"archive directory must not be a symlink: {attempts}")
    archive = attempts / f"run_{time.time_ns()}"
    archive.mkdir(parents=True, exist_ok=False)
    for path in paths:
        path.rename(archive / path.name)
    return archive


@contextmanager
def _guarded_outputs(settings, out_dir, filenames):
    """Admit a retry, archive its prior aggregates, and record any phase failure."""
    nested = resources.current_guard() is not None
    started = False
    try:
        with resources.run_guard(settings) as guard:
            # A surrounding CLI/suite may already be updating this telemetry.
            names = [name for name in filenames if not (nested and name == "resource_usage.json")]
            _archive_generated_outputs(out_dir, names)
            out_dir.mkdir(parents=True, exist_ok=True)
            started = True
            if guard is not None:
                guard.set_output_dir(out_dir)
            yield guard
    except BaseException as exc:
        failure = out_dir / "execution_failure.json"
        if started and not failure.exists():
            failure.write_text(json.dumps(dict(run_status="aborted", error_type=type(exc).__name__,
                error_message=str(exc), completed_rows=None, planned_jobs=None), indent=2) + "\n")
        raise


def _iter_job_results(worker, jobs, workers, guard, on_error=None, executor_factory=None):
    """Bound queued payloads; spawn avoids forking the live memory-monitor thread."""
    def check():
        if guard is not None:
            guard.check()

    def resolve(call, job):
        try:
            return call()
        except (BrokenProcessPool, MemoryError):
            raise
        except Exception as exc:
            if on_error is None:
                raise
            return on_error(job, exc)

    if workers == 1:
        for job in jobs:
            check()
            try:
                yield resolve(lambda: worker(job), job)
            finally:
                gc.collect()
            check()
        return
    if not jobs:
        return
    pending, remaining = {}, iter(jobs)
    factory = executor_factory or ProcessPoolExecutor
    pool = factory(max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn"))
    try:
        while True:
            check()
            while len(pending) < workers:
                job = next(remaining, None)
                if job is None:
                    break
                try:
                    pending[pool.submit(worker, job)] = job
                except (BrokenProcessPool, MemoryError):
                    raise
                except Exception as exc:
                    if on_error is None:
                        raise
                    yield on_error(job, exc)
            if not pending:
                break
            finished, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            check()
            for future in finished:
                job = pending.pop(future)
                yield resolve(future.result, job)
    except BaseException:
        # Python < 3.14 has no public terminate_workers(). Do not leave running
        # models consuming memory after an interrupted or broken dispatch.
        _abort_pool(pool)
        raise
    else:
        pool.shutdown(wait=True)


def _write_execution_failure(out_dir, rows, filename, exc, planned_jobs):
    """Keep observed results without labelling unattempted jobs as model failures."""
    columns = ["draw_id", "policy_case", "run_status"] if filename == "draw_results.csv" else ["experiment", "cell"]
    (pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)).to_csv(out_dir / filename, index=False)
    (out_dir / "execution_failure.json").write_text(json.dumps(dict(
        run_status="aborted", error_type=type(exc).__name__, error_message=str(exc),
        completed_rows=len(rows), planned_jobs=planned_jobs), indent=2) + "\n")


def _run_matrix(cfg, tables, experiments, out_dir, *, names, base_policy,
                common_overrides, workers, threads, log, include_frontier, guard):
    active_cfg = P._deep_update(copy.deepcopy(cfg["model"]), common_overrides or {})
    P.validate_active_model_config(active_cfg)
    if names:
        unknown = sorted(set(names) - set(experiments["experiments"]) - {"D_policy_frontier"})
        if unknown:
            raise ValueError(f"unknown experiment names {unknown}; available: {sorted(experiments['experiments'])} + D_policy_frontier")
    jobs = []
    for exp, spec in experiments["experiments"].items():
        if names and exp not in names:
            continue
        for cell, cell_spec in spec["cells"].items():
            P.validate_active_model_config(P._deep_update(copy.deepcopy(active_cfg), cell_spec))
            jobs.append((cfg, tables, exp, cell, cell_spec, base_policy, common_overrides, out_dir, threads))
    if include_frontier or (names and "D_policy_frontier" in names):
        for cell, cell_spec in frontier_cells(experiments["frontier"]).items():
            jobs.append((cfg, tables, "D_policy_frontier", cell, cell_spec, base_policy, common_overrides, out_dir, threads))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from smr_dc_learning.integrated import solver as sv
    # Each cell holds one national model: cap the fan-out by memory, then share the cores (threads=None).
    settings = active_cfg.get("solver", {})
    workers, threads = sv.size_fan_out(
        workers, memory_gb_per_worker=settings.get("run_memory_gb"), threads=threads,
        memory_fraction=settings.get("memory_fraction", 0.8), reserve_gb=settings.get("memory_reserve_gb", 100.0),
        memory_limit_gb=settings.get("memory_limit_gb", 400.0),
        solves_per_worker=sv.concurrent_window_solves(active_cfg))
    jobs = [(*j[:-1], threads) for j in jobs]
    rows = []
    t0 = time.time()
    try:
        for k, row in enumerate(_iter_job_results(_cell_job, jobs, workers, guard)):
            rows.append(row)
            if log:
                log(f"cell {k + 1}/{len(jobs)} done ({time.time() - t0:.0f}s): {rows[-1]['experiment']}/{rows[-1]['cell']}")
    except BaseException as exc:
        _write_execution_failure(out_dir, rows, "matrix_summary.csv", exc, len(jobs))
        raise
    df = (pd.DataFrame(rows) if rows else pd.DataFrame(columns=["experiment", "cell"]))
    df = df.sort_values(["experiment", "cell"]).reset_index(drop=True)
    df.to_csv(out_dir / "matrix_summary.csv", index=False)
    return df

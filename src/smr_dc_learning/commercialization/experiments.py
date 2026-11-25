"""Scenario grids and process fan-out: one Gurobi thread per solve, workers x concurrent solves per run <= physical cores
(grids: config/commercialization/scenarios.yaml)."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.commercialization import ROOT, frontier, provenance, runner
from smr_dc_learning.commercialization.config import deep_merge, load_config, nested
from smr_dc_learning.commercialization.inputs import load_inputs
from smr_dc_learning.integrated.solver import physical_cores, size_fan_out

DEFAULT_SCENARIOS = ROOT / "config" / "commercialization" / "scenarios.yaml"
MEMORY_GB_PER_WORKER = 2.0      # admission estimate: a worker holding the frozen inputs measures 1.3-1.8 GB RSS
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS")
FRONTIER_SPEC = ("target", "hi", "tol", "report_plan")
THRESHOLD_KEYS = ("status", "total_modules", "objective_usd", "public_support_pv_usd", "guarantee_value_pv_usd")
_INPUTS = None      # default-scenario inputs, loaded once per worker by _init_worker
_ROOT = ROOT


def load_scenarios(path=None) -> dict:
    return yaml.safe_load(Path(path or DEFAULT_SCENARIOS).read_text())["experiments"]


def expand(name: str, spec: dict) -> list[dict]:
    """Runs of one experiment: per lens and per entry of ``cells`` (explicit override sets on top of the ``base``
    overrides; one empty set by default), every combination of the ``grid`` values (keys sorted, last key fastest; a
    value may be a whole sub-tree, deep-merged), each followed by its one-at-a-time runs, which set one ``oat`` key to one
    of its levels on top of it (oat_key and oat_level, None for the combination itself). ``frontier: {target, hi, tol,
    report_plan}`` makes every run a required-uplift bisection (frontier.py) instead of a single solve."""
    front = spec.get("frontier")
    if front and (set(front) - set(FRONTIER_SPEC) or front.get("target") not in frontier.TARGETS):
        raise ValueError(f"{name}: a frontier spec takes keys {FRONTIER_SPEC} and a target in {frontier.TARGETS}, not {front}")
    keys = sorted(spec.get("grid", {}))
    oat = [(None, None)] + [(k, v) for k, levels in (spec.get("oat") or {}).items() for v in levels]
    runs = []
    for lens, cell in itertools.product(spec.get("lens", ["platform"]), spec.get("cells") or [{}]):
        for combo in itertools.product(*(spec["grid"][k] for k in keys)):
            ov = deep_merge(spec.get("base", {}), cell)
            for k, v in zip(keys, combo):
                ov = deep_merge(ov, nested(k, v))
            for key, level in oat:
                run = dict(run_id=f"{name}-{len(runs):04d}", experiment=name, lens=lens,
                           overrides=ov if key is None else deep_merge(ov, nested(key, level)), grid=dict(zip(keys, combo)),
                           oat_key=key, oat_level=level)
                if front:
                    run["frontier"] = dict(front)
                runs.append(run)
    return runs


def _init_worker(root: str) -> None:
    global _INPUTS, _ROOT
    try:
        import pyarrow as pa
        pa.set_cpu_count(1)              # BLAS and OpenMP pools are pinned by the environment the worker inherits
        pa.set_io_thread_count(1)
    except ImportError:
        pass
    _ROOT = Path(root)
    _INPUTS = load_inputs(_ROOT, load_config())


def run_config(run: dict) -> dict:
    """The run's full config: its overrides (a spec base may set solver keys such as time_limit_s) with the lens and
    one Gurobi thread per worker forced."""
    return load_config(overrides=deep_merge(run["overrides"], {"lens": run["lens"], "solver": {"threads": 1}}))


def _cell(value):
    """A plan or summary cell: scalars as they are, lists and mappings as JSON."""
    return value if value is None or np.isscalar(value) else json.dumps(value, default=str)


def _row(run: dict, wall_s, **fields) -> dict:
    ident = dict(run_id=run["run_id"], experiment=run["experiment"], lens=run["lens"], oat_key=run.get("oat_key"),
                 oat_level=_cell(run.get("oat_level")), overrides=json.dumps(run["overrides"]), wall_s=wall_s)
    return {**ident, **fields}


def _scalars(summary: dict) -> dict:
    """Every scalar of a run summary, its lists joined by commas and each *_gwe_by_year at 2050 (*_gwe_2050)."""
    out = {}
    for k, v in summary.items():
        if v is None or np.isscalar(v):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = ",".join(map(str, v))
        elif k.endswith("_gwe_by_year"):
            out[k[: -len("_by_year")] + "_2050"] = v.get(2050)
    return out


def _frontier(run: dict, out_dir: str, inputs) -> dict:
    """One frontier cell: the bisection (frontier.required_uplift), probes.csv, the cell's config.yaml (its base
    configuration: the probes vary wtp.uplift_usd_per_mwh only) and run_meta.json (provenance, the frontier spec and the
    cell's result). report_plan: one run of the lens at the required uplift (runner.run, outputs in threshold_plan/),
    whose THRESHOLD_KEYS join the row as threshold_* (threshold_status "error" and threshold_error when it fails). Inputs
    are read once per cell when they are not the worker's."""
    t0 = time.perf_counter()
    spec = run["frontier"]
    overrides = frontier.config_for(spec["target"], deep_merge(run["overrides"], {"lens": run["lens"], "solver": {"threads": 1}}))
    cfg = load_config(overrides=overrides)
    if inputs is None:
        inputs = load_inputs(_ROOT, cfg)
    r = frontier.required_uplift(_ROOT, overrides, spec["target"], inputs, hi=float(spec.get("hi", 150.0)), tol=float(spec.get("tol", 2.0)))
    out = Path(out_dir) / run["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(r["probes"]).to_csv(out / "probes.csv", index=False)
    fields = dict(status=",".join(sorted({str(p["status"]) for p in r["probes"]})), frontier_target=spec["target"],
                  required_uplift_usd_per_mwh=r["required"], uplift_below_usd_per_mwh=r["below"], n_probes=r["n_probes"],
                  n_undecided=r["n_undecided"], bracket_proven=r["bracket_proven"],
                  undecided_at=r["undecided_at"], model_fingerprint=r["fingerprint"],
                  time_limit_hit=any(bool(p.get("time_limit_hit")) for p in r["probes"]),
                  solve_wall_s=sum(float(p["wall_s"] or 0.0) for p in r["probes"]))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if spec.get("report_plan") and not math.isnan(r["required"]):
        try:                                     # a failed threshold run keeps the cell's bisection result
            at = load_config(overrides=deep_merge(cfg, {"wtp": {"uplift_usd_per_mwh": float(r["required"])}}))
            s = runner.run(_ROOT, at, out / "threshold_plan", inputs=inputs)
            fields.update({f"threshold_{k}": s.get(k) for k in THRESHOLD_KEYS})
        except Exception as exc:
            fields.update(threshold_status="error", threshold_error=f"{type(exc).__name__}: {exc}")
    meta = runner.run_metadata(_ROOT, cfg, inputs, wall_s=time.perf_counter() - t0, frontier=dict(spec), result=fields)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return fields


def _inputs_for(cfg: dict):
    """The worker's default inputs when the run reads the same files and siting scenario, else None (read per run)."""
    default = load_config()
    same = cfg["inputs"] == default["inputs"] and cfg["siting"]["scenario"] == default["siting"]["scenario"]
    return _INPUTS if same else None


def _one(run: dict, out_dir: str) -> dict:
    """One run (or frontier cell) inside a worker; the row's wall_s spans the whole run, a frontier cell's whole bisection."""
    t0 = time.perf_counter()
    try:
        cfg = run_config(run)
        inputs = _inputs_for(cfg)
        if run.get("frontier"):
            fields = _frontier(run, out_dir, inputs)
        else:
            fields = _scalars(runner.run(_ROOT, cfg, Path(out_dir) / run["run_id"], inputs=inputs))
    except Exception as exc:  # recorded, the batch continues
        fields = dict(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=3))
    return _row(run, time.perf_counter() - t0, **fields)


def admit_workers(requested: int, *, solves_per_worker: int = 1, memory_gb_per_worker: float = MEMORY_GB_PER_WORKER) -> int:
    """Workers x concurrent single-thread solves per worker <= physical cores, and workers x solves x the memory estimate
    within the host budget (integrated.solver.size_fan_out, which refuses to launch when memory is unknown or one worker
    does not fit)."""
    k = max(1, int(solves_per_worker))
    return size_fan_out(max(1, int(requested)), memory_gb_per_worker=memory_gb_per_worker * k, threads=1, solves_per_worker=k)[0]


@contextmanager
def single_threaded_children():
    """Workers spawned inside inherit one-thread BLAS/OpenMP pools; the caller's environment is restored afterwards."""
    old = {k: os.environ.get(k) for k in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _cost_rank(run: dict) -> int:
    """Submission order, slowest first: frontier l3 cells, single L3 runs, frontier deploy cells, the rest."""
    target = (run.get("frontier") or {}).get("target")
    if target == "l3":
        return 0
    if target is None and run["lens"] == "public_min_support":
        return 1
    return 2 if target else 3


def _json(value):
    return value.item() if isinstance(value, np.generic) else str(value)


def _read_partial(path: Path, run_ids: set) -> dict:
    """Rows of a summary.partial.jsonl for these run_ids (a line cut short by a kill is skipped)."""
    rows = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("run_id") in run_ids and isinstance(row.get("status"), str) and row["status"]:
            rows[row["run_id"]] = row
    return rows


def _stop(pool: ProcessPoolExecutor) -> None:
    """Drop queued runs and end the workers still running (an interrupted batch does not wait for them)."""
    workers = list((getattr(pool, "_processes", None) or {}).values())     # shutdown() drops this map
    pool.shutdown(wait=False, cancel_futures=True)
    for p in workers:
        p.terminate()


def run_experiments(root, names, out_dir, *, workers=None, scenarios_path=None, resume: bool = False, worker=_one,
                    initializer=_init_worker) -> pd.DataFrame:
    """Run the named grids (plan.csv) through one process pool, slowest runs first (_cost_rank), and record one row per run:
    every scalar of its summary or a frontier cell's result, in summary.partial.jsonl as runs finish and in summary.csv
    (plan order, union of the rows' keys) at the end. A worker that dies breaks the pool: the runs it leaves unfinished
    get an error row "worker died" (not in the partial file). ``resume`` keeps the partial rows of the same plan and runs
    only the others. experiments_meta.json is written before the first run (status running) and again at the end (done
    or interrupted) with the git state, worker counts and the runs that share a model fingerprint."""
    path = Path(scenarios_path or DEFAULT_SCENARIOS)
    scen = load_scenarios(path)
    runs = [r for name in names for r in expand(name, scen[name])]
    configs = [run_config(r) for r in runs]
    identity = provenance.execution_identity(Path(root), configs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan, partial, meta_path = out / "plan.csv", out / "summary.partial.jsonl", out / "experiments_meta.json"
    text = pd.DataFrame([dict(r, overrides=json.dumps(r["overrides"]), grid=json.dumps(r["grid"], default=str), oat_level=_cell(r["oat_level"]),
                              frontier=json.dumps(r["frontier"]) if r.get("frontier") else "", resolved_config=json.dumps(cfg, sort_keys=True))
                         for r, cfg in zip(runs, configs, strict=True)]).to_csv(index=False)
    rows, previous = {}, {}
    if resume:
        if not plan.exists() or plan.read_text() != text:
            raise ValueError(f"cannot resume: {plan} is missing or differs from the plan of {list(names)}")
        previous = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if previous.get("status") == "invalidated" or previous.get("execution_identity_unchanged") is False:
            raise ValueError("cannot resume: saved results were invalidated by an execution identity change; use a new output directory")
        if previous.get("execution_identity_sha256") != identity["sha256"]:
            raise ValueError("cannot resume: source, inputs, resolved configuration or environment changed (or old identity is missing); use a new output directory")
        rows = _read_partial(partial, {r["run_id"] for r in runs})
        # A killed write can leave a partial JSON object without a newline. Rewrite the recoverable rows atomically
        # before appending, so the next successful result cannot be joined to that invalid tail and lost on recovery.
        repaired = partial.with_suffix(".tmp")
        repaired.write_text("".join(json.dumps(row, default=_json) + "\n" for row in rows.values()))
        repaired.replace(partial)
    else:
        plan.write_text(text)
        partial.unlink(missing_ok=True)
    provenance.write_json_atomic(out / "execution_identity.json", identity)
    requested = int(workers or physical_cores())
    todo = sorted((r for r in runs if r["run_id"] not in rows), key=_cost_rank)
    # an L3 run solves up to solver.l3_workers window starts at once (model.solve_public_min_support clamps it to the cores)
    k = max((min(int(run_config(r)["solver"]["l3_workers"]), physical_cores()) for r in todo if r["lens"] == "public_min_support"), default=1)
    n_workers = admit_workers(min(requested, max(1, len(todo))), solves_per_worker=k)
    meta = dict(status="running", experiments=list(names), n_runs=len(runs), n_resumed=len(rows), workers_requested=requested,
                workers=n_workers, solves_per_worker=k, threads_per_worker=1, physical_cores=physical_cores(),
                memory_gb_per_worker=MEMORY_GB_PER_WORKER * k,
                scenarios_path=str(path), scenarios_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                plan_sha256=hashlib.sha256(text.encode()).hexdigest(), **runner.git_state(Path(root)),
                execution_identity_sha256=identity["sha256"],
                resumed_from={k: previous.get(k) for k in ("git_commit", "git_dirty", "git_diff_sha256")} if previous else None)
    provenance.write_json_atomic(meta_path, meta)
    t0, pool, done, died = time.perf_counter(), None, False, []
    try:
        with single_threaded_children():
            pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"), initializer=initializer,
                                       initargs=(str(root),) if initializer else ())
            futures = {}
            for r in todo:
                try:
                    futures[pool.submit(worker, r, str(out))] = r
                except BrokenProcessPool:                  # it broke while runs were still being submitted
                    break
            for f in as_completed(futures):
                r = futures[f]
                try:
                    row = f.result()
                except BrokenProcessPool:
                    continue
                except Exception as exc:                   # the worker function itself failed (e.g. an unpicklable result)
                    row = _row(r, None, status="error", error=f"{type(exc).__name__}: {exc}")
                rows[r["run_id"]] = row
                with open(partial, "a") as fh:
                    fh.write(json.dumps(row, default=_json) + "\n")
        pool.shutdown(wait=True)
        died = [r["run_id"] for r in todo if r["run_id"] not in rows]
        rows.update({r["run_id"]: _row(r, None, status="error", error="worker died") for r in todo if r["run_id"] in died})
        done = True
    finally:
        if pool is not None and not done:
            _stop(pool)
        df = pd.DataFrame([rows[r["run_id"]] for r in runs if r["run_id"] in rows])
        df.to_csv(out / "summary.csv", index=False)
        cols = ["run_id", "experiment", "model_fingerprint"]
        fps = df[cols].dropna() if "model_fingerprint" in df else pd.DataFrame(columns=cols)
        groups = fps.groupby("model_fingerprint").run_id.apply(list)
        end_identity = provenance.execution_identity(Path(root), configs)["sha256"]
        unchanged = end_identity == identity["sha256"]
        meta.update(status=("done" if done else "interrupted") if unchanged else "invalidated", wall_s=time.perf_counter() - t0, n_done=len(df),
                    execution_identity_end_sha256=end_identity, execution_identity_unchanged=unchanged,
                    n_error=int((df.status == "error").sum()) if "status" in df else 0, n_worker_died=len(died), worker_died=died,
                    git_commit_end=runner.git_state(Path(root))["git_commit"] if unchanged else None,
                    n_distinct_models=fps.groupby("experiment").model_fingerprint.nunique().to_dict(),
                    duplicate_models={fp: ids for fp, ids in groups.items() if len(ids) > 1})
        provenance.write_json_atomic(meta_path, meta)
    if not unchanged:
        raise RuntimeError("source, inputs, configuration or environment changed during the batch; saved results are marked invalidated")
    return df

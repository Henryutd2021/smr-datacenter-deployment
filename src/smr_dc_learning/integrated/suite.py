"""Complete, isolated and resumable runs of the shared national model.

The two fixed entrypoints change only the objective. No optimization equations,
policy definitions or statistical estimators are implemented in this module.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import sys
import time
import traceback
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from smr_dc_learning.integrated import ROOT, experiments, ledgers, monte_carlo, outputs, runner, schema, solver
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated.suite_catalog import SUPPORTED_OBJECTIVES, build_suite_plan
from smr_dc_learning.integrated.suite_state import (
    atomic_json,
    stable_hash,
    suite_lock,
    verify_completion,
    write_completion,
)

_CONTEXT = None


class _TaskExecutionAborted(Exception):
    """Transport returned rows across a failed executor boundary."""

    def __init__(self, cause, rows):
        super().__init__(str(cause))
        self.cause = cause
        self.rows = list(rows)


def _jsonable(value):
    """Strict JSON for state files; missing numerical observations remain null."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, 'item'):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _provenance(plan, tables):
    sources = outputs.source_hashes(ROOT)
    for directory in ('src', 'scripts'):
        for path in sorted((ROOT / directory).rglob('*.py')):
            sources[str(path.relative_to(ROOT))] = schema.sha256_of(path)
    sources['pyproject.toml'] = schema.sha256_of(ROOT / 'pyproject.toml')
    inputs = {}
    input_dir = Path(tables['dir'])
    for path in sorted(input_dir.rglob('*')):
        if path.is_file() and path.suffix in {'.parquet', '.csv', '.json', '.yaml', '.xlsx'}:
            inputs[str(path.resolve())] = schema.sha256_of(path)
    # Use the same root-relative/explicit-absolute paths as the forecast and
    # price loaders. A custom source at an unchanged path must invalidate resume
    # when its bytes change, including snapshots outside the prepared directory.
    cfg = plan['config']
    forecast_path = ROOT / cfg['demand']['macro']['forecasts_config']
    forecast = P.load_yaml(forecast_path)
    manifest_path = ROOT / forecast['manifest']
    manifest = json.loads(manifest_path.read_text())
    forecast_files = [forecast_path, manifest_path, ROOT / manifest['normalized']['path'],
                      ROOT / cfg.get('inputs', {}).get('electricity_price_index', manifest['price_index']['path'])]
    forecast_files.extend(ROOT / item['path'] for item in manifest['snapshots'].values())
    for path in forecast_files:
        inputs[str(path.resolve())] = schema.sha256_of(path)
    frames = {}
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            digest = hashlib.sha256()
            digest.update(json.dumps(list(map(str, table.columns))).encode())
            digest.update(json.dumps(list(map(str, table.dtypes))).encode())
            digest.update(pd.util.hash_pandas_object(table, index=True).values.tobytes())
            frames[name] = digest.hexdigest()
    versions = {'python': sys.version}
    for name in ('numpy', 'pandas', 'pyomo', 'gurobipy', 'scipy'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return _jsonable(dict(plan=plan, source_sha256=sources, input_sha256=inputs,
                          loaded_table_sha256=frames, versions=versions))


def _validate_plan(plan):
    objective = plan['objective']
    if objective not in SUPPORTED_OBJECTIVES or plan['config']['model']['objective'] != objective:
        raise ValueError('suite objective is inconsistent')
    if plan['mc']['stage'] != 'full':
        raise ValueError('a complete suite requires full Monte Carlo')
    tasks = plan['tasks']
    ids = set()
    for task in tasks:
        relative = Path(task['relative_dir'])
        if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                or task['task_id'] != relative.as_posix() or task['task_id'] in ids):
            raise ValueError('unsafe or duplicate suite task path')
        ids.add(task['task_id'])
        if task['overrides'].get('objective') != objective:
            raise ValueError('task objective differs from suite objective')
        if task['family'] not in ('policies', 'matrix', 'frontier', 'monte_carlo'):
            raise ValueError(f"unknown task family {task['family']}")
    counts = {key: sum(t['family'] == key for t in tasks)
              for key in ('policies', 'matrix', 'frontier', 'monte_carlo')}
    counts['total'] = len(tasks)
    if counts != plan['counts']:
        raise ValueError('task counts differ from suite manifest')


def _init_worker(context):
    global _CONTEXT
    _CONTEXT = context


def _task_fingerprint(context, task):
    return stable_hash(_jsonable({'suite': context['fingerprint'], 'task': task}))


def _safe_output(base, relative):
    path = base / relative
    if base.resolve() not in path.resolve().parents:
        raise ValueError(f'task output escapes suite: {relative}')
    for parent in (path, *path.parents):
        if parent == base:
            break
        if parent.is_symlink():
            raise ValueError(f'task output must not traverse a symlink: {parent}')
    return path


def _audit_run(directory, objective, config):
    head = json.loads((directory / 'summary.json').read_text())
    meta = json.loads((directory / 'run_meta.json').read_text())
    model = config['model']
    years = set(range(int(model['start_year']), int(model['start_year']) + int(model['decision_years'])))
    if head.get('objective') != objective or meta.get('model', {}).get('objective') != objective:
        raise ValueError('saved objective does not match requested objective')
    if head.get('simulated_years') != [min(years), max(years)]:
        raise ValueError('saved run does not cover the requested decision horizon')
    for name in ('anchor_demand_by_cluster_year', 'coalition_ledger', 'policy_ledger'):
        observed = pd.read_csv(directory / f'{name}.csv', usecols=['year'])
        if set(observed.year) != years:
            raise ValueError(f'{name} has missing or unexpected execution years')
    solves = pd.read_csv(directory / 'solves.csv')
    if set(solves.year) != years or set(solves.objective_mode) != {objective}:
        raise ValueError('solve records have incomplete years or a different objective')
    if (solves.status.isin(['infeasible', 'inf_or_unbd', 'unbounded']).any()
            or pd.to_numeric(solves.objective_usd, errors='coerce').isna().any()):
        raise ValueError('solve records contain an invalid solution')
    for name in ('deployment_by_site_design_year', 'buyer_bill_ledger', 'manufacturer_orderbook',
                 'grid_delivery_constraints', 'learning_clock', 'window_costs', 'objective_audit'):
        if not (directory / f'{name}.csv').is_file():
            raise ValueError(f'missing result ledger {name}')
    head.update(ledgers.solver_quality(solves))
    return head, head['nonoptimal_solves']


def _run_task(task):
    context = _CONTEXT
    base = Path(context['out_dir'])
    target = _safe_output(base, task['relative_dir'])
    fingerprint = _task_fingerprint(context, task)
    cfg = copy.deepcopy(context['config'])
    experiments.validate_cell_overrides(cfg, task.get('overrides'), task.get('demand_overrides'))
    if task.get('demand_overrides'):
        P._deep_update(cfg['demand'], copy.deepcopy(task['demand_overrides']))
    overrides = copy.deepcopy(task['overrides'])
    # Solver threads are an execution setting sized per machine (run_suite), never part of the task fingerprint.
    if context.get('threads') is not None:
        overrides['solver'] = dict(overrides.get('solver', {}), threads=int(context['threads']))
    # All workers in this objective's suite share persisted decision-neutral work.
    # This execution path is deliberately added after _task_fingerprint above.
    overrides['run_cache_dir'] = str(base / '.run_cache')
    effective = copy.deepcopy(cfg)
    P._deep_update(effective['model'], overrides)
    saved = verify_completion(target, fingerprint)
    if saved is not None:
        try:
            head, limited = _audit_run(target, context['objective'], effective)
            return _jsonable(dict(
                task_id=task['task_id'], family=task['family'], policy_case=task['policy_id'],
                draw_id=task.get('draw_id'), objective=context['objective'], run_status='completed',
                reused=True, nonoptimal_solves=limited,
                headline={k: v for k, v in head.items() if not isinstance(v, (list, dict))},
            ))
        except (MemoryError, BrokenProcessPool):
            raise
        except Exception:
            pass
    started = time.time()
    token = hashlib.sha256(task['task_id'].encode()).hexdigest()[:20]
    attempt = base / '.attempts' / f'{token}-{uuid.uuid4().hex}'
    attempt.mkdir(parents=True, exist_ok=False)
    row = dict(task_id=task['task_id'], family=task['family'], policy_case=task['policy_id'],
               draw_id=task.get('draw_id'), objective=context['objective'], run_status='failed',
               reused=False, headline={}, nonoptimal_solves=0)
    try:
        cases = context['policy_cases']
        if task.get('policy_overrides'):
            cases = dict(cases)
            cases[task['policy_id']] = replace(cases[task['policy_id']], **task['policy_overrides'])
        run_id = context['objective'] + '__' + task['task_id'].replace('/', '__')
        checkpoint_options = {}
        if context.get('annual_checkpoints', False):
            # An attempt can be interrupted or renamed. Committed years belong
            # to the stable task, and the annual reader must validate any manifest.
            checkpoint_dir = _safe_output(base, f'.checkpoints/{token}')
            manifest = checkpoint_dir / 'checkpoint.json'
            checkpoint_options = dict(checkpoint_dir=checkpoint_dir,
                                      resume=manifest.exists() or manifest.is_symlink())
        with (attempt / 'execution.log').open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
            print(f"task={task['task_id']} objective={context['objective']} fingerprint={fingerprint}", flush=True)
            runner.run_case(cfg, context['tables'], run_id=run_id, out_dir=attempt,
                            policy_id=task['policy_id'], overrides=overrides,
                            draw=copy.deepcopy(task.get('draw')), siting_scenario=task.get('siting_scenario'),
                            policy_cases=cases, log=lambda message: print(message, flush=True), write=True,
                            **checkpoint_options)
            head, limited = _audit_run(attempt, context['objective'], effective)
        row.update(run_status='completed', nonoptimal_solves=limited,
                   headline={k: v for k, v in head.items() if not isinstance(v, (list, dict))},
                   wall_s=round(time.time() - started, 3))
        row = _jsonable(row)
        write_completion(attempt, fingerprint, row)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            os.replace(target, base / '.attempts' / f'{token}-superseded-{uuid.uuid4().hex}')
        os.replace(attempt, target)
    except (MemoryError, BrokenProcessPool):
        raise
    except Exception as exc:
        row.update(run_status='failed', headline={}, nonoptimal_solves=0, reused=False,
                   error_type=type(exc).__name__, error_message=str(exc),
                   attempt_dir=str(attempt.relative_to(base)), wall_s=round(time.time() - started, 3))
        (attempt / 'failure.txt').write_text(traceback.format_exc())
        atomic_json(attempt / 'failure.json', _jsonable(row))
    atomic_json(base / '.task_state' / f'{token}.json', _jsonable(row))
    return row


def _execute_tasks(tasks, context, workers, log):
    """Bound the submission queue and share prepared inputs once per worker."""
    global _CONTEXT
    rows = []
    if not tasks:
        return rows
    families = {task['family'] for task in tasks}
    phase = next(iter(families)) if len(families) == 1 else 'deterministic'

    def record(row):
        rows.append(row)
        token = hashlib.sha256(row['task_id'].encode()).hexdigest()[:20]
        # The parent records every returned row, including reused tasks and
        # exceptions delivered by a worker before _run_task can save state.
        atomic_json(Path(context['out_dir']) / '.task_state' / f'{token}.json', _jsonable(row))
        log(f"{len(rows)}/{len(tasks)} {row['run_status']}: {row['task_id']}"
            + (' (reused)' if row.get('reused') else '')
            + (f" — {row.get('error_type', 'Error')}: {row.get('error_message', '')}"
               if row['run_status'] == 'failed' else ''))
        atomic_json(Path(context['out_dir']) / 'progress.json', {
            'objective': context['objective'], 'phase': phase,
            'phase_tasks': len(tasks), 'phase_returned': len(rows),
            'phase_failed': sum(r['run_status'] != 'completed' for r in rows),
        })

    pool = None
    pending = {}
    try:
        if workers == 1:
            _init_worker(context)
            for task in tasks:
                _check_resources()
                try:
                    record(_run_task(task))
                finally:
                    # Pyomo models contain cycles; release one trajectory before
                    # constructing the next national model in this process.
                    gc.collect()
            return rows
        pool = ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                   mp_context=multiprocessing.get_context('spawn'),
                                   initializer=_init_worker, initargs=(context,))
        iterator = iter(tasks)
        exhausted = False
        while pending or not exhausted:
            _check_resources()
            while len(pending) < 2 * workers and not exhausted:
                task = next(iterator, None)
                if task is None:
                    exhausted = True
                    break
                try:
                    pending[pool.submit(_run_task, task)] = task
                except (BrokenProcessPool, MemoryError):
                    raise
                except Exception as exc:
                    record(_worker_failure(task, context, exc))
            if pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Iterate in submission order so an unordered done set cannot
                # conceal successful results preceding a broken-pool result.
                for future in [future for future in pending if future in done]:
                    task = pending.pop(future)
                    try:
                        row = future.result()
                    except (BrokenProcessPool, MemoryError):
                        raise
                    except Exception as exc:
                        row = _worker_failure(task, context, exc)
                    record(row)
        return rows
    except BaseException as exc:
        # Preserve other results already delivered by the pool. A broken pool
        # does not identify which pending model failed, so leave those unrun.
        for future, task in list(pending.items()):
            if future.done() and not future.cancelled():
                try:
                    row = future.result()
                except (BrokenProcessPool, MemoryError):
                    continue
                except Exception as error:
                    row = _worker_failure(task, context, error)
                except BaseException:
                    continue
                record(row)
        if pool is not None:
            for future in pending:
                future.cancel()
            _stop_pool(pool)
            pool = None
        raise _TaskExecutionAborted(exc, rows) from exc
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        _CONTEXT = None


def _check_resources():
    from smr_dc_learning.integrated.resources import current_guard

    guard = current_guard()
    if guard is not None:
        guard.check()


def _stop_pool(pool):
    """Cancel queued work and stop running workers before waiting for cleanup."""
    from smr_dc_learning.integrated.resources import current_guard

    guard = current_guard()
    if guard is not None:
        # Discover solver children before terminating their worker parents;
        # newly spawned children may not have reached a watchdog sample yet.
        guard.stop_descendants()
    # Snapshot before shutdown clears the mapping. Python 3.10–3.13 have no
    # public worker termination API; plain terminate is insufficient if a
    # native solve or inherited signal handler ignores SIGTERM.
    processes = list((getattr(pool, '_processes', None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 1
    for process in processes:
        process.join(timeout=max(0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    deadline = time.monotonic() + 1
    for process in processes:
        process.join(timeout=max(0, deadline - time.monotonic()))
    pool.shutdown(wait=False, cancel_futures=True)


def _worker_failure(task, context, exc):
    return dict(task_id=task['task_id'], family=task['family'], policy_case=task['policy_id'],
                draw_id=task.get('draw_id'), objective=context['objective'], run_status='failed',
                reused=False, headline={}, error_type=type(exc).__name__, error_message=str(exc),
                nonoptimal_solves=0)


class _MCExecutor:
    def __init__(self, context, tasks):
        self.context = context
        self.expected = {task['task_id']: task for task in tasks}
        self.rows = []

    def __call__(self, worker, jobs, workers, log):
        if worker is not monte_carlo._full_job:
            raise ValueError('suite Monte Carlo must use the full optimization stage')
        tasks = []
        for job in jobs:
            row, policy_id = job[2], job[3]
            task_id = f"monte_carlo/runs/draw{int(row['draw_id']):04d}_{policy_id}"
            if task_id not in self.expected:
                raise ValueError(f'unplanned Monte Carlo task: {task_id}')
            task = copy.deepcopy(self.expected[task_id])
            task['draw'] = monte_carlo.draw_dict(row)
            if job[4].get('objective') != self.context['objective']:
                raise ValueError('Monte Carlo target differs from suite objective')
            P._deep_update(task['overrides'], copy.deepcopy(job[4]))
            tasks.append(task)
        if len(tasks) != len(self.expected) or {t['task_id'] for t in tasks} != set(self.expected):
            raise ValueError('Monte Carlo sampling did not produce every planned task')
        try:
            self.rows = _execute_tasks(tasks, self.context, workers, log)
        except _TaskExecutionAborted as exc:
            self.rows = exc.rows
            raise exc.cause
        result = []
        for row in self.rows:
            item = dict(row['headline'], draw_id=row['draw_id'], policy_case=row['policy_case'],
                        run_status=row['run_status'], wall_s=row.get('wall_s'))
            if row['run_status'] != 'completed':
                item.update(error_type=row.get('error_type'), error_message=row.get('error_message'))
            result.append(item)
        return result


CONTRACT_BOUND_PREFIX = 'matrix/K_existing_contract_bounds/'


def contract_bounds(heads: pd.DataFrame) -> pd.DataFrame:
    """The unknown-contract bound cells (locked / open / turnover) next to the main result of the same policy case.

    ``open`` is the upper bound on the stock an SMR may win; the main result keeps unknown contracts locked. No new
    mechanism: the cells are the K_existing_contract_bounds matrix runs, reported together by default."""
    cells = heads[heads.task_id.astype(str).str.startswith(CONTRACT_BOUND_PREFIX)]
    if cells.empty:
        return pd.DataFrame(columns=['contract_case', *heads.columns])
    policy = cells.policy_case.iloc[0]
    main = heads[heads.family.eq('policies') & heads.policy_case.eq(policy)].assign(contract_case='main_result')
    cells = cells.assign(contract_case=cells.task_id.astype(str).str[len(CONTRACT_BOUND_PREFIX):])
    out = pd.concat([main, cells], ignore_index=True)
    return out[['contract_case', *[c for c in out.columns if c != 'contract_case']]]


def _summarize(out, rows, *, aggregate=True):
    destination = out / 'summary'
    destination.mkdir(exist_ok=True)
    fields = ['task_id', 'family', 'policy_case', 'draw_id', 'objective', 'run_status']
    status = pd.DataFrame([{k: v for k, v in r.items() if k != 'headline'} for r in rows])
    if status.empty:
        status = pd.DataFrame(columns=fields)
    status.to_csv(destination / 'task_status.csv', index=False)
    heads = pd.DataFrame([dict(r['headline'], task_id=r['task_id'], family=r['family'],
                              policy_case=r['policy_case'], draw_id=r.get('draw_id'),
                              run_status=r['run_status']) for r in rows])
    if heads.empty:
        heads = pd.DataFrame(columns=fields)
    heads.to_csv(destination / 'all_runs.csv', index=False)
    contract_bounds(heads).to_csv(destination / 'contract_bounds.csv', index=False)
    for family, name in [('policies', 'policy_summary.csv'), ('matrix', 'matrix_summary.csv'),
                         ('frontier', 'frontier_summary.csv')]:
        folder = out / family
        folder.mkdir(exist_ok=True)
        heads[heads.family.eq(family)].to_csv(folder / name, index=False)
    # Aggregate one run at a time, avoiding loading 97 national ledgers together.
    deployment, demand = [], []
    for row in rows if aggregate else []:
        if row['run_status'] != 'completed' or row['family'] == 'monte_carlo':
            continue
        directory = out / row['task_id']
        dep = pd.read_csv(directory / 'deployment_by_site_design_year.csv')
        if len(dep):
            group = dep.groupby(['order_year', 'design'], as_index=False).agg(
                mwe=('mwe', 'sum'), modules=('modules', 'sum'), n_sites=('site_id', 'nunique'))
            deployment.append(group.assign(task_id=row['task_id'], objective=row['objective']))
        frame = pd.read_csv(directory / 'anchor_demand_by_cluster_year.csv', usecols=[
            'year', 'demand_envelope_mw', 'demand_realized_smr_mw', 'demand_outside_mw'])
        demand.append(frame.groupby('year', as_index=False).sum().assign(
            task_id=row['task_id'], objective=row['objective']))
    (pd.concat(deployment, ignore_index=True) if deployment else pd.DataFrame(
        columns=['order_year', 'design', 'mwe', 'modules', 'n_sites', 'task_id', 'objective'])).to_csv(
            destination / 'deployment_by_year.csv', index=False)
    (pd.concat(demand, ignore_index=True) if demand else pd.DataFrame(columns=[
        'year', 'demand_envelope_mw', 'demand_realized_smr_mw', 'demand_outside_mw',
        'task_id', 'objective'])).to_csv(destination / 'supply_by_year.csv', index=False)


def _suite_solver_quality(rows, *, complete):
    """Aggregate disclosed evidence separately from task execution completion."""
    heads = [row['headline'] for row in rows if row['run_status'] == 'completed']
    qualities = [head.get('solver_quality', 'unknown') for head in heads]
    quality = ('nonoptimal' if 'nonoptimal' in qualities else
               'optimal' if complete and qualities and all(q == 'optimal' for q in qualities) else 'unknown')
    infinite = any(head.get('mip_gap_infinite', False) for head in heads)
    gaps = [head['max_mip_gap'] for head in heads if head.get('max_mip_gap') is not None]
    statuses = {status for head in heads for status in head.get('solver_statuses', '').split('|') if status}
    return dict(
        solver_quality_scope='recorded_window_solves_in_completed_tasks', solver_quality=quality,
        solver_records=sum(head.get('solver_records', 0) for head in heads),
        solver_statuses='|'.join(sorted(statuses)),
        nonoptimal_solves=sum(row.get('nonoptimal_solves', row['headline'].get('nonoptimal_solves', 0)) for row in rows),
        max_mip_gap=max(gaps) if gaps and not infinite else None, mip_gap_infinite=infinite,
        missing_mip_gap_solves=sum(head.get('missing_mip_gap_solves', 0) for head in heads),
    )


def run_suite(plan: dict, *, output_root: Path, workers: int, tables: dict | None = None, log=print,
              annual_checkpoints: bool = False) -> dict:
    """Run every catalog task, safely reusing only intact matching completions."""
    global _CONTEXT

    plan = copy.deepcopy(plan)
    _validate_plan(plan)
    if workers < 1:
        raise ValueError('workers must be positive')
    out = Path(output_root).resolve() / plan['objective']
    try:
        with suite_lock(out):
            return _run_suite_locked(plan, out, workers, tables, log, annual_checkpoints=annual_checkpoints)
    finally:
        _CONTEXT = None
        gc.collect()


def _run_suite_locked(plan, out, workers, tables, log, *, annual_checkpoints=False):
    from smr_dc_learning.integrated.resources import ResourceLimitExceeded, run_guard

    settings = plan['config']['model'].get('solver', {})
    manifest = out / 'manifest.json'
    existing_manifest = json.loads(manifest.read_text()) if manifest.exists() else None
    if existing_manifest is None:
        existing_files = {path.name for path in out.iterdir()} - {'.suite.lock'}
        prior_status = out / 'suite_status.json'
        retry_preflight = (existing_files <= {'suite_status.json', 'suite_error.json'}
                           and prior_status.exists()
                           and json.loads(prior_status.read_text()).get('preflight') is True)
        if existing_files and not retry_preflight:
            raise ValueError('unrecognized nonempty suite directory; use a different --output-root')

    rows = []
    failure = None
    error_traceback = None
    fingerprint = None
    threads = None
    validated = False
    try:
        # Acquire the shared national-run lock and check memory before loading
        # large input frames. Do not publish telemetry into an unvalidated run.
        with run_guard(settings, output_dir=None) as guard:
            workers, threads = solver.size_fan_out(
                workers, memory_gb_per_worker=settings.get('run_memory_gb'),
                memory_fraction=settings.get('memory_fraction', .8),
                reserve_gb=settings.get('memory_reserve_gb', 0),
                memory_limit_gb=settings.get('memory_limit_gb'),
                solves_per_worker=solver.concurrent_window_solves(plan['config']['model']))
            log(f"fan-out: {workers} worker(s) x {threads} solver thread(s) on {solver.physical_cores()} physical cores, "
                f"{solver.available_memory_gb():.0f} GB available")
            if tables is None:
                tables = runner.load_tables(plan['config'])
            _check_resources()
            if tables.get('run_selection'):
                raise ValueError('full suite does not accept a national optimization subset')
            provenance = _provenance(plan, tables)
            fingerprint = stable_hash(provenance)
            if existing_manifest is not None:
                if existing_manifest.get('fingerprint') != fingerprint:
                    raise ValueError('suite fingerprint/configuration changed; use a different --output-root to preserve existing results')
            else:
                atomic_json(manifest, dict(fingerprint=fingerprint,
                                           created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                           **provenance))
            validated = True
            from smr_dc_learning.integrated.experiments import _archive_generated_outputs

            archive = _archive_generated_outputs(out / 'monte_carlo', monte_carlo.MC_GENERATED_OUTPUTS)
            if archive is not None:
                log(f'Previous Monte Carlo summaries archived for recovery: {archive}')
            error_archive = _archive_generated_outputs(out, ('suite_error.json',))
            if error_archive is not None:
                log(f'Previous suite error archived for recovery: {error_archive}')
            if guard is not None:
                guard.set_output_dir(out)
            context = dict(config=plan['config'], tables=tables, objective=plan['objective'],
                           policy_cases=pol.load_policy_cases(ROOT / 'config/integrated/policy_cases.yaml'),
                           out_dir=str(out), fingerprint=fingerprint, threads=threads,
                           annual_checkpoints=annual_checkpoints)
            atomic_json(out / 'suite_status.json', dict(status='running', objective=plan['objective'],
                                                      expected=plan['counts']['total'], fingerprint=fingerprint,
                                                      workers=workers, solver_threads=threads,
                                                      annual_checkpoints=annual_checkpoints))
            deterministic = [t for t in plan['tasks'] if t['family'] != 'monte_carlo']
            try:
                rows.extend(_execute_tasks(deterministic, context, workers, log))
            except _TaskExecutionAborted as exc:
                rows.extend(exc.rows)
                raise exc.cause
            _check_resources()
            mc_tasks = [t for t in plan['tasks'] if t['family'] == 'monte_carlo']
            executor = _MCExecutor(context, mc_tasks)
            if mc_tasks:
                try:
                    monte_carlo.run_monte_carlo(
                        plan['config'], plan['mc'], tables, out / 'monte_carlo', stage='full', workers=workers,
                        overrides={'objective': plan['objective']},   # threads come from the context, not the task fingerprint
                        log=log, execute_jobs=executor, annual_checkpoints=annual_checkpoints,
                    )
                finally:
                    rows.extend(executor.rows)
            _check_resources()
            _summarize(out, rows)
            if stable_hash(_provenance(plan, tables)) != fingerprint:
                raise RuntimeError('source or input data changed during suite execution; results cannot be certified as one run')
    except (Exception, KeyboardInterrupt, ResourceLimitExceeded) as exc:
        if not validated and (existing_manifest is not None
                              or not isinstance(exc, (KeyboardInterrupt, ResourceLimitExceeded, MemoryError))):
            raise
        failure = exc
        error_traceback = traceback.format_exc()
        # Exception tracebacks otherwise keep the interrupted Pyomo model alive
        # throughout recovery, even after _CONTEXT has been cleared.
        seen = set()
        causes = [exc]
        while causes:
            cause = causes.pop()
            if cause is None or id(cause) in seen:
                continue
            seen.add(id(cause))
            traceback.clear_frames(cause.__traceback__)
            causes.extend((cause.__cause__, cause.__context__))
        gc.collect()

    ids = {row['task_id'] for row in rows}
    unrun = [dict(task_id=task['task_id'], family=task['family'], policy_case=task['policy_id'],
                  draw_id=task.get('draw_id'), objective=plan['objective'], run_status='unrun',
                  reused=False, headline={}, nonoptimal_solves=0)
             for task in plan['tasks'] if task['task_id'] not in ids]
    if validated and failure is not None:
        try:
            # Fatal cleanup uses compact returned rows; it must not reload
            # national ledgers while handling a memory limit or interruption.
            _summarize(out, [*rows, *unrun], aggregate=False)
            mc_rows = [row for row in [*rows, *unrun] if row['family'] == 'monte_carlo']
            if mc_rows:
                (out / 'monte_carlo').mkdir(exist_ok=True)
                pd.DataFrame([dict(row['headline'], draw_id=row['draw_id'],
                                   policy_case=row['policy_case'], run_status=row['run_status'],
                                   error_type=row.get('error_type'), error_message=row.get('error_message'))
                              for row in mc_rows]).to_csv(out / 'monte_carlo/draw_results.csv', index=False)
        except (Exception, KeyboardInterrupt, ResourceLimitExceeded) as exc:
            log(f'Partial summary could not be completed: {type(exc).__name__}: {exc}')

    error = f'{type(failure).__name__}: {failure}' if failure is not None else None
    if error is not None:
        log(f'Suite stopped: {error}')
        atomic_json(out / 'suite_error.json', dict(error=error, traceback=error_traceback))
    completed = sum(row['run_status'] == 'completed' for row in rows)
    expected = plan['counts']['total']
    complete = (failure is None and completed == expected and len(rows) == len(ids)
                and ids == {t['task_id'] for t in plan['tasks']})
    status = 'completed' if complete else 'failed'
    if isinstance(failure, KeyboardInterrupt):
        status = 'interrupted'
    elif isinstance(failure, (ResourceLimitExceeded, MemoryError)):
        status = 'resource_exhausted'
    report = dict(status=status, objective=plan['objective'], expected=expected, completed=completed,
                  failed=sum(r['run_status'] == 'failed' for r in rows), missing=len(unrun),
                  reused=sum(bool(r.get('reused')) for r in rows),
                  workers=workers, solver_threads=threads, physical_cores=solver.physical_cores(),
                  annual_checkpoints=annual_checkpoints,
                  fingerprint=fingerprint, output_dir=str(out), error=error, preflight=not validated,
                  finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  **_suite_solver_quality(rows, complete=complete))
    atomic_json(out / 'suite_status.json', report)
    if isinstance(failure, KeyboardInterrupt):
        raise failure
    return report


def main(objective: str, argv: list[str] | None = None) -> int:
    from smr_dc_learning.integrated.resources import ResourceLimitExceeded

    parser = argparse.ArgumentParser(description=f'Run the complete national suite with fixed objective {objective}.')
    parser.add_argument('--workers', type=int, default=None,
                        help='maximum parallel trajectories (default 1); memory and CPU limits may reduce this')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results/integrated_full')
    parser.add_argument('--dry-run', action='store_true', help='print the full scope without loading data or solving')
    parser.add_argument('--annual-checkpoints', action='store_true',
                        help='save committed years per task and automatically resume matching annual checkpoints')
    args = parser.parse_args(argv)
    try:
        solver.suppress_core_dumps()
        plan = build_suite_plan(objective)
        workers = args.workers if args.workers is not None else int(plan['mc'].get('workers', 1))
        if args.dry_run:
            model = plan['config']['model']
            print(json.dumps(dict(objective=objective, counts=plan['counts'],
                                  years=[model['start_year'], model['start_year'] + model['decision_years'] - 1],
                                  policies=list(plan['policies']), excluded=plan['excluded'],
                                  shared_config_hash=plan['shared_config_hash'],
                                  execution=dict(requested_workers=workers, annual_checkpoints=args.annual_checkpoints,
                                                 solver=copy.deepcopy(model.get('solver', {})),
                                                 physical_cores=solver.physical_cores(),
                                                 available_memory_gb=solver.available_memory_gb()),
                                  output_dir=str(args.output_root.resolve() / objective)), indent=2))
            return 0
        report = run_suite(plan, output_root=args.output_root, workers=workers,
                           annual_checkpoints=args.annual_checkpoints)
        print(json.dumps(report, indent=2))
        return 0 if report['status'] == 'completed' else 1
    except (Exception, KeyboardInterrupt, ResourceLimitExceeded) as exc:
        print(f'Full suite did not complete: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1

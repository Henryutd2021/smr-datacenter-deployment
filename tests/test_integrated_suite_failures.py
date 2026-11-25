"""Interrupted suites retain completed work without blaming tasks that never ran."""

import json
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext

import pandas as pd
import pytest

from smr_dc_learning.integrated import suite
from smr_dc_learning.integrated.resources import ResourceLimitExceeded
from tests.test_integrated_suite import small_suite


def _row(task, status='failed'):
    return dict(task_id=task['task_id'], family=task['family'], policy_case=task['policy_id'],
                draw_id=task.get('draw_id'), objective='private_cost', run_status=status,
                reused=False, headline={}, nonoptimal_solves=0,
                error_type='RuntimeError', error_message='isolated task failure')


def test_parent_persists_returned_rows_and_logs_failure_details(tmp_path, monkeypatch):
    plan, _ = small_suite(tmp_path, 'private_cost')
    tasks = plan['tasks'][:2]
    messages = []
    monkeypatch.setattr(suite, '_run_task', _row)
    rows = suite._execute_tasks(tasks, dict(out_dir=str(tmp_path), objective='private_cost'), 1, messages.append)

    saved = [json.loads(path.read_text()) for path in (tmp_path / '.task_state').glob('*.json')]
    assert {row['task_id'] for row in saved} == {row['task_id'] for row in rows}
    assert all('RuntimeError: isolated task failure' in message for message in messages)
    assert json.loads((tmp_path / 'progress.json').read_text())['phase'] == 'deterministic'


def test_broken_pool_aborts_submissions_and_preserves_returned_rows(tmp_path, monkeypatch):
    plan, _ = small_suite(tmp_path, 'private_cost')
    tasks = plan['tasks']
    submitted = []

    class BrokenPool:
        _processes = {}

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, worker, task):
            submitted.append(task['task_id'])
            future = Future()
            if len(submitted) == 1:
                future.set_result(_row(task, 'completed'))
            else:
                future.set_exception(BrokenProcessPool('worker killed'))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(suite, 'ProcessPoolExecutor', BrokenPool)
    monkeypatch.setattr(suite, 'wait', lambda pending, **kwargs: (set(pending), set()))
    context = dict(out_dir=str(tmp_path), objective='private_cost')
    with pytest.raises(BaseException) as stopped:
        suite._execute_tasks(tasks, context, 2, lambda _: None)

    assert isinstance(stopped.value.cause, BrokenProcessPool)
    assert len(stopped.value.rows) == 1
    assert stopped.value.rows[0]['run_status'] == 'completed'
    assert len(submitted) < len(tasks)
    saved = [json.loads(path.read_text()) for path in (tmp_path / '.task_state').glob('*.json')]
    assert len(saved) == 1 and saved[0]['run_status'] == 'completed'


@pytest.mark.parametrize('failure', [KeyboardInterrupt, BrokenProcessPool, ResourceLimitExceeded, MemoryError])
def test_suite_interrupt_keeps_rows_and_never_starts_monte_carlo(tmp_path, monkeypatch, failure):
    plan, tables = small_suite(tmp_path, 'private_cost')
    calls = []

    def interrupted(task):
        calls.append(task['task_id'])
        if len(calls) == 1:
            return _row(task)
        raise failure('deliberate stop')

    monkeypatch.setattr(suite, '_run_task', interrupted)
    out = tmp_path / 'results/private_cost'
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt, match='deliberate stop'):
            suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    else:
        suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)

    report = json.loads((out / 'suite_status.json').read_text())
    assert report['status'] == {KeyboardInterrupt: 'interrupted', BrokenProcessPool: 'failed',
                                ResourceLimitExceeded: 'resource_exhausted', MemoryError: 'resource_exhausted'}[failure]
    assert report['failed'] == 1 and report['missing'] == 4
    assert len(calls) == 2
    rows = pd.read_csv(out / 'summary/task_status.csv')
    assert len(rows) == 5
    assert rows.run_status.eq('failed').sum() == 1
    assert rows.run_status.eq('unrun').sum() == 4
    assert suite._CONTEXT is None


def test_monte_carlo_executor_preserves_rows_on_interrupt(tmp_path, monkeypatch):
    plan, _ = small_suite(tmp_path, 'private_cost')
    tasks = [task for task in plan['tasks'] if task['family'] == 'monte_carlo']
    calls = []

    def interrupted(task):
        calls.append(task['task_id'])
        if len(calls) == 1:
            return _row(task, 'completed')
        raise KeyboardInterrupt('stop during MC')

    monkeypatch.setattr(suite, '_run_task', interrupted)
    context = dict(out_dir=str(tmp_path), objective='private_cost')
    executor = suite._MCExecutor(context, tasks)
    jobs = [(None, None, pd.Series(dict(draw_id=task['draw_id'], draw_kind='sample')),
             task['policy_id'], {'objective': 'private_cost'}) for task in tasks]
    with pytest.raises(KeyboardInterrupt, match='stop during MC'):
        executor(suite.monte_carlo._full_job, jobs, 1, lambda _: None)
    assert len(executor.rows) == 1
    assert executor.rows[0]['run_status'] == 'completed'


def test_empty_partial_summary_is_readable(tmp_path):
    suite._summarize(tmp_path, [])
    for relative in ('summary/task_status.csv', 'summary/all_runs.csv',
                     'summary/deployment_by_year.csv', 'summary/supply_by_year.csv'):
        assert pd.read_csv(tmp_path / relative).empty


def test_first_task_interrupt_writes_all_tasks_as_unrun(tmp_path, monkeypatch):
    plan, tables = small_suite(tmp_path, 'private_cost')

    def interrupted(task):
        raise KeyboardInterrupt('first task interrupted')

    monkeypatch.setattr(suite, '_run_task', interrupted)
    with pytest.raises(KeyboardInterrupt):
        suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    out = tmp_path / 'results/private_cost'
    report = json.loads((out / 'suite_status.json').read_text())
    assert report['status'] == 'interrupted'
    assert report['failed'] == 0 and report['completed'] == 0 and report['missing'] == 5
    assert pd.read_csv(out / 'summary/task_status.csv').run_status.eq('unrun').all()
    assert pd.read_csv(out / 'summary/supply_by_year.csv').empty


@pytest.mark.parametrize('existing', [False, True])
def test_memory_preflight_precedes_loading_and_preserves_existing_results(tmp_path, monkeypatch, existing):
    from smr_dc_learning.integrated import resources

    plan, _ = small_suite(tmp_path, 'private_cost')
    out = tmp_path / 'results/private_cost'
    if existing:
        out.mkdir(parents=True)
        (out / 'manifest.json').write_text('{"fingerprint": "previous scientific run"}')
        (out / 'suite_status.json').write_text('{"status": "completed"}')

    @contextmanager
    def insufficient(settings, output_dir=None):
        raise ResourceLimitExceeded('safe memory budget is too small')
        yield

    def forbidden_load(*args):
        pytest.fail('memory admission must precede input loading')

    monkeypatch.setattr(resources, 'run_guard', insufficient)
    monkeypatch.setattr(suite.runner, 'load_tables', forbidden_load)
    if existing:
        with pytest.raises(ResourceLimitExceeded, match='safe memory budget'):
            suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, log=lambda _: None)
        assert json.loads((out / 'suite_status.json').read_text()) == {'status': 'completed'}
        assert not (out / 'suite_error.json').exists()
        assert not (out / 'resource_usage.json').exists()
    else:
        # A failed preflight is safely retryable in the same output directory.
        for _ in range(2):
            report = suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, log=lambda _: None)
            assert report['status'] == 'resource_exhausted'
            assert report['preflight'] is True
            assert report['missing'] == 5 and report['failed'] == 0
        assert not (out / 'manifest.json').exists()


@pytest.mark.parametrize(('failure', 'expected_code'), [(KeyboardInterrupt, 130), (ResourceLimitExceeded, 1)])
def test_cli_reports_interruption_and_resource_errors(monkeypatch, failure, expected_code):
    def stopped(*args, **kwargs):
        raise failure('stop now')

    monkeypatch.setattr(suite, 'run_suite', stopped)
    assert suite.main('private_cost', []) == expected_code


@pytest.mark.parametrize('failure', [MemoryError, BrokenProcessPool])
@pytest.mark.parametrize('reused', [False, True])
def test_task_does_not_convert_global_failures_into_model_failures(tmp_path, monkeypatch, failure, reused):
    plan, _ = small_suite(tmp_path, 'private_cost')
    context = dict(out_dir=str(tmp_path), fingerprint='test-run', objective='private_cost',
                   config=plan['config'], tables={}, policy_cases={})

    def stopped(*args, **kwargs):
        raise failure('global failure')

    monkeypatch.setattr(suite.runner, 'run_case', stopped)
    if reused:
        task = plan['tasks'][0]
        suite.write_completion(tmp_path / task['relative_dir'], suite._task_fingerprint(context, task), {})
        monkeypatch.setattr(suite, '_audit_run', stopped)

        def forbidden_retry(*args, **kwargs):
            pytest.fail('resource failure during audit must not launch another model')

        monkeypatch.setattr(suite.runner, 'run_case', forbidden_retry)
    suite._init_worker(context)
    try:
        with pytest.raises(failure, match='global failure'):
            suite._run_task(plan['tasks'][0])
    finally:
        suite._init_worker(None)
    assert not list((tmp_path / '.task_state').glob('*.json'))


def test_aborting_pool_kills_workers_that_ignore_termination():
    class UnresponsiveWorker:
        alive = True
        termination_requested = False
        join_timeouts = []

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.termination_requested = True

        def join(self, timeout=None):
            self.join_timeouts.append(timeout)

        def kill(self):
            assert self.termination_requested
            self.alive = False

    worker = UnresponsiveWorker()

    class Pool:
        _processes = {1: worker}

        def shutdown(self, **kwargs):
            assert not worker.is_alive(), 'shutdown must not wait for an unresponsive worker'
            assert kwargs == {'wait': False, 'cancel_futures': True}

    suite._stop_pool(Pool())
    assert not worker.is_alive()
    assert worker.join_timeouts and all(timeout is not None and timeout <= 1 for timeout in worker.join_timeouts)


@pytest.mark.parametrize('compatible', [True, False])
def test_retry_archives_previous_mc_outputs_before_deterministic_abort(tmp_path, monkeypatch, compatible):
    plan, tables = small_suite(tmp_path, 'private_cost')
    out = tmp_path / 'results/private_cost'
    mc = out / 'monte_carlo'
    mc.mkdir(parents=True)
    fingerprint = suite.stable_hash(suite._provenance(plan, tables))
    suite.atomic_json(out / 'manifest.json', {'fingerprint': fingerprint if compatible else 'different run'})
    previous = {
        'draw_results.csv': 'draw_id,policy_case,run_status\n1,P0_48e,completed\n',
        'policy_success_probability.csv': 'success_probability\n1.0\n',
        'draws.csv': 'draw_id,foak_escalation\n1,1.0\n',
        'sensitivity_diagnostics.csv': 'status\ncompleted\n',
        'mc_meta.json': '{"n_failed": 0}',
        'resource_usage.json': '{"status": "completed"}',
    }
    for name, content in previous.items():
        (mc / name).write_text(content)
    (mc / 'user_notes.csv').write_text('notes\nkeep this\n')
    marker = mc / 'runs/draw0001_P0_48e/.completed.json'
    marker.parent.mkdir(parents=True)
    marker.write_text('{"existing": "completion"}')

    def interrupted(task):
        raise KeyboardInterrupt('retry stopped before MC')

    monkeypatch.setattr(suite, '_run_task', interrupted)
    if compatible:
        with pytest.raises(KeyboardInterrupt):
            suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
        current = pd.read_csv(mc / 'draw_results.csv')
        assert len(current) == 2 and current.run_status.eq('unrun').all()
        for name, content in previous.items():
            if name != 'draw_results.csv':
                assert not (mc / name).exists()
            archived = [path for path in out.rglob(name) if '.attempts' in path.parts]
            assert len(archived) == 1 and archived[0].read_text() == content
    else:
        with pytest.raises(ValueError, match='fingerprint/configuration changed'):
            suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
        assert all((mc / name).read_text() == content for name, content in previous.items())
        assert not list(out.rglob('.attempts'))
    assert marker.read_text() == '{"existing": "completion"}'
    assert (mc / 'user_notes.csv').read_text() == 'notes\nkeep this\n'


def test_pool_abort_captures_solver_descendants_before_terminating_workers(monkeypatch):
    from smr_dc_learning.integrated import resources

    class Guard:
        descendants_stopped = False

        def stop_descendants(self):
            self.descendants_stopped = True

    guard = Guard()
    monkeypatch.setattr(resources, 'current_guard', lambda: guard)

    class Worker:
        alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            assert guard.descendants_stopped, 'capture solver children while their worker parent still exists'
            self.alive = False

        def join(self, timeout=None):
            pass

    class Pool:
        _processes = {1: Worker()}

        def shutdown(self, **kwargs):
            pass

    suite._stop_pool(Pool())


def test_suite_fanout_respects_process_tree_ceiling(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import resources

    plan, tables = small_suite(tmp_path, 'private_cost')
    plan['config']['model']['solver'].update(run_memory_gb=180, memory_limit_gb=400)
    monkeypatch.setattr(resources, 'run_guard', lambda *args, **kwargs: nullcontext(None))
    monkeypatch.setattr(suite.solver, 'available_memory_gb', lambda: 1000)
    monkeypatch.setattr(suite.solver, 'physical_cores', lambda: 12)

    def stop_before_solving(*args, **kwargs):
        raise suite._TaskExecutionAborted(RuntimeError('stop before trajectory'), [])

    monkeypatch.setattr(suite, '_execute_tasks', stop_before_solving)
    report = suite.run_suite(plan, output_root=tmp_path / 'results', workers=3, tables=tables, log=lambda _: None)
    assert report['workers'] == 2
    assert report['error'] == 'RuntimeError: stop before trajectory'


def test_completed_retry_archives_stale_suite_error(tmp_path, monkeypatch):
    plan, tables = small_suite(tmp_path, 'private_cost')
    # No trajectories are needed to exercise the suite metadata lifecycle.
    plan['tasks'] = []
    plan['counts'] = {name: 0 for name in plan['counts']}
    original = suite._execute_tasks

    def interrupted(*args, **kwargs):
        raise suite._TaskExecutionAborted(KeyboardInterrupt('previous attempt'), [])

    monkeypatch.setattr(suite, '_execute_tasks', interrupted)
    with pytest.raises(KeyboardInterrupt):
        suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    out = tmp_path / 'results/private_cost'
    previous_error = (out / 'suite_error.json').read_text()
    monkeypatch.setattr(suite, '_execute_tasks', original)
    report = suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    assert report['status'] == 'completed'
    assert not (out / 'suite_error.json').exists()
    archived = list((out / '.attempts').rglob('suite_error.json'))
    assert len(archived) == 1 and archived[0].read_text() == previous_error

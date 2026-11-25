"""Full-suite routing, durable recovery and real small-model integration."""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import date, timedelta

import pandas as pd
import pytest

from smr_dc_learning.integrated import ROOT
from tests.test_integrated_model import tiny_cfg, tiny_tables
from tests.test_integrated_macro_demand import make_forecast_project
from tests.test_integrated_review_regressions import one_site
from tests.test_integrated_supply_paths import cohort, technology


def suite_module():
    assert importlib.util.find_spec('smr_dc_learning.integrated.suite') is not None, 'suite executor is not implemented'
    from smr_dc_learning.integrated import suite
    return suite


def add_national_projection_fixture(tmp_path, cfg, tables):
    """Verified on-disk 200 MW / flat-price evidence survives spawned workers."""
    folder = tmp_path / 'forecast_fixture'
    folder.mkdir()
    _, _, points, manifest, forecast, save = make_forecast_project(folder)
    points.loc[points.source_id.eq('facility'), 'value_twh'] = 1.752  # 200 MW * 8760 h / 1e6
    points.loc[points.source_id.eq('servers'), 'value_twh'] = 100.
    terminal = forecast['scenarios']['reference']['terminal']
    terminal['activity_growth'] = {2050: 0., 2130: 0.}
    terminal['server_efficiency_improvement'] = {2050: 0., 2130: 0.}

    evidence = folder / 'data/prices.txt'
    evidence.write_text('Synthetic constant real-price evidence for solver integration tests.')
    digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
    manifest['sources']['prices'] = dict(manifest['sources']['facility'],
        scope='national_sector_retail_electricity_price', unit='real_2025_USD')
    manifest['snapshots']['prices'] = dict(path=str(evidence), sha256=digest,
        url='https://example.test/synthetic-prices')
    prices = pd.DataFrame(dict(year=list(range(2025, 2051)), index=1., base_year=2025,
        source_id='prices', source_case='counterfactual_baseline', sector='commercial',
        dollar_basis='real_2025_USD', snapshot_id='prices', snapshot_sha256=digest,
        scope='national_sector_retail_electricity_price', geography='US'))
    price_path = folder / 'data/price_index.csv'
    prices.to_csv(price_path, index=False)
    manifest['price_index'] = dict(path=str(price_path), sha256=hashlib.sha256(price_path.read_bytes()).hexdigest())
    forecast['price_index'] = dict(source_case='counterfactual_baseline', sector='commercial',
        source_base_year=2025, regional_base_year=2024, base_year_bridge='constant_real_level_assumption',
        regional_dollar_basis='real_2024_USD')
    # The production runner uses the repository root in both parent and child.
    # Explicit temporary paths make the synthetic source package self-contained.
    forecast['manifest'] = str(folder / 'data/manifest.json')
    manifest['normalized']['path'] = str(folder / 'data/points.csv')
    for snapshot in manifest['snapshots'].values():
        snapshot['path'] = str(folder / snapshot['path'])
    save()

    cfg['demand'].update(years=[2026, 2049], data_vintage_year=2026,
        macro=dict(scenario='reference', forecasts_config=str(folder / 'forecasts.yaml')),
        projection=dict(reconciliation='strict', realization_mode='expected', stock_activity_growth_rate=0.),
        future_allocation=dict(method='existing_share'),
        price_projection=dict(source_case='counterfactual_baseline', sector='commercial',
            index_base_year=2025, level_alignment='hold_2024_real_level_to_2025', link_macro_high_case=False))
    tables.pop('_synthetic_panel', None)
    tables['demand_clusters'] = pd.DataFrame([dict(site_id='c1', avg_load_mw=200., future_weight=200., region='PJM')])
    tables['records'] = pd.DataFrame(columns=['row_id', 'cluster_id', 'avg_load_nominal_mw',
        'service_year_central', 'realization_category', 'realization_probability'])


def small_suite(tmp_path, objective):
    from smr_dc_learning.integrated.suite_catalog import build_suite_plan

    plan = build_suite_plan(objective)
    release_date = plan['config']['release_date']
    plan['config'] = tiny_cfg(
        objective=objective, decision_years=2, lookahead_years=0,
        manufacturing_limits={'ipwr77': 1}, manufacturing_growth=0.,
        existing_load_turnover={'case': 'cohort'},
        supply_paths={'enabled': True, 'price_path_extrapolation': 'hold_last',
                      'technologies': {'grid': technology(existing_capacity_mw=200.)}},
    )
    # Preserve the national YAML metadata types in the real small-model path.
    plan['config']['release_date'] = release_date
    plan['config']['model']['solver']['threads'] = 1
    plan['mc'] = dict(plan['mc'], n_draws=1, policy_cases=['P0_48e'],
                      parameter_ids=['foak_escalation'], workers=1)
    selected = []
    for task in plan['tasks']:
        if (task['task_id'] == 'policies/P0_48e'
                or task['task_id'] == 'matrix/B_planner_variants/no_smr'
                or (task['family'] == 'frontier' and not any(t['family'] == 'frontier' for t in selected))
                or (task['family'] == 'monte_carlo' and task['policy_id'] == 'P0_48e' and task['draw_id'] <= 1)):
            selected.append(task)
    plan['tasks'] = selected
    plan['counts'] = {f: sum(t['family'] == f for t in selected)
                      for f in ('policies', 'matrix', 'frontier', 'monte_carlo')}
    plan['counts']['total'] = len(selected)
    tables = one_site(tiny_tables(outside_price=300., demand_mw=200.))
    tables['sites']['max_modules_by_archetype'] = '{"ipwr77": 2}'
    tables['supply_cohorts'] = pd.DataFrame([cohort()])
    add_national_projection_fixture(tmp_path, plan['config'], tables)
    tables['dir'] = tmp_path / 'inputs'
    tables['dir'].mkdir(exist_ok=True)
    for key, name in [('demand', 'anchor_demand'), ('sites', 'smr_candidate_sites'), ('edges', 'delivery_edges'),
                     ('demand_clusters', 'demand_clusters'), ('records', 'anchor_demand_pipeline_records'),
                     ('supply_cohorts', 'supply_cohorts')]:
        tables[key].to_parquet(tables['dir'] / f'{name}.parquet', index=False)
    return plan, tables


def test_fixed_entrypoints_offer_same_full_scope_without_starting_a_solver():
    values = []
    for name, objective in [('private', 'private_cost'), ('resource', 'resource_net_of_service_value')]:
        script = ROOT / f'scripts/run_integrated_{name}.py'
        assert script.exists(), 'fixed-mode entrypoint is missing'
        result = subprocess.run([sys.executable, str(script), '--dry-run'], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        value = json.loads(result.stdout)
        assert value['objective'] == objective
        assert value["counts"]["total"] == 1653   # 12 policies + 63 matrix + 30 frontier + 1548 MC
        assert value['years'] == [2030, 2050]
        assert len(value['policies']) == 12
        values.append(value)
    assert values[0]['shared_config_hash'] == values[1]['shared_config_hash']
    assert values[0]['output_dir'] != values[1]['output_dir']


@pytest.mark.parametrize('objective', ['private_cost', 'resource_net_of_service_value'])
def test_national_suite_provenance_preserves_yaml_dates_in_json(tmp_path, objective):
    suite = suite_module()
    from smr_dc_learning.integrated.suite_catalog import build_suite_plan

    plan = build_suite_plan(objective)
    original_date = plan['config']['release_date']
    assert isinstance(original_date, date)
    input_dir = tmp_path / 'inputs'
    input_dir.mkdir()
    tables = {'dir': input_dir}
    provenance = suite._provenance(plan, tables)
    fingerprint = suite.stable_hash(provenance)
    manifest = tmp_path / 'manifest.json'
    suite.atomic_json(manifest, dict(fingerprint=fingerprint, **provenance))

    restored = json.loads(manifest.read_text())
    assert restored['plan']['config']['release_date'] == original_date.isoformat()
    assert restored['plan']['objective'] == objective
    assert restored['fingerprint'] == fingerprint
    assert suite.stable_hash(suite._provenance(plan, tables)) == fingerprint
    assert plan['config']['release_date'] == original_date
    assert isinstance(plan['config']['release_date'], date)
    changed = copy.deepcopy(plan)
    changed['config']['release_date'] = original_date + timedelta(days=1)
    assert suite.stable_hash(suite._provenance(changed, tables)) != fingerprint


@pytest.mark.parametrize('relative_path', ['forecasts.yaml', 'data/manifest.json', 'data/points.csv',
                                        'data/facility.txt', 'data/price_index.csv'])
def test_suite_fingerprint_tracks_configured_forecast_files(tmp_path, relative_path):
    suite = suite_module()
    plan, tables = small_suite(tmp_path, 'private_cost')
    before = suite.stable_hash(suite._provenance(plan, tables))
    changed = tmp_path / 'forecast_fixture' / relative_path
    changed.write_text(changed.read_text() + '\n')
    assert suite.stable_hash(suite._provenance(plan, tables)) != before


def test_suite_fingerprint_tracks_configured_price_index_override(tmp_path):
    suite = suite_module()
    plan, tables = small_suite(tmp_path, 'private_cost')
    price_path = tmp_path / 'alternate_price.csv'
    price_path.write_text((tmp_path / 'forecast_fixture/data/price_index.csv').read_text())
    plan['config']['inputs']['electricity_price_index'] = str(price_path)
    before = suite.stable_hash(suite._provenance(plan, tables))
    price_path.write_text(price_path.read_text() + '\n')
    assert suite.stable_hash(suite._provenance(plan, tables)) != before


@pytest.mark.parametrize('objective', ['private_cost', 'resource_net_of_service_value'])
def test_real_small_suite_routes_every_family_and_resumes_without_resolving(tmp_path, monkeypatch, objective):
    suite = suite_module()
    plan, tables = small_suite(tmp_path, objective)
    before = copy.deepcopy(plan)
    result = suite.run_suite(plan, output_root=tmp_path / 'results',
                             workers=2 if objective == 'private_cost' else 1,
                             tables=tables, log=lambda _: None)
    assert result['status'] == 'completed'
    assert result['completed'] == 5
    out = tmp_path / 'results' / objective
    assert plan == before
    for task in plan['tasks']:
        target = out / task['relative_dir']
        head = json.loads((target / 'summary.json').read_text())
        assert head['objective'] == objective
        assert head['simulated_years'] == [2030, 2031]
        assert (target / '.completed.json').exists()
        solves = pd.read_csv(target / 'solves.csv')
        assert set(solves.objective_mode) == {objective}
        assert set(solves.year) == {2030, 2031}
        served = pd.read_csv(target / 'anchor_demand_by_cluster_year.csv')
        assert served.demand_envelope_mw.tolist() == pytest.approx([200., 200.])
    assert len(pd.read_csv(out / 'monte_carlo/draw_results.csv')) == 2
    assert len(pd.read_csv(out / 'summary/task_status.csv')) == 5
    assert (out / 'monte_carlo/sensitivity_diagnostics.csv').exists()

    # Completion metadata is deliberately outside the output hash.  It must
    # never override the audited files when a completed task is reused.
    mc_task = next(t for t in plan['tasks'] if t['family'] == 'monte_carlo' and t['draw_id'] == 1)
    marker_path = out / mc_task['relative_dir'] / '.completed.json'
    marker = json.loads(marker_path.read_text())
    metric = next(key for key, value in marker['result']['headline'].items()
                  if isinstance(value, (int, float)) and key not in {'draw_id'})
    original_draws = pd.read_csv(out / 'monte_carlo/draw_results.csv')
    original_metric = original_draws.set_index('draw_id').loc[1, metric]
    marker['result']['headline'][metric] = 9.87654321e99
    marker['result']['nonoptimal_solves'] = 987654321
    marker_path.write_text(json.dumps(marker))

    def forbidden(*args, **kwargs):
        raise AssertionError('completed tasks must be reused, not solved again')

    monkeypatch.setattr(suite.runner, 'run_case', forbidden)
    resumed = suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    assert resumed['status'] == 'completed'
    assert resumed['reused'] == 5
    assert resumed['nonoptimal_solves'] == result['nonoptimal_solves']
    resumed_draws = pd.read_csv(out / 'monte_carlo/draw_results.csv')
    assert resumed_draws.set_index('draw_id').loc[1, metric] == original_metric
    changed = copy.deepcopy(plan)
    changed['config']['model']['wacc'] = .08
    with pytest.raises(ValueError, match=r'fingerprint|configuration'):
        suite.run_suite(changed, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)

    # A tampered ledger must not be reused just because a completion marker exists.
    task = next(t for t in plan['tasks'] if t['family'] == 'policies')
    target = out / task['relative_dir'] / 'solves.csv'
    target.write_text(target.read_text().replace(objective, 'wrong_objective'))
    corrupted = suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    assert corrupted['status'] == 'failed'
    assert corrupted['failed'] == 1
    assert corrupted['reused'] == 4


@pytest.mark.parametrize('family', ['frontier', 'monte_carlo'])
def test_failed_task_is_not_a_success_and_is_retried(tmp_path, monkeypatch, family):
    suite = suite_module()
    plan, tables = small_suite(tmp_path, 'private_cost')
    original = suite.runner.run_case

    def failing(*args, **kwargs):
        if ((family == 'frontier' and 'frontier' in kwargs['run_id'])
                or (family == 'monte_carlo' and (kwargs.get('draw') or {}).get('_draw_id') == 1)):
            raise RuntimeError('deliberate solver failure')
        return original(*args, **kwargs)

    monkeypatch.setattr(suite.runner, 'run_case', failing)
    failed = suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    assert failed['status'] == 'failed'
    assert failed['failed'] == 1
    assert failed['completed'] == 4
    task = next(t for t in plan['tasks'] if t['family'] == family and (family != 'monte_carlo' or t['draw_id'] == 1))
    assert not (tmp_path / 'results/private_cost' / task['relative_dir'] / '.completed.json').exists()
    if family == 'monte_carlo':
        draws = pd.read_csv(tmp_path / 'results/private_cost/monte_carlo/draw_results.csv')
        assert draws.set_index('draw_id').loc[1, 'run_status'] == 'failed'
    monkeypatch.setattr(suite.runner, 'run_case', original)
    recovered = suite.run_suite(plan, output_root=tmp_path / 'results', workers=1, tables=tables, log=lambda _: None)
    assert recovered['status'] == 'completed'
    assert recovered['reused'] == 4


def test_cli_returns_failure_when_any_task_is_unfinished(monkeypatch, tmp_path):
    suite = suite_module()
    monkeypatch.setattr(suite, 'run_suite', lambda *a, **kw: {'status': 'failed', 'failed': 1})
    assert suite.main('private_cost', ['--output-root', str(tmp_path), '--workers', '1']) != 0


def test_malformed_completion_result_is_retried_instead_of_trusted(tmp_path, monkeypatch):
    suite = suite_module()
    from smr_dc_learning.integrated.suite_catalog import build_suite_plan
    from smr_dc_learning.integrated.suite_state import write_completion

    plan = build_suite_plan('private_cost')
    task = plan['tasks'][0]
    context = dict(out_dir=str(tmp_path), fingerprint='suite-fingerprint', objective='private_cost',
                   config=plan['config'], tables={}, policy_cases={})
    write_completion(tmp_path / task['relative_dir'], suite._task_fingerprint(context, task), {})

    def failed_attempt(*args, **kwargs):
        raise RuntimeError('retry reached the solver boundary')

    monkeypatch.setattr(suite.runner, 'run_case', failed_attempt)
    suite._init_worker(context)
    result = suite._run_task(task)
    assert result['reused'] is False
    assert result['run_status'] == 'failed'
    assert result['error_message'] == 'retry reached the solver boundary'


def test_completion_write_failure_returns_failed_and_is_not_reused(tmp_path, monkeypatch):
    suite = suite_module()
    from smr_dc_learning.integrated.suite_catalog import build_suite_plan

    plan = build_suite_plan('private_cost')
    task = plan['tasks'][0]
    context = dict(out_dir=str(tmp_path), fingerprint='suite-fingerprint', objective='private_cost',
                   config=plan['config'], tables={}, policy_cases={})
    calls = 0

    def successful_solve(*args, **kwargs):
        nonlocal calls
        calls += 1

    monkeypatch.setattr(suite.runner, 'run_case', successful_solve)
    monkeypatch.setattr(suite, '_audit_run', lambda *args: ({'objective': 'private_cost'}, 0))
    monkeypatch.setattr(suite, 'write_completion',
                        lambda *args: (_ for _ in ()).throw(OSError('completion marker unavailable')))
    suite._init_worker(context)

    failed = suite._run_task(task)
    retried = suite._run_task(task)

    assert failed['run_status'] == 'failed'
    assert failed['reused'] is False
    assert failed['error_message'] == 'completion marker unavailable'
    assert retried['run_status'] == 'failed'
    assert retried['reused'] is False
    assert calls == 2
    assert not (tmp_path / task['relative_dir'] / '.completed.json').exists()

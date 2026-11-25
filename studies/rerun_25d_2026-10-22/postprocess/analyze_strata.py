"""Summarize the complete threshold plans by experiment stratum; no solves or raw-output edits.

Reads the complete-plans collector folder (collect_diagnostics.py complete_plans) and writes analysis_*.csv,
analysis_notes.md and analysis_metadata.json into it. Strata counts are design counts. The fuel_half path is read from
the data root the collector used (this repository for 25d). The time-limited policy threshold plans are rebuilt from the
main batch (plan.csv, summary.csv, threshold_plan/summary.json) with the columns and CSV round trip of
main_analysis/threshold_plans.csv (summarize_main.py), so this script does not depend on the main analysis. The notes
state findings computed from the data.

Usage: python analyze_strata.py [--dir ANALYSIS/diagnostics_complete_plans] [--base VIEWS]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_common  # noqa: E402

diag_common.single_thread_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from layout import ANALYSIS, VIEWS, at  # noqa: E402

STRATA = ['ordinary', 'policy_threshold', 'manufacturing_threshold', 'fixed_manufacturing']
EXPECTED = dict(ordinary=98, policy_threshold=28, manufacturing_threshold=12, fixed_manufacturing=24)
THRESHOLD_COLUMNS = ['run_id', 'family', 'lens', 'policy', 'required_uplift', 'bracket_proven', 'status', 'reported_status',
                     'error', 'evidence', 'unresolved', 'objective_usd', 'bound_usd', 'mip_gap', 'total_modules', 'total_plants',
                     'first_order_year', 'main_criterion_passed', 'time_limit_hit', 'artifact_state', 'complete_plan']


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def boolean(value):
    return True if value in (True, 'True', 'true') else False if value in (False, 'False', 'false') else None


def threshold_plans(main: Path, hashes: dict) -> pd.DataFrame:
    """frontier_policy report plans as rows of main_analysis/threshold_plans.csv (summarize_main.py), read back."""
    def rows_of(path):
        hashes[str(path)] = sha(path)
        with path.open(newline='') as fh:
            return list(csv.DictReader(fh))
    summaries = {r['run_id']: r for r in rows_of(main / 'summary.csv')}
    out = []
    for plan in rows_of(main / 'plan.csv'):
        front = json.loads(plan['frontier']) if plan['frontier'] else None
        if plan['experiment'] != 'frontier_policy' or not (front and front.get('report_plan')):
            continue
        rid, cfg, summary = plan['run_id'], json.loads(plan['resolved_config']), summaries[plan['run_id']]
        form = cfg['cost']['learning']['form']
        tpath = main / rid / 'threshold_plan' / 'summary.json'
        trow = dict(run_id=rid, family='B1' if form == 'component' else 'B2' if form == 'system_lr' else None,
                    lens=plan['lens'], policy=cfg['policy']['case'],
                    required_uplift=number(summary.get('required_uplift_usd_per_mwh')),
                    bracket_proven=boolean(summary.get('bracket_proven')),
                    status=summary.get('threshold_status') or None, reported_status=summary.get('threshold_status') or None,
                    error=summary.get('threshold_error') or None, evidence=str(tpath.resolve()))
        if tpath.exists():
            hashes[str(tpath)] = sha(tpath)
            ts = json.loads(tpath.read_text())
            for key in ('status', 'unresolved', 'objective_usd', 'bound_usd', 'mip_gap', 'total_modules', 'total_plants',
                        'first_order_year', 'main_criterion_passed', 'time_limit_hit'):
                trow[key] = ts.get(key)
            trow['total_plants'] = (trow['total_modules'] / cfg['plant']['modules_per_plant']
                                    if trow['total_modules'] is not None else None)
            trow['artifact_state'] = 'written'
            trow['complete_plan'] = (trow['status'] in {'optimal', 'time_limit'} and trow['unresolved'] is not True
                                     and number(trow['objective_usd']) is not None and trow['total_modules'] is not None)
        else:
            trow['complete_plan'] = False
            trow['artifact_state'] = ('not_run_no_finite_threshold' if trow['required_uplift'] is None
                                      else 'reported_error' if trow['reported_status'] == 'error' else 'missing')
        out.append(trow)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=THRESHOLD_COLUMNS)
    writer.writeheader()
    writer.writerows(out)
    return pd.read_csv(io.StringIO(buf.getvalue()), float_precision='round_trip')


def gap_text(value) -> str:
    return 'empty' if pd.isna(value) else f'{float(value) * 100:.6f}%'


def yes(value) -> bool:
    return False if pd.isna(value) else str(value).lower() == 'true'


def integer_or_none(value):
    return None if pd.isna(value) else int(value)


def classify(label: str) -> str:
    parts = Path(label).parts
    if parts[0] == 'fixed_manufacturing' and len(parts) == 2:
        return 'fixed_manufacturing'
    if parts[0] != 'main':
        raise ValueError(f'Unexpected batch: {label}')
    if len(parts) == 2:
        assert not parts[1].startswith('frontier_')
        return 'ordinary'
    assert len(parts) == 3 and parts[2] == 'threshold_plan', label
    if parts[1].startswith('frontier_policy-'):
        return 'policy_threshold'
    if parts[1].startswith('frontier_manufacturing-'):
        return 'manufacturing_threshold'
    raise ValueError(f'Unexpected threshold plan: {label}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', type=Path, default=ANALYSIS / 'diagnostics_complete_plans', help='complete-plans collector folder')
    ap.add_argument('--base', type=Path, default=VIEWS, help='batch layout the collector read')
    args = ap.parse_args()
    HERE, BASE = diag_common.check_out_dir(args.dir), args.base
    meta = json.loads((HERE / 'metadata.json').read_text())
    n_expected = sum(EXPECTED.values())
    assert meta['completed'] == meta['scanned'] == n_expected, (meta['completed'], meta['scanned'], n_expected)
    assert not meta['errors'] and not meta['invalid_inputs'] and not meta['criterion_disagreements']
    assert meta['analysis_source_unchanged']
    assert meta['analysis_execution_identity_sha256'] == meta['analysis_execution_identity_end_sha256']
    assert meta.get('only') is None, 'a validation subset is not a complete-plans set'
    roots = set(meta['analysis_data_roots'].values())
    assert len(roots) == 1, roots
    data_root = at(roots.pop())
    source_files = [HERE / n for n in ['metadata.json', 'constraint_summary.csv', 'sustained_summary.csv', 'sustained_annual.csv']]
    source_files += sorted((HERE / 'constraints').rglob('annual_constraints.csv'))
    source_files += sorted((HERE / 'constraints').rglob('diagnostics.json'))
    half_source = data_root / 'config/integrated/experiments.yaml'
    source_files.append(half_source)
    partial_source = BASE / 'main/summary.partial.jsonl'
    source_files.append(partial_source)
    start_hashes = {str(path): sha(path) for path in source_files}
    half = yaml.safe_load(half_source.read_text())['experiments']['I_supply_chain']['cells']['fuel_half']['fuel_supply']['classes']['leu']['supply_path_thm_per_yr']
    half = {int(year): float(amount) for year, amount in half.items()}
    constraints = pd.read_csv(HERE / 'constraint_summary.csv', float_precision='round_trip')
    sustained = pd.read_csv(HERE / 'sustained_summary.csv', float_precision='round_trip')
    assert len(constraints) == len(sustained) == n_expected
    window = int(sustained.consecutive_years.iloc[0])
    assert sustained.consecutive_years.eq(5).all() and sustained.line_modules_per_year.eq(12).all()
    assert constraints.status.eq('available').all() and sustained.analysis_status.eq('available').all()
    assert constraints.whole_plan.map(yes).all() and sustained.whole_plan.map(yes).all()
    assert not sustained.lens.eq('public_min_support').any()
    rows = sustained.merge(constraints, on='run_dir', validate='one_to_one', suffixes=('_sustained', '_constraints'))
    rows['stratum'] = rows.run_relative_path.map(classify)
    assert rows.stratum.value_counts().to_dict() == EXPECTED, rows.stratum.value_counts().to_dict()
    parent_rows = {r['run_id']: r for r in map(json.loads, filter(str.strip, partial_source.read_text().splitlines()))}
    run_records, fuel_records, grid_records = [], [], []
    for _, saved in rows.sort_values('run_relative_path').iterrows():
        label = saved.run_relative_path
        run_dir = at(saved.run_dir)
        config_path, summary_path = run_dir / 'config.yaml', run_dir / 'summary.json'
        start_hashes[str(config_path)] = sha(config_path)
        start_hashes[str(summary_path)] = sha(summary_path)
        cfg, original = yaml.safe_load(config_path.read_text()), json.loads(summary_path.read_text())
        annual = pd.read_csv(HERE / 'constraints' / label / 'annual_constraints.csv')
        national = annual.loc[annual.scope.eq('national')].sort_values('year')
        regional = annual.loc[annual.scope.eq('region')].sort_values(['year', 'region'])
        assert not national.year.duplicated().any()
        assert not regional[['year', 'region']].duplicated().any()
        totals = regional.groupby('year').grid_new_delivery_mw.sum().reindex(national.year, fill_value=0).to_numpy()
        assert np.allclose(national.grid_new_delivery_mw, totals, atol=1e-8, rtol=0)
        funding = float(saved['funding.peak_deficit_usd'])
        assert funding <= 0 and funding == original['peak_deficit_usd'] == saved.peak_deficit_usd_original
        assert -funding == saved.peak_funding_need_usd
        for field in ['peak_deficit_year', 'payback_year']:
            assert integer_or_none(saved[f'funding.{field}']) == original[field]
        parent = parent_rows.get(Path(label).parts[1], {})
        basis = dict(run_relative_path=label, stratum=saved.stratum, lens=saved.lens, policy=saved.policy,
                     cost_tier=cfg['cost']['tier'], learning_form=cfg['cost']['learning']['form'],
                     delta_usd_per_mwh=saved.delta_usd_per_mwh,
                     manufacturing_growth=cfg['manufacturing']['growth'],
                     threshold_bracket_proven=parent.get('bracket_proven') if saved.stratum.endswith('_threshold') else None,
                     parent_threshold_uplift_usd_per_mwh=parent.get('required_uplift_usd_per_mwh') if saved.stratum.endswith('_threshold') else None)
        peak_grid = national.loc[national.grid_new_delivery_mw.idxmax()]
        amount = float(peak_grid.grid_new_delivery_mw)
        record = dict(basis, status_original=saved.status_original, time_limit_hit_original=saved.time_limit_hit_original,
                      main_mip_gap_original=original.get('mip_gap'), bound_usd_original=original.get('bound_usd'),
                      total_modules=float(saved.total_modules_original), positive_deployment=float(saved.total_modules_original) > 0,
                      objective_usd_original=float(saved.objective_usd_original),
                      peak_deficit_usd_original=funding, peak_funding_need_usd=-funding,
                      peak_deficit_year=integer_or_none(saved['funding.peak_deficit_year']),
                      payback_year=integer_or_none(saved['funding.payback_year']),
                      grid_national_peak_mw=amount, grid_national_peak_year=int(peak_grid.year) if amount else None,
                      support_sunset_year=integer_or_none(saved.sunset_year_original),
                      joint_criterion_passed=yes(saved.joint_criterion_passed),
                      joint_first_window_start=integer_or_none(saved.joint_first_window_start),
                      joint_first_window_end=integer_or_none(saved.joint_first_window_end),
                      joint_longest_run_years=integer_or_none(saved.joint_longest_run_years),
                      observation_years_after_first_joint_window=integer_or_none(saved.observation_years_after_first_joint_window),
                      joint_continues_through_order_horizon=None if pd.isna(saved.joint_continues_through_order_horizon) else yes(saved.joint_continues_through_order_horizon),
                      joint_first_failure_after_first_window=integer_or_none(saved.joint_first_failure_after_first_window),
                      post_sunset_negative_cohort_years=integer_or_none(saved.post_sunset_negative_cohort_years),
                      post_sunset_min_cohort_npv_usd=float(saved.post_sunset_min_cohort_npv_usd),
                      post_sunset_cohort_shortfall_usd=float(saved.post_sunset_cohort_shortfall_usd),
                      general_policy_json=saved.market_support_json,
                      original_order_criterion_consistent=yes(saved.original_order_criterion_consistent))
        for region, series in regional.groupby('region'):
            peak = series.loc[series.grid_new_delivery_mw.idxmax()]
            grid_records.append(dict(basis, region=region, grid_peak_mw=float(peak.grid_new_delivery_mw),
                                     grid_peak_year=int(peak.year),
                                     grid_peak_years_json=json.dumps(series.loc[series.grid_new_delivery_mw.eq(peak.grid_new_delivery_mw), 'year'].astype(int).tolist())))
        for case in ['repo', 'larsen']:
            demand = national[f'{case}_fuel_total_thm']
            peak = national.loc[demand.idxmax()]
            assert np.isclose(demand.max(), saved[f'fuel.{case}.peak_demand_thm'])
            record[f'{case}_fuel_peak_thm_per_year'] = float(demand.max())
            record[f'{case}_fuel_peak_year'] = int(peak.year) if demand.max() else None
            for name in ['base', 'fuel_half']:
                if name == 'base':
                    supply = national.leu_assumed_supply_thm
                else:
                    keys = sorted(half)
                    supply = pd.Series(np.interp(national.year, keys, [half[y] for y in keys]), index=national.index)
                    assert np.allclose(supply * 2, national.leu_assumed_supply_thm)
                ratios = demand / supply
                excess = (demand - supply).clip(lower=0)
                exceed_years = national.loc[excess.gt(1e-8), 'year'].astype(int).tolist()
                maximum = ratios.idxmax()
                if name == 'base':
                    assert np.isclose(ratios.max(), saved[f'fuel.{case}.max_supply_ratio'])
                    assert exceed_years == json.loads(saved[f'fuel.{case}.exceedance_years'])
                fuel_records.append(dict(basis, coefficient_case=case, assumed_supply_path=name,
                                         any_exceedance=bool(exceed_years), n_exceedance_years=len(exceed_years),
                                         first_exceedance_year=exceed_years[0] if exceed_years else None,
                                         last_exceedance_year=exceed_years[-1] if exceed_years else None,
                                         exceedance_years_json=json.dumps(exceed_years),
                                         max_supply_ratio=float(ratios.max()),
                                         max_supply_ratio_year=int(national.loc[maximum, 'year']) if demand.max() else None,
                                         demand_at_max_ratio_thm=float(demand.loc[maximum]), supply_at_max_ratio_thm=float(supply.loc[maximum]),
                                         max_excess_thm_per_year=float(excess.max()),
                                         fuel_peak_thm_per_year=float(demand.max()), fuel_peak_year=int(peak.year) if demand.max() else None,
                                         first_core_at_peak_thm=float(peak[f'{case}_first_core_thm']),
                                         reload_at_peak_thm=float(peak[f'{case}_reload_thm'])))
        run_records.append(record)
    runs, fuel, grid = pd.DataFrame(run_records), pd.DataFrame(fuel_records), pd.DataFrame(grid_records)
    assert runs.original_order_criterion_consistent.all()
    by_run = runs.set_index('run_relative_path')
    strata_records, fuel_strata, grid_strata = [], [], []
    for stratum in ['overall', *STRATA]:
        group = runs if stratum == 'overall' else runs.loc[runs.stratum.eq(stratum)]
        funded = group.loc[group.peak_funding_need_usd.gt(0)]
        peak_funding = group.loc[group.peak_funding_need_usd.idxmax()]
        peak_grid = group.loc[group.grid_national_peak_mw.idxmax()]
        passed = group.loc[group.joint_criterion_passed]
        record = dict(stratum=stratum, n_runs=len(group), n_positive_deployment=int(group.positive_deployment.sum()),
                      n_zero_deployment=int((~group.positive_deployment).sum()),
                      main_status_counts_json=json.dumps(group.status_original.value_counts().to_dict()),
                      n_positive_funding_need=len(funded),
                      positive_funding_min_usd=float(funded.peak_funding_need_usd.min()) if len(funded) else None,
                      funding_peak_usd=float(peak_funding.peak_funding_need_usd),
                      funding_peak_year=integer_or_none(peak_funding.peak_deficit_year),
                      funding_peak_run=peak_funding.run_relative_path if len(funded) else None,
                      payback_min_year=integer_or_none(funded.payback_year.min()), payback_max_year=integer_or_none(funded.payback_year.max()),
                      n_positive_funding_without_payback=int(funded.payback_year.isna().sum()),
                      grid_national_peak_mw=float(peak_grid.grid_national_peak_mw),
                      grid_national_peak_year=integer_or_none(peak_grid.grid_national_peak_year),
                      grid_national_peak_run=peak_grid.run_relative_path if peak_grid.grid_national_peak_mw else None,
                      joint_passed=len(passed), joint_passed_with_remaining_observation=int(passed.observation_years_after_first_joint_window.gt(0).sum()),
                      joint_passed_continues_through_order_horizon=int(passed.joint_continues_through_order_horizon.map(yes).sum()),
                      passed_first_window_min_year=integer_or_none(passed.joint_first_window_start.min()),
                      passed_first_window_max_year=integer_or_none(passed.joint_first_window_start.max()),
                      post_window_observation_min_years=integer_or_none(passed.observation_years_after_first_joint_window.min()),
                      post_window_observation_max_years=integer_or_none(passed.observation_years_after_first_joint_window.max()),
                      joint_first_later_failure_min_year=integer_or_none(passed.joint_first_failure_after_first_window.min()),
                      joint_first_later_failure_max_year=integer_or_none(passed.joint_first_failure_after_first_window.max()),
                      n_runs_with_negative_post_sunset_cohorts=int(group.post_sunset_negative_cohort_years.gt(0).sum()))
        for case in ['repo', 'larsen']:
            field = f'{case}_fuel_peak_thm_per_year'
            peak = group.loc[group[field].idxmax()]
            record[f'{case}_fuel_peak_thm_per_year'] = float(peak[field])
            record[f'{case}_fuel_peak_year'] = integer_or_none(peak[f'{case}_fuel_peak_year'])
            record[f'{case}_fuel_peak_run'] = peak.run_relative_path if peak[field] else None
            for path in ['base', 'fuel_half']:
                subset = fuel.loc[fuel.coefficient_case.eq(case) & fuel.assumed_supply_path.eq(path)]
                if stratum != 'overall':
                    subset = subset.loc[subset.stratum.eq(stratum)]
                peak = subset.loc[subset.max_supply_ratio.idxmax()]
                exceeded = subset.loc[subset.any_exceedance]
                fuel_strata.append(dict(stratum=stratum, coefficient_case=case, assumed_supply_path=path,
                                        n_runs=len(subset), n_runs_exceeding=len(exceeded),
                                        max_supply_ratio=float(peak.max_supply_ratio), max_supply_ratio_year=integer_or_none(peak.max_supply_ratio_year),
                                        max_supply_ratio_run=peak.run_relative_path if peak.max_supply_ratio else None,
                                        first_exceedance_year=integer_or_none(exceeded.first_exceedance_year.min()),
                                        last_exceedance_year=integer_or_none(exceeded.last_exceedance_year.max()),
                                        max_excess_thm_per_year=float(subset.max_excess_thm_per_year.max())))
        subset = grid if stratum == 'overall' else grid.loc[grid.stratum.eq(stratum)]
        if len(subset):
            peak = subset.loc[subset.grid_peak_mw.idxmax()]
            record.update(grid_region_peak_mw=float(peak.grid_peak_mw), grid_peak_region=peak.region,
                          grid_region_peak_year=int(peak.grid_peak_year), grid_region_peak_run=peak.run_relative_path)
            for region, region_rows in subset.groupby('region'):
                peak = region_rows.loc[region_rows.grid_peak_mw.idxmax()]
                ties = region_rows.loc[region_rows.grid_peak_mw.eq(peak.grid_peak_mw)]
                grid_strata.append(dict(stratum=stratum, region=region, peak_annual_mw=float(peak.grid_peak_mw),
                                        peak_year=int(peak.grid_peak_year), peak_run=peak.run_relative_path,
                                        ties_json=json.dumps(ties[['run_relative_path', 'grid_peak_years_json']].to_dict('records'))))
        else:
            record.update(grid_region_peak_mw=0.0, grid_peak_region=None, grid_region_peak_year=None, grid_region_peak_run=None)
        for key in ['funding_peak', 'grid_national_peak', 'repo_fuel_peak', 'larsen_fuel_peak', 'grid_region_peak']:
            label = record[f'{key}_run']
            record[f'{key}_status'] = by_run.loc[label, 'status_original'] if label else None
            record[f'{key}_lens'] = by_run.loc[label, 'lens'] if label else None
            record[f'{key}_main_mip_gap'] = by_run.loc[label, 'main_mip_gap_original'] if label else None
        strata_records.append(record)
    strata, fuel_groups, grid_groups = pd.DataFrame(strata_records), pd.DataFrame(fuel_strata), pd.DataFrame(grid_strata)
    for name, frame in [('analysis_runs.csv', runs), ('analysis_strata.csv', strata), ('analysis_fuel_runs.csv', fuel),
                        ('analysis_fuel_strata.csv', fuel_groups), ('analysis_grid_regions.csv', grid_groups)]:
        frame.to_csv(HERE / name, index=False)
    annual_cohorts = pd.read_csv(HERE / 'sustained_annual.csv', float_precision='round_trip')
    criterion_records = []
    for row in sustained.itertuples():
        series = annual_cohorts.loc[annual_cohorts.run_relative_path.eq(row.run_relative_path)]
        eligible_negative = series.loc[series.after_support_sunset.map(yes) & series.cohort_npv_pv_usd.lt(-1)]
        first_order, first_joint = integer_or_none(row.first_window_start_recomputed), integer_or_none(row.joint_first_window_start)
        criterion_records.append(dict(run_relative_path=row.run_relative_path, stratum=classify(row.run_relative_path),
                                      original_order_passed=yes(row.criterion_passed_original),
                                      order_recomputed_passed=yes(row.criterion_passed_recomputed), joint_passed=yes(row.joint_criterion_passed),
                                      original_pass_became_joint_fail=yes(row.criterion_passed_original) and not yes(row.joint_criterion_passed),
                                      first_order_window_start=first_order, first_joint_window_start=first_joint,
                                      first_window_delay_years=first_joint-first_order if first_order is not None and first_joint is not None else None,
                                      order_window_count=int(series.order_window_ending_here.map(yes).sum()),
                                      joint_window_count=int(series.joint_window_ending_here.map(yes).sum()),
                                      order_line_met_but_negative_npv_years=int(eligible_negative.order_line_met.map(yes).sum()),
                                      negative_years_json=json.dumps(eligible_negative.year.astype(int).tolist()),
                                      negative_years_in_first_order_window=None if first_order is None else int(eligible_negative.year.between(first_order, first_order+window-1).sum()),
                                      negative_years_in_first_joint_window=None if first_joint is None else int(eligible_negative.year.between(first_joint, first_joint+window-1).sum())))
    criterion_df = pd.DataFrame(criterion_records)
    criterion_df.to_csv(HERE / 'analysis_criterion_effect.csv', index=False)
    negative_eligible = annual_cohorts.loc[annual_cohorts.after_support_sunset.map(yes) & annual_cohorts.cohort_npv_pv_usd.lt(-1), ['run_relative_path', 'year', 'ordered_modules', 'cohort_npv_pv_usd']].copy()
    criterion_by_run = criterion_df.set_index('run_relative_path')
    def window_relation(row, field):
        start = criterion_by_run.loc[row.run_relative_path, field]
        if pd.isna(start):
            return 'no_passing_window'
        return 'inside' if int(start) <= row.year <= int(start)+window-1 else 'outside'
    negative_eligible['relative_to_first_order_window'] = negative_eligible.apply(lambda row: window_relation(row, 'first_order_window_start'), axis=1)
    negative_eligible['relative_to_first_joint_window'] = negative_eligible.apply(lambda row: window_relation(row, 'first_joint_window_start'), axis=1)
    negative_eligible.to_csv(HERE / 'analysis_negative_eligible_cohorts.csv', index=False)
    precision = threshold_plans(BASE / 'main', start_hashes)
    precision = precision.loc[precision.run_id.str.startswith('frontier_policy-') & precision.status.eq('time_limit')].copy()
    precision['mip_gap_percent'] = precision.mip_gap * 100
    precision.to_csv(HERE / 'analysis_time_limited_policy_plans.csv', index=False)
    names = dict(overall='Overall', ordinary='Ordinary complete plans', policy_threshold='Policy threshold plans',
                 manufacturing_threshold='Manufacturing threshold plans', fixed_manufacturing='Fixed-price manufacturing plans')
    def yr(value):
        return '—' if pd.isna(value) else str(int(value))
    def run_status(label):
        r = by_run.loc[label]
        return f'{label} ({r.lens}/{r.status_original}, main gap {gap_text(r.main_mip_gap_original)})'
    counts = rows.stratum.value_counts().to_dict()
    first_diag = json.loads(next((HERE / 'constraints').rglob('diagnostics.json')).read_text())
    coefficients = first_diag['fuel_coefficients']
    anchors = {int(y): float(v) for y, v in first_diag['fuel_supply']['anchors_thm_per_year'].items()}
    last_order = int(sustained.last_order_year.max())
    anchor_years = sorted(anchors)
    identity = meta.get('code_identity', {})
    batch_code = next(iter(identity.get('batches', {}).values()), {})
    code_text = (f"code snapshot {Path(batch_code['code_snapshot']).name} (git {str(batch_code['git_commit'])[:7]})" if batch_code.get('code_snapshot')
                 else f"git {str(batch_code.get('git_commit'))[:7]}")
    notes = ['# Post-hoc diagnostics of all complete plans by stratum', '',
             f'Only the {len(runs)} complete plans confirmed by the collector are included ({code_text}): {counts["ordinary"]} ordinary plans of the main batch, {counts["policy_threshold"]} policy threshold_plans, {counts["manufacturing_threshold"]} manufacturing threshold_plans and {counts["fixed_manufacturing"]} fixed-price manufacturing plans. Other frontiers have only threshold/probe summaries, from which complete funding or quantity paths cannot be rebuilt, so they are left out; minimum support and the new cases are in diagnostics_min_support and diagnostics_new_cases, not in this set. Zero deployment comes only from valid plans with complete cohorts and an empty plant table; unresolved or infeasible runs are not counted as zero.', '',
             'Policy and manufacturing threshold plans each use the Delta found by their own search, so their prices differ; fixed manufacturing plans keep the same Delta within each base price band. The overall and per-stratum peaks in this file describe scenarios; differences between threshold plans cannot be read as net effects of policy or manufacturing parameters. Peaks of different scenarios and years cannot be added.', '',
             '## Funding and deployment', '',
             'Funding is the positive amount of the lowest point of full-life undiscounted cumulative cash in 2024 USD, including post-contract tail and merchant cash booked in their original payment years; operating-year cash is paid in the following year. It is not NPV, a financing cost or a required public subsidy. This set has no flexible L3 support injection and adds no financing constraint. A zero-deployment plan without negative cash has a deficit of 0 and empty peak and payback years; the minima in the table are taken over plans with a positive deficit only.', '',
             '| Stratum | Complete / positive deployment / zero deployment plans | Positive funding need range, billion USD | Year of the largest deficit | Payback year range of plans with a positive deficit | Plans without payback |',
             '| --- | --- | --- | --- | --- | --- |']
    for row in strata.itertuples():
        amount = 'no positive deficit' if not row.n_positive_funding_need else f'{row.positive_funding_min_usd/1e9:.3f}–{row.funding_peak_usd/1e9:.3f}'
        notes.append(f'| {names[row.stratum]} | {row.n_runs}/{row.n_positive_deployment}/{row.n_zero_deployment} | {amount} | {yr(row.funding_peak_year)} | {yr(row.payback_min_year)}–{yr(row.payback_max_year)} | {row.n_positive_funding_without_payback} |')
    notes += ['', 'The maximum of each stratum and its run are in analysis_strata.csv; each run keeps the original negative peak_deficit_usd_original and the positive peak_funding_need_usd, to avoid misreading the sign.', '',
              '## LEU product demand and assumed supply', '',
              f'The annual first-core and reload quantities saved by the collector are used. Repository coefficients: first core {coefficients["repo"]["first_core_thm_per_module"]:g} tHM per module and average reload {coefficients["repo"]["reload_thm_per_module_year"]:g} tHM per module-year; Larsen: {coefficients["larsen"]["first_core_thm_per_module"]:g} and {coefficients["larsen"]["reload_thm_per_module_year"]:g}. The first core is counted once in the physical COD year when construction ends, reloads from the following year to the year before retirement; grid delay does not extend the physical life. Demand covers the reloads of plants that outlive the order period and is not cut at {last_order}. The average reload includes idle or partly sold plants and remains a timing proxy, not actual burnup.', '',
              f'The base path is {"/".join(f"{anchors[y]:g}" for y in anchor_years)} tHM/yr in {"/".join(map(str, anchor_years))}, fuel_half {"/".join(f"{half[y]:g}" for y in sorted(half))}; linear interpolation, flat after {anchor_years[-1]}. They are SMR-specific LEU manufacturing supply assumptions of an earlier configuration, not actual idle capacity or contracted procurement. tHM/yr is heavy metal of LEU fuel product, not natural uranium, U3O8, SWU or HALEU.', '',
              '| Stratum | Repository demand peak tHM/yr / year | Larsen demand peak tHM/yr / year | Cells exceeding base, repository/Larsen | Cells exceeding half, repository/Larsen |',
              '| --- | --- | --- | --- | --- |']
    for row in strata.itertuples():
        sub = fuel_groups.loc[fuel_groups.stratum.eq(row.stratum)]
        counts_ = {(item.coefficient_case, item.assumed_supply_path): item.n_runs_exceeding for item in sub.itertuples()}
        notes.append(f'| {names[row.stratum]} | {row.repo_fuel_peak_thm_per_year:.3f} / {yr(row.repo_fuel_peak_year)} | {row.larsen_fuel_peak_thm_per_year:.3f} / {yr(row.larsen_fuel_peak_year)} | {counts_["repo", "base"]}/{counts_["larsen", "base"]} | {counts_["repo", "fuel_half"]}/{counts_["larsen", "fuel_half"]} |')
    notes += ['', 'The denominator of the exceedance counts is the number of complete plans of the stratum. The annual demand peak and the largest supply ratio can fall in different years; analysis_fuel_strata.csv keeps the largest ratio and its year, and analysis_fuel_runs.csv every exceedance year of every plan. Nothing was re-solved; exceeding an assumed path does not measure the NPV or deployment change a constraint would cause.', '',
              '## Grid delivery', '',
              '| Stratum | National annual new delivery peak MW / year | Largest single-region annual new delivery MW / region / year |', '| --- | --- | --- |']
    for row in strata.itertuples():
        region = '—' if pd.isna(row.grid_peak_region) else row.grid_peak_region
        notes.append(f'| {names[row.stratum]} | {row.grid_national_peak_mw:.0f} / {yr(row.grid_national_peak_year)} | {row.grid_region_peak_mw:.0f} / {region} / {yr(row.grid_region_peak_year)} |')
    overall = strata.loc[strata.stratum.eq('overall')].iloc[0]
    peaks = [('funding peak', overall.funding_peak_run), ('fuel peak with the repository coefficients', overall.repo_fuel_peak_run),
             ('largest single-region delivery', overall.grid_region_peak_run)]
    peak_text = '; '.join(f'the overall {name} plan is {run_status(label)}' for name, label in peaks if isinstance(label, str))
    notes += ['', 'Only the nameplate MW newly delivered in grid mode, by delivery year, is counted; colo is excluded, and neither availability nor contract fill is applied. Every run and year is checked that the national row equals the sum of the regional rows; the two scopes are never added. There is no regional net interconnection capacity or annual throughput to compare with, so no grid cap can be said to be met. analysis_grid_regions.csv keeps the regional peaks of the whole set and of each stratum, a representative run and all tied years.', '',
              f'The status and main gap of the plans behind the peaks are saved in analysis_strata.csv. {(peak_text[0].upper() + peak_text[1:]) if peak_text else "There is no plan with a positive peak"}. Quantities of time_limit plans only describe the saved incumbent; a plan with an empty main gap cannot be filled in as 0 or called optimal over the whole horizon.', '',
              '## Joint sustainability criterion', '',
              f'This set uses {window} consecutive years throughout, with at least {sustained.line_modules_per_year.iloc[0]:g} modules each year and a full-life NPV of that order year\'s cohort of at least minus 1 USD. The check starts after the end year of support of the saved plan; an empty sunset means no support year in the whole order period, so the check starts in the first year of the order period, which is not the same as checking after one fixed year for all plans. Delta and the general policy are kept, cross-subsidy among projects of the same year and tail cash are allowed; the viability of each project on its own and an L0 succession are not checked.', '',
              '| Stratum | Joint passes / complete plans | Passes continuing to the end of the order horizon | First window start range | Years observed after the window | First later failure range | Plans with negative cohorts |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for row in strata.itertuples():
        notes.append(f'| {names[row.stratum]} | {row.joint_passed}/{row.n_runs} | {row.joint_passed_continues_through_order_horizon} | {yr(row.passed_first_window_min_year)}–{yr(row.passed_first_window_max_year)} | {yr(row.post_window_observation_min_years)}–{yr(row.post_window_observation_max_years)} | {yr(row.joint_first_later_failure_min_year)}–{yr(row.joint_first_later_failure_max_year)} | {row.n_runs_with_negative_post_sunset_cohorts} |')
    by_stratum = lambda column: ', '.join(f'{names[s]} {int(criterion_df.loc[criterion_df.stratum.eq(s), column].sum())}' for s in STRATA)  # noqa: E731
    delayed = criterion_df.loc[criterion_df.first_window_delay_years.gt(0)]
    notes += ['', f'{int(criterion_df.original_order_passed.sum())} cells pass the original order criterion ({by_stratum("original_order_passed")}) and {int(criterion_df.joint_passed.sum())} the joint criterion ({by_stratum("joint_passed")}); {int(criterion_df.original_pass_became_joint_fail.sum())} cells pass the original criterion but fail the joint one. Effect of the annual NPV condition: the first qualifying window is delayed in {len(delayed)} cells, the number of rolling {window}-year qualifying windows changes from {int(criterion_df.order_window_count.sum())} to {int(criterion_df.joint_window_count.sum())}, and {int(criterion_df.order_line_met_but_negative_npv_years.sum())} years that met the order line are excluded by a negative cohort.', '']
    if len(delayed):
        notes += ['| Plan | First qualifying order window | First qualifying joint window |', '| --- | --- | --- |']
        for row in delayed.itertuples():
            notes.append(f'| {row.run_relative_path} | {int(row.first_order_window_start)}–{int(row.first_order_window_start)+window-1} | {int(row.first_joint_window_start)}–{int(row.first_joint_window_start)+window-1} |')
        notes.append('')
    negative_runs = runs.loc[runs.post_sunset_negative_cohort_years.gt(0)]
    no_sunset = int(negative_runs.support_sunset_year.isna().sum())
    strata_text = ', '.join(f'{names[s]} {n}' for s, n in negative_runs.stratum.value_counts().items())
    notes += [f'For plans without a first passing window, later sustainability is empty rather than an automatic failure; continuation to the end in the table counts only plans that passed and were observed. Passing one {window}-year window does not mean indefinitely sustained commercialization, nor a binary monotone boundary in Delta. In particular, a deployment threshold found by a search cannot be taken directly as a sustained-commercialization threshold.', '',
              f'This set has {len(negative_eligible)} annual cohorts that meet the support timing condition but have a negative NPV, in {len(negative_runs)} plans ({strata_text or "none"}); {no_sunset} of these plans have no support year (empty sunset) and are evaluated over the whole order period. Cohort values are full-life NPVs, not operating losses or financing gaps of that calendar year. The years are listed in analysis_negative_eligible_cohorts.csv.', '']
    if len(negative_runs):
        notes += ['| Plan | Policy | Delta USD/MWh | Years with a negative cohort | Lowest cohort NPV, billion USD | Joint window passed |', '| --- | --- | --- | --- | --- | --- |']
        for row in negative_runs.itertuples():
            notes.append(f'| {row.run_relative_path} | {row.policy} | {row.delta_usd_per_mwh:.6f} | {row.post_sunset_negative_cohort_years} | {row.post_sunset_min_cohort_npv_usd/1e9:.6f} | {row.joint_criterion_passed} |')
        notes.append('')
    order_rel = negative_eligible.relative_to_first_order_window.value_counts().to_dict()
    starts = negative_eligible.run_relative_path.map(criterion_by_run.first_order_window_start)
    before = int((negative_eligible.relative_to_first_order_window.eq('outside') & negative_eligible.year.lt(starts)).sum())
    joint_inside = int(negative_eligible.relative_to_first_joint_window.eq('inside').sum())
    passed = runs.loc[runs.joint_criterion_passed]
    later_failure = int(passed.joint_first_failure_after_first_window.notna().sum())
    notes += [f'Of the {len(negative_eligible)} negative cohorts, {order_rel.get("inside", 0)} lie inside the original first qualifying order window and {order_rel.get("outside", 0)} outside it ({before} of them before it); {order_rel.get("no_passing_window", 0)} belong to plans that never passed the original order criterion and have no first window to compare with; {joint_inside} lie inside the first qualifying joint window. Positions by year are in analysis_negative_eligible_cohorts.csv, and the criterion comparison by run in analysis_criterion_effect.csv.', '',
              f'Of the {len(passed)} plans passing the joint criterion, {later_failure} have years after the first window that no longer qualify and {int(passed.joint_continues_through_order_horizon.map(yes).sum())} keep qualifying to the end of the order horizon. These are observations of saved paths under finite announced demand, contract and re-contracting windows and a finite order horizon; the experiment does not simulate unlimited new demand and cannot support a claim of permanent industrial failure.', '',
              '## Solver precision of the complete policy threshold plans', '',
              (f'The following {len(precision)} complete policy plans reached time_limit. ' if len(precision) else 'No complete policy threshold plan reached time_limit. ')
              + 'The source is the plan.csv and summary.csv of the main batch and each threshold_plan/summary.json (the columns of main_analysis/threshold_plans.csv); a proven threshold bracket and a complete plan proven optimal are different findings. The NPV interval runs from the incumbent objective to the solver bound, in million 2024 USD present value.', '']
    if len(precision):
        notes += ['| run | Delta USD/MWh | NPV lower–upper, million USD | Main gap |', '| --- | --- | --- | --- |']
        for row in precision.itertuples():
            notes.append(f'| {row.run_id} | {row.required_uplift:.6f} | {row.objective_usd/1e6:.6f}–{row.bound_usd/1e6:.6f} | {row.mip_gap_percent:.8f}% |')
    notes += ['',
              '## Sources and integrity', '',
              f'The collector completed {meta["completed"]} plans; errors, invalid_inputs and criterion_disagreements are empty; analysis_source_unchanged=true. Analysis execution identity: `{meta["analysis_execution_identity_sha256"]}`; diagnostics module SHA256: `{meta["diagnostic_module_sha256"]}`; batch code: {code_text}; current code accepted as the batch code: {identity.get("live_code_is_batch_code")}. The read-only collector, with guards against non-finite objectives and unresolved runs, did not change any saved solution.', '',
              'Every collector annual table, metadata file, summary/config, threshold_plan summary and the half path read here is hashed, with identical hashes before and after the computation. No solver was called. The analysis files are written by analyze_strata.py; analysis_metadata.json keeps the full input hashes.', '']
    (HERE / 'analysis_notes.md').write_text('\n'.join(notes))
    assert all(sha(Path(path)) == value for path, value in start_hashes.items())
    output_meta = dict(n_runs=len(runs), expected_strata=EXPECTED, no_solver_called=True,
                       analysis_execution_identity_sha256=meta['analysis_execution_identity_sha256'],
                       diagnostic_module_sha256=meta['diagnostic_module_sha256'],
                       original_inputs_unchanged=True, national_region_grid_reconciled=True,
                       code_identity=meta.get('code_identity'), analysis_data_root=str(data_root),
                       collector_dir=str(HERE.resolve()), base=str(BASE.resolve()),
                       source_hashes=start_hashes, script_sha256=sha(Path(__file__)))
    (HERE / 'analysis_metadata.json').write_text(json.dumps(output_meta, indent=2) + '\n')
    print(strata.to_string(index=False))
    print(fuel_groups.to_string(index=False))


if __name__ == '__main__':
    main()

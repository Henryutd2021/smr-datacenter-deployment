"""Postprocess the completed 24-cell fixed-price manufacturing batch; no solves.

The design (base, price band, Delta, source threshold and run, growth, cap multiplier, config hash) is rebuilt from
the batch plan.csv and the source frontier_platform_deploy P0 rows of the main batch; where a batch carries a
design.csv it must agree. The sustained-commercialization tree is written by diag_common.sustained_tree
(posthoc_sustained.analyze_tree with a symlink-following scan). Outputs: OUT/manufacturing_summary.csv,
manufacturing_annual.csv, objective_comparisons.csv, analysis_notes.md, analysis_metadata.json, sustained/.

Usage: python analyze_fixed_manufacturing.py [--base VIEWS] [--out ANALYSIS/fixed_manufacturing]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_common  # noqa: E402

diag_common.single_thread_env()

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from smr_dc_learning.commercialization.supply import manufacturing_cap_modules  # noqa: E402
import posthoc_sustained as sustained  # noqa: E402
from layout import ANALYSIS, VIEWS  # noqa: E402

GROUPS = [("B1", "threshold_plus20"), ("B1", "delta150"), ("B2", "threshold_plus20"), ("B2", "delta150")]
GROWTHS = (0.2, 0.3, 0.4)
CAP_MULTIPLIERS = (1.0, 2.0)
COSTS = {"B1": {"tier": "mid", "learning": {"form": "component", "case": "base"}},
         "B2": {"tier": "low", "learning": {"form": "system_lr", "system_lr": {"learning_rate": 0.2}}}}
SOURCE_FILES = ("config.yaml", "run_meta.json", "probes.csv")


def number(value):
    return None if value is None or not math.isfinite(float(value)) else float(value)


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compare(candidate, reference, kind):
    lower = (candidate['objective_usd'] - reference['bound_usd']
             if candidate['objective_usd'] is not None and reference['bound_usd'] is not None else None)
    upper = (candidate['bound_usd'] - reference['objective_usd']
             if candidate['bound_usd'] is not None and reference['objective_usd'] is not None else None)
    return dict(comparison_type=kind, base=candidate['base'], price_band=candidate['price_band'],
                delta_usd_per_mwh=candidate['delta_usd_per_mwh'],
                candidate_run_id=candidate['run_id'], reference_run_id=reference['run_id'],
                candidate_growth=candidate['growth'], reference_growth=reference['growth'],
                candidate_cap_multiplier=candidate['national_cap_multiplier'],
                reference_cap_multiplier=reference['national_cap_multiplier'],
                optimal_npv_difference_lower_usd=lower, optimal_npv_difference_upper_usd=upper,
                optimal_npv_improvement_proven=(lower > 1.0) if lower is not None else None,
                incumbent_npv_difference_usd=candidate['objective_usd']-reference['objective_usd'],
                incumbent_ordered_gwe_difference=candidate['total_ordered_gwe']-reference['total_ordered_gwe'],
                candidate_criterion_passed=candidate['criterion_passed'], reference_criterion_passed=reference['criterion_passed'],
                candidate_joint_passed=candidate['joint_criterion_passed'], reference_joint_passed=reference['joint_criterion_passed'])


def source_thresholds(base: Path) -> dict:
    """The platform P0 frontier rows of the main batch that priced the threshold_plus20 cells (B1, B2)."""
    path = base / 'main' / 'summary.partial.jsonl'
    raw = path.read_bytes()
    found = {}
    for number_, line in enumerate(raw.splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get('experiment') != 'frontier_platform_deploy' or row.get('lens') != 'platform':
            continue
        ov = json.loads(row['overrides'])
        if ov.get('policy', {}).get('case') != 'P0_48e':
            continue
        for label, cost in COSTS.items():
            if ov.get('cost') == cost:
                found.setdefault(label, []).append(dict(row=row, line_number=number_, line_sha256=sha_bytes(line)))
    out = {}
    for label in COSTS:
        rows = found.get(label, [])
        values = {r['row'].get('required_uplift_usd_per_mwh') for r in rows}
        if len(rows) == 0 or len(values) != 1:
            raise RuntimeError(f'No unique P0 platform frontier row for {label}: {values}')
        first = rows[0]
        run_dir = base / 'main' / first['row']['run_id']
        out[label] = dict(source_run_id=first['row']['run_id'], threshold=float(first['row']['required_uplift_usd_per_mwh']),
                          bracket_proven=first['row'].get('bracket_proven'), source_jsonl=str(path),
                          source_line_number=first['line_number'], source_line_sha256=first['line_sha256'],
                          source_run_dir=str(run_dir.resolve()),
                          source_files_sha256={n: diag_common.sha(run_dir / n) for n in SOURCE_FILES})
    return out


def design_from_plan(batch: Path, sources: dict, base: Path) -> pd.DataFrame:
    plan = pd.read_csv(batch / 'plan.csv', dtype=str, keep_default_na=False)
    rows = []
    for p in plan.to_dict('records'):
        prefix, band = p['experiment'].removeprefix('fixed_').split('_', 1)
        label = prefix.upper()
        cfg = json.loads(p['resolved_config'])
        src = sources[label]
        delta = float(cfg['wtp']['uplift_usd_per_mwh'])
        expected = src['threshold'] + 20.0 if band == 'threshold_plus20' else 150.0
        if (label, band) not in GROUPS or delta != expected:
            raise RuntimeError(f'{p["run_id"]}: Delta {delta} is not the design value {expected}')
        source_cfg = yaml.safe_load((base / 'main' / src['source_run_id'] / 'config.yaml').read_text())
        source_caps = {int(y): float(v) for y, v in source_cfg['manufacturing']['national_cap_mwe_per_yr'].items()}
        caps = {int(y): float(v) for y, v in cfg['manufacturing']['national_cap_mwe_per_yr'].items()}
        multiplier = caps[2030] / source_caps[2030]
        if set(caps) != set(source_caps) or any(caps[y] != multiplier * source_caps[y] for y in caps):
            raise RuntimeError(f'{p["run_id"]}: national cap is not a multiple of the source cap path')
        rows.append(dict(run_id=p['run_id'], experiment=p['experiment'], base=label, price_band=band,
                         delta_usd_per_mwh=delta, source_threshold_usd_per_mwh=src['threshold'],
                         source_run_id=src['source_run_id'], growth=cfg['manufacturing']['growth'],
                         national_cap_multiplier=multiplier,
                         config_sha256=sha_bytes(json.dumps(cfg, sort_keys=True).encode())))
    design = pd.DataFrame(rows)
    design['order'] = [GROUPS.index((b, band)) for b, band in zip(design.base, design.price_band)]
    design = design.sort_values(['order', 'run_id']).drop(columns='order').reset_index(drop=True)
    cells = {(r.base, r.price_band, r.growth, r.national_cap_multiplier) for r in design.itertuples()}
    if len(design) != len(cells) or cells != {(b, band, g, c) for b, band in GROUPS for g in GROWTHS for c in CAP_MULTIPLIERS}:
        raise RuntimeError('The batch is not the full base x price band x growth x cap design')
    return design


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', type=Path, default=VIEWS)
    ap.add_argument('--out', type=Path, default=ANALYSIS / 'fixed_manufacturing')
    args = ap.parse_args()
    batch = args.base / 'fixed_manufacturing'
    out = diag_common.check_out_dir(args.out)
    meta = diag_common.batch_meta(batch)
    identity = diag_common.code_identity({batch.name: meta})
    n_design = len(GROUPS) * len(GROWTHS) * len(CAP_MULTIPLIERS)
    if (meta.get('n_done') != n_design or meta.get('n_error') != 0
            or meta.get('execution_identity_unchanged') is not True):
        raise RuntimeError('Batch is not complete, clean, and source-stable')
    sources = source_thresholds(args.base)
    design = design_from_plan(batch, sources, args.base)
    if (batch / 'design.csv').exists():   # a batch with a saved design: the rebuilt design must equal it
        saved = pd.read_csv(batch / 'design.csv')
        pd.testing.assert_frame_equal(saved, design, check_exact=True)
    assert len(design) == n_design and design.run_id.nunique() == n_design
    out.mkdir(parents=True, exist_ok=False)
    diag_common.sustained_tree(sustained, batch, out / 'sustained')
    records, yearly, input_hashes = [], [], {}
    for case in design.to_dict('records'):
        run_id = case['run_id']
        run = batch / run_id
        raw = (run / 'summary.json').read_bytes()
        summary = json.loads(raw)
        viability, _, hashes = sustained.analyze_run(run)
        if not viability['whole_plan'] or viability['original_order_criterion_consistent'] is not True:
            raise RuntimeError(f'Invalid complete plan or inconsistent criterion: {run_id}')
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        assert float(cfg['plant']['module_mwe']) == 77.0
        years = list(range(viability['first_order_year'], viability['last_order_year'] + 1))
        modules = int(cfg['plant']['modules_per_plant'])
        raw_caps = manufacturing_cap_modules(cfg, years)
        ordered_plants = pd.read_csv(run / 'plants.csv').groupby('year').n_plants.sum()
        annual = pd.DataFrame({'year': years})
        annual['ordered_plants'] = annual.year.map(ordered_plants).fillna(0).astype(int)
        annual['ordered_modules'] = annual.ordered_plants * modules
        annual['cumulative_ordered_plants'] = annual.ordered_plants.cumsum()
        annual['manufacturing_cap_modules'] = annual.year.map(raw_caps).astype(int)
        annual['manufacturing_cap_whole_plants'] = annual.manufacturing_cap_modules // modules
        annual['manufacturing_usable_cap_modules'] = annual.manufacturing_cap_whole_plants * modules
        annual['manufacturing_utilization'] = annual.ordered_modules / annual.manufacturing_usable_cap_modules
        annual['manufacturing_excess_modules'] = (annual.ordered_modules - annual.manufacturing_usable_cap_modules).clip(lower=0)
        assert len(annual) == len(years)
        assert annual.manufacturing_excess_modules.max() == 0
        annual['run_id'] = run_id
        annual['base'] = case['base']
        annual['price_band'] = case['price_band']
        annual['delta_usd_per_mwh'] = case['delta_usd_per_mwh']
        annual['growth'] = case['growth']
        annual['national_cap_multiplier'] = case['national_cap_multiplier']
        yearly.append(annual)
        years_at_cap = annual.loc[annual.manufacturing_utilization >= 1-1e-9, 'year'].astype(int).tolist()
        ordered = annual[annual.ordered_modules > 0]
        records.append({**case,
            'status': summary['status'], 'time_limit_hit': summary['time_limit_hit'],
            'objective_usd': number(summary['objective_usd']), 'bound_usd': number(summary['bound_usd']),
            'mip_gap': number(summary['mip_gap']), 'solve_wall_s': summary.get('solve_wall_s'),
            'total_modules': summary['total_modules'], 'total_ordered_gwe': summary['total_modules']*0.077,
            'ordered_gwe_2050': summary['ordered_gwe_by_year'].get('2050'),
            'delivered_gwe_2050': summary['inservice_gwe_by_year'].get('2050'),
            'first_order_year': int(ordered.year.min()) if len(ordered) else None,
            'last_order_year': int(ordered.year.max()) if len(ordered) else None,
            'years_with_orders': len(ordered), 'manufacturing_years_at_whole_plant_cap': len(years_at_cap),
            'manufacturing_binding_years_json': json.dumps(years_at_cap),
            'manufacturing_peak_utilization': float(annual.manufacturing_utilization.max()),
            'manufacturing_capacity_weighted_utilization': annual.ordered_modules.sum()/annual.manufacturing_usable_cap_modules.sum(),
            'manufacturing_annual_peak_ordered_modules': annual.ordered_modules.max(),
            'criterion_passed': summary['criterion_passed'], 'first_window_start': summary['first_window_start'],
            'longest_run_years': summary['longest_run_years'], 'support_sunset_year': summary['sunset_year'],
            'joint_criterion_passed': viability['joint_criterion_passed'],
            'joint_first_window_start': viability['joint_first_window_start'],
            'joint_longest_run_years': viability['joint_longest_run_years'],
            'post_sunset_all_cohorts_viable': viability['post_sunset_all_cohorts_viable'],
            'post_sunset_negative_cohort_years': viability['post_sunset_negative_cohort_years'],
            'observation_years_after_first_joint_window': viability['observation_years_after_first_joint_window'],
            'joint_continues_through_order_horizon': viability['joint_continues_through_order_horizon'],
            'model_fingerprint': summary['model_fingerprint'],
        })
        input_hashes[run_id] = {'summary_sha256': hashlib.sha256(raw).hexdigest(), **hashes}
    frame = pd.DataFrame(records)
    frame.to_csv(out / 'manufacturing_summary.csv', index=False)
    pd.concat(yearly, ignore_index=True).to_csv(out / 'manufacturing_annual.csv', index=False)
    comparisons = []
    for _, group in frame.groupby(['base', 'price_band'], sort=False):
        rows = group.to_dict('records')
        lookup = {(r['growth'], r['national_cap_multiplier']): r for r in rows}
        reference = lookup[(0.2, 1.0)]
        for row in rows:
            if row['run_id'] != reference['run_id']:
                comparisons.append(compare(row, reference, 'versus_growth20_cap1'))
        for growth in GROWTHS:
            comparisons.append(compare(lookup[(growth, 2.0)], lookup[(growth, 1.0)], 'double_cap_same_growth'))
        for cap in CAP_MULTIPLIERS:
            for low, high in zip(GROWTHS, GROWTHS[1:]):
                comparisons.append(compare(lookup[(high, cap)], lookup[(low, cap)], 'raise_growth_same_cap'))
    pairwise = pd.DataFrame(comparisons)
    pairwise.to_csv(out / 'objective_comparisons.csv', index=False)
    n_cells = len(GROWTHS) * len(CAP_MULTIPLIERS)
    growth_text = '/'.join(f'{g*100:.0f}' for g in GROWTHS)
    proven_text = ('the upper end of a proven bracket' if all(s['bracket_proven'] is True for s in sources.values()) else
                   'the upper end of the frontier bracket (brackets not proven: ' + ', '.join(k for k, s in sources.items() if s['bracket_proven'] is not True) + ')')
    lines = [
        '# Manufacturing-cap sensitivity at fixed prices', '',
        f'Only {diag_common.run_label(identity)}, P0 platform complete plans are compared. Within one price band of each cost/learning base, the {n_cells} cells share exactly the same Delta; the annual growth rate ({growth_text}%) and the national manufacturing cap (original value or doubled) change. Threshold + 20 uses {proven_text} and is not treated as an exact mathematical threshold; Delta 150 is an optimistic payment-commitment stress level.', '',
        f'All {len(frame)} cells finished; main status counts: {frame.status.value_counts().to_dict()}. The execution identity was unchanged from start to end.', '',
        'The NPV interval is [incumbent objective, solver bound]; the interval of the difference in optimal value between A and B is [objective_A - bound_B, bound_A - objective_B], and an improvement is marked "proven" only when its lower end exceeds 1 USD. These are bounds under the given piecewise-linear learning approximation and solver numerics, not statistical significance. Raising the manufacturing cap can change the range covered by the learning breakpoints; the original piecewise-linear error settings are kept. Ordered GW and annual paths describe the incumbent found; they are not taken as scale-optimal or unique because objective values are close.', '',
        'The denominator of manufacturing utilization is the number of modules available from manufacturing_cap_modules after rounding to whole plants; "years at the cap" does not imply a positive shadow price and does not by itself show real under-investment in manufacturing. Cumulative output is a model plan, not committed factory construction.', '',
        'The joint criterion of consecutive orders and non-negative annual cohorts keeps the general policy and Delta. Annual cohorts include full-life tail value and cross-subsidy among projects of the same year; no L0 succession was re-solved. The fuel, grid and funding diagnostics are collected by collect_diagnostics.py; this script does not build those quantity ledgers. The standalone post-hoc script keeps the summary funding fields of its interface unchanged.', '',
    ]
    for (base, band), group in frame.groupby(['base', 'price_band'], sort=False):
        lines.extend([f'## {base} / {band} / Delta {group.delta_usd_per_mwh.iloc[0]:.6f} USD/MWh', '',
                      '| Annual growth | National cap multiple | Status | NPV lower/upper, billion USD | GW ordered over the horizon | Years at the manufacturing cap | Consecutive orders / joint criterion |',
                      '| --- | --- | --- | --- | --- | --- | --- |'])
        for r in group.to_dict('records'):
            bound = f"{r['bound_usd']/1e9:.4f}" if r['bound_usd'] is not None else 'unavailable'
            lines.append(f"| {r['growth']:.0%} | {r['national_cap_multiplier']:.0f} | {r['status']} | {r['objective_usd']/1e9:.4f} / {bound} | {r['total_ordered_gwe']:.3f} | {r['manufacturing_years_at_whole_plant_cap']} | {r['criterion_passed']} / {r['joint_criterion_passed']} |")
        lines.append('')
        scoped = pairwise[(pairwise.base == base) & (pairwise.price_band == band)
                          & (pairwise.comparison_type == 'versus_growth20_cap1')]
        proven = scoped[scoped.optimal_npv_improvement_proven == True]  # noqa: E712
        lines.extend([f'Against 20% growth and the original national cap, the optimal-NPV improvement of {len(proven)} of {len(scoped)} relaxed cells is proven by the solver bounds. The intervals are in objective_comparisons.csv; for the other cells no direction is drawn from small incumbent differences.', ''])
    (out / 'analysis_notes.md').write_text('\n'.join(lines))
    (out / 'analysis_metadata.json').write_text(json.dumps(dict(
        code_identity=identity, batch=str(batch.resolve()), n_runs=len(frame),
        execution_identity_sha256=meta['execution_identity_sha256'],
        source_and_inputs_unchanged=meta['execution_identity_unchanged'],
        status_counts=frame.status.value_counts().to_dict(), max_main_mip_gap=float(frame.mip_gap.max()),
        posthoc_script_sha256=diag_common.sha(Path(sustained.__file__)), input_hashes=input_hashes,
        source_thresholds=sources, design=design.to_dict('records'),
        comparator_tolerance_usd=1.0, no_solver_called=True), indent=2) + '\n')
    print(frame[['run_id','status','objective_usd','bound_usd','total_ordered_gwe','criterion_passed','joint_criterion_passed']].to_string(index=False))
    print('Wrote', out)


if __name__ == '__main__':
    main()

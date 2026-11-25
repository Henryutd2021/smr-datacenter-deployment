"""Inspect only explicitly listed final batches; never include superseded results.

Constraint and sustained-commercialization diagnostics of the 25d views. A named set fixes the batches and the output
folder:
  complete_plans  main + fixed_manufacturing           -> ANALYSIS/diagnostics_complete_plans
  fixed           fixed_manufacturing                  -> ANALYSIS/diagnostics_fixed
  min_support     min_support_<case>, four cases       -> ANALYSIS/diagnostics_min_support
  new_cases       new_fixed + new_l3                   -> ANALYSIS/diagnostics_new_cases
  stage4          new_fixed4                           -> ANALYSIS/diagnostics_stage4
  stage4_l3       min_support_long                     -> ANALYSIS/diagnostics_stage4_l3
Every run directory under a batch holding summary.json and config.yaml is analysed (threshold_plan included);
symlinked view runs are followed. Rows are written in label order.

Usage: python collect_diagnostics.py SET [--base VIEWS] [--out-dir DIR] [--workers 2] [--only GLOB]
"""
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatch
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_common  # noqa: E402

diag_common.single_thread_env()

import pandas as pd  # noqa: E402

from smr_dc_learning.commercialization import ROOT, diagnostics as diagnostics_module, provenance  # noqa: E402
from smr_dc_learning.commercialization.diagnostics import analyze_run  # noqa: E402
import posthoc_sustained  # noqa: E402
from layout import ANALYSIS, MIN_SUPPORT_CASES, VIEWS  # noqa: E402

SETS = {
    "complete_plans": (["main", "fixed_manufacturing"], "diagnostics_complete_plans"),
    "fixed": (["fixed_manufacturing"], "diagnostics_fixed"),
    "min_support": ([f"min_support_{case}" for case in MIN_SUPPORT_CASES], "diagnostics_min_support"),
    "new_cases": (["new_fixed", "new_l3"], "diagnostics_new_cases"),
    "stage4": (["new_fixed4"], "diagnostics_stage4"),                       # stage 4: its own recorded commit
    "stage4_l3": (["min_support_long"], "diagnostics_stage4_l3"),
}


def one(args):
    run, label, out, root = args
    diag_common.accept_replaced_inputs(diagnostics_module)
    result = analyze_run(root, run, out / 'constraints' / label)
    row, annual, detail = posthoc_sustained.analyze_run(run)
    row['run_relative_path'] = label
    for r in annual:
        r['run_relative_path'] = label
    return result, row, annual, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('set', choices=sorted(SETS))
    parser.add_argument('--base', type=Path, default=VIEWS, help='batch layout (default: the 25d views)')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--workers', type=int, default=diag_common.DEFAULT_WORKERS)
    parser.add_argument('--only', help='label glob for a validation subset, e.g. "main/basis_mid-000*"')
    args = parser.parse_args()
    if not 1 <= args.workers <= diag_common.MAX_WORKERS:
        raise SystemExit(f'--workers must be 1..{diag_common.MAX_WORKERS}')
    names, folder = SETS[args.set]
    batches = [args.base / name for name in names]
    out_dir = diag_common.check_out_dir(args.out_dir or ANALYSIS / folder)
    metas = {b.name: diag_common.batch_meta(b) for b in batches}
    identity = diag_common.code_identity(metas)
    replaced = diag_common.accept_replaced_inputs(diagnostics_module)
    roots = {b.name: diag_common.data_root(metas[b.name]) for b in batches}
    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    source_identity = provenance.execution_identity(ROOT, [])
    (out_dir / 'analysis_execution_identity.json').write_text(json.dumps(source_identity, indent=2))
    jobs = []
    for batch in batches:
        for path in diag_common.summary_paths(batch):
            if (path.parent / 'config.yaml').exists():
                label = str(Path(batch.name) / path.parent.relative_to(batch))
                if args.only is None or fnmatch(label, args.only):
                    jobs.append((path.parent, label, out_dir, roots[batch.name]))
    diagnostics, rows, annual, details, errors = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [(job, pool.submit(one, job)) for job in jobs]
        for job, f in futures:
            try:
                diag, row, years, detail = f.result()
                diagnostics.append(diag); rows.append(row); annual.extend(years); details.append(detail)
            except Exception as exc:
                errors.append({'run': str(job[0]), 'error': repr(exc)})
    pd.json_normalize(diagnostics).to_csv(out_dir / 'constraint_summary.csv', index=False)
    pd.DataFrame(rows).to_csv(out_dir / 'sustained_summary.csv', index=False)
    pd.DataFrame(annual).to_csv(out_dir / 'sustained_annual.csv', index=False)
    invalid = [r for r in rows if r['analysis_status'] == 'invalid_input']
    disagreements = [r for r in rows if r['original_order_criterion_consistent'] is False]
    end_identity = provenance.execution_identity(ROOT, [])['sha256']
    source_unchanged = end_identity == source_identity['sha256']
    meta = dict(batches=[str(p.resolve()) for p in batches], scanned=len(jobs), completed=len(rows),
                errors=errors, invalid_inputs=invalid, criterion_disagreements=disagreements,
                interpretation=posthoc_sustained.INTERPRETATION, sources=details,
                analysis_source_root=str(ROOT), analysis_execution_identity_sha256=source_identity['sha256'],
                analysis_execution_identity_end_sha256=end_identity, analysis_source_unchanged=source_unchanged,
                diagnostic_module_sha256=hashlib.sha256(Path(diagnostics_module.__file__).read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                posthoc_script_sha256=hashlib.sha256(Path(posthoc_sustained.__file__).read_bytes()).hexdigest(),
                set=args.set, base=str(args.base.resolve()), only=args.only, code_identity=identity,
                accepted_input_replacements=replaced,
                analysis_data_roots={k: str(v) for k, v in roots.items()},
                batch_execution_identity_sha256={k: m.get('execution_identity_sha256') for k, m in metas.items()},
                workers=args.workers, wall_s=round(time.time() - t0, 1), no_solver_called=True)
    (out_dir / 'metadata.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(json.dumps({k: meta[k] for k in ['scanned', 'completed', 'errors', 'invalid_inputs', 'criterion_disagreements', 'wall_s']}))
    if errors or invalid or disagreements or not source_unchanged:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

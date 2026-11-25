"""Summarize the minimum-support cases and compare funding peaks across all saved sustained plans.

Counts are computed, not fixed, and the all-plans table is all_sustained_plans.csv. A case without a derivation
record, a finite L3 threshold, a min_support batch, a diagnostics row or a whole saved plan is reported in findings.json
(missing_support_cases) and left out of four_support_cases.csv instead of failing the summary; integrity checks (config
uplift = derived price, cell mapping, support bounds) still fail. Never solves.

The diagnostics folders (diagnostics_min_support/, diagnostics_complete_plans/) come from collect_diagnostics.py under
--diagnostics (default: the 25d analysis root).

Usage: python summarize_support.py [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import ANALYSIS, VIEWS  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

CASES = ["low20_s2035", "s2040", "low15_s2035", "high20_s2035"]
SUMMARY_KEYS = ["support_lower_bound_usd", "support_at_incumbent_usd", "min_support_lower_bound_usd",
                "min_support_no_recovery_usd", "min_support_status", "bound_usd", "mip_gap", "postsunset_gap_usd",
                "postsunset_gap_status"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, default=VIEWS, help="batch layout (default: the 25d views)")
    ap.add_argument("--diagnostics", type=Path, default=ANALYSIS, help="root holding diagnostics_min_support/ and diagnostics_complete_plans/")
    ap.add_argument("--derivation", type=Path, help="derivation records (default <base>/min_support_derivation)")
    ap.add_argument("--out", type=Path, default=ANALYSIS / "min_support_analysis")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    base, diagnostics = args.base.resolve(), args.diagnostics.resolve()
    derivations = (args.derivation or base / "min_support_derivation").resolve()
    sources, missing = {}, []

    def read_json(path):
        sources[str(path)] = digest(path)
        return json.loads(path.read_text())

    def read_csv(path):
        sources[str(path)] = digest(path)
        return pd.read_csv(path)

    support_folder = diagnostics / "diagnostics_min_support"
    meta = read_json(support_folder / "metadata.json")
    assert meta["analysis_source_unchanged"]
    assert not any(meta[k] for k in ["errors", "invalid_inputs", "criterion_disagreements"])
    sustained = read_csv(support_folder / "sustained_summary.csv")
    assert meta["completed"] == len(sustained)
    rows, joint_failed = [], []
    for index, case in enumerate(CASES):
        folder = base / f"min_support_{case}"
        run = folder / "l3_min_support-0000"
        relative = f"min_support_{case}/l3_min_support-0000"
        record_path = derivations / f"{case}.json"
        if not record_path.exists():
            missing.append(dict(case=case, reason=f"no derivation record {record_path}"))
            continue
        derivation = read_json(record_path)
        if derivation.get("status", "derived") != "derived" or derivation.get("derived_uplift_usd_per_mwh") is None:
            missing.append(dict(case=case, reason="no finite L3 threshold on this base, so no minimum-support run"))
            continue
        if not (folder / "experiments_meta.json").exists():
            missing.append(dict(case=case, reason=f"{folder} not built"))
            continue
        batch = read_json(folder / "experiments_meta.json")
        if batch["status"] != "done" or not batch["execution_identity_unchanged"] or batch.get("n_error"):
            missing.append(dict(case=case, reason=f"batch status {batch['status']}, errors {batch.get('n_error')}"))
            continue
        assert derivation["original_cell_index"] == index, (case, derivation["original_cell_index"])
        plan = pd.read_csv(folder / "plan.csv", dtype=str, keep_default_na=False).iloc[0].to_dict()
        support_check = derivation.get("support_batch") or {}
        if plan.get("source_run_id"):  # a 25d view renames one stage-3 run: it must be this case's cell
            overrides = json.loads(plan["overrides"])
            assert overrides["cost"] == derivation["cost"] and overrides["public_support"]["sunset_year"] == derivation["sunset_year"], \
                f"{folder} holds {plan['source_run_id']}, not the {case} cell; its view mapping is wrong"
            assert support_check.get("stage_run_id", plan["source_run_id"]) == plan["source_run_id"], case
        config_path = run / "config.yaml"
        sources[str(config_path)] = digest(config_path)
        config = yaml.safe_load(config_path.read_text())
        assert config["wtp"]["uplift_usd_per_mwh"] == derivation["derived_uplift_usd_per_mwh"], case
        selected = sustained.loc[sustained.run_relative_path.eq(relative) | sustained.run_dir.eq(str(run))
                                 | sustained.run_dir.map(lambda p: Path(p).resolve() == run.resolve())]
        if len(selected) != 1:
            missing.append(dict(case=case, reason=f"{len(selected)} diagnostics rows for {relative}"))
            continue
        original = read_json(run / "summary.json")
        row = selected.iloc[0].to_dict()
        if not row["whole_plan"] or any(original.get(k) is None for k in SUMMARY_KEYS[:4]):
            missing.append(dict(case=case, reason=f"no whole saved plan ({row['analysis_status']}: {row['analysis_reason']})"))
            continue
        if not row["joint_criterion_passed"]:
            joint_failed.append(case)
        summary_row = pd.read_csv(folder / "summary.csv").iloc[0]
        row.update(
            original_cell_index=index,
            case=case,
            # a one-run batch records its own wall time and window workers; a 25d view shares its stage, so the run's
            # own wall time and window worker count (solver.l3_workers, recorded as solves_per_worker) stand in
            batch_wall_s=batch["wall_s"] if "wall_s" in batch else float(summary_row["wall_s"]),
            runtime_window_workers=batch["solves_per_worker"] if "solves_per_worker" in batch else config["solver"]["l3_workers"],
            threshold_precision_met_at_derivation=derivation.get("threshold_precision_met", True),
            cost_tier=config["cost"]["tier"],
            system_learning_rate=config["cost"]["learning"]["system_lr"]["learning_rate"],
        )
        for key in SUMMARY_KEYS:
            row[key] = original[key]
        assert 0 <= row["support_lower_bound_usd"] <= row["support_at_incumbent_usd"], case
        assert 0 <= row["min_support_lower_bound_usd"] <= row["min_support_no_recovery_usd"], case
        rows.append(row)
    plans_dir = diagnostics / "diagnostics_complete_plans"
    previous = read_csv(plans_dir / "sustained_summary.csv")
    all_plans = pd.concat([previous, sustained], ignore_index=True)
    assert all_plans.run_dir.is_unique
    maximum = all_plans.loc[all_plans.peak_funding_need_usd.idxmax()]
    out = args.out.resolve()
    allowed = [ANALYSIS.resolve()]
    assert any(out.is_relative_to(a) for a in allowed), f"refusing to write {out}"
    if out.exists():
        assert args.overwrite, f"{out} exists; pass --overwrite to replace it"
        for path in out.iterdir():
            path.unlink()
    out.mkdir(parents=True, exist_ok=True)
    columns = list(sustained.columns) + [c for c in ["original_cell_index", "case", "batch_wall_s", "runtime_window_workers",
                                                     "threshold_precision_met_at_derivation", "cost_tier", "system_learning_rate",
                                                     *SUMMARY_KEYS] if c not in sustained.columns]
    pd.DataFrame(rows, columns=columns).to_csv(out / "four_support_cases.csv", index=False)
    all_plans.to_csv(out / "all_sustained_plans.csv", index=False)
    record = dict(
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        support_cases=len(rows),
        support_cases_expected=len(CASES),
        missing_support_cases=missing,
        support_cases_failing_joint_criterion=joint_failed,
        full_plans=len(all_plans),
        complete_plans=len(previous),
        support_plans=len(sustained),
        positive_plans=int(all_plans.total_modules_original.gt(0).sum()),
        joint_criterion_passed=int(all_plans.joint_criterion_passed.sum()),
        maximum_saved_plan_funding_need_usd=float(maximum.peak_funding_need_usd),
        maximum_funding_need_year=int(maximum.peak_deficit_year_original),
        maximum_funding_source=str(maximum.run_dir),
        maximum_funding_plan_status=str(maximum.status_original),
        sources_sha256=sources,
        interpretation=[
            "Each price is its own proven feasible frontier upper endpoint plus 5; prices differ, "
            "so cross-case differences are not causal effects of learning rate or sunset.",
            "Net recoverable support and nonrecoverable support are distinct optimization "
            "objectives and may select different plans.",
            "Physical quantities, windows and funding peaks refer only to the saved main "
            "net-support plan.",
            "Support is present value in 2024 real USD, discounted to 2030; funding need is "
            "undiscounted cumulative cash before flexible support injections.",
            "The overall peak is the maximum among saved plans, not an unconditional "
            "financing bound or equity requirement.",
        ],
        base=str(base),
        diagnostics=str(diagnostics),
        derivations=str(derivations),
        script_sha256=digest(Path(__file__)),
    )
    assert all(digest(Path(path)) == value for path, value in sources.items())
    (out / "findings.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ["sources_sha256", "interpretation"]}))


if __name__ == "__main__":
    main()

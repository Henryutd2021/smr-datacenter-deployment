"""Read completed sensitivity artifacts, verify hashes, and summarize endpoint timing.

Run after analyze_fixed_manufacturing.py (and plot_fixed_manufacturing.py for the figure line). Counts are
design-derived (runs = 4 groups x 3 growths x 2 caps; annual rows = sum of the runs' order years; comparisons = 12 per
group); the findings (joint passes, continuation to the order horizon, negative cohorts) are computed, not asserted, and
the narrative is generated from the data. Source thresholds: the recorded source rows and files are re-hashed and the
thresholds are compared with the driver's derived_prices.json or a batch's saved source_thresholds.json, whichever
exists.

Usage: python finalize_fixed_manufacturing.py [--base VIEWS] [--out ANALYSIS/fixed_manufacturing]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_common  # noqa: E402
from layout import ANALYSIS, VIEWS, at  # noqa: E402

GROUPS = [("B1", "threshold_plus20"), ("B1", "delta150"), ("B2", "threshold_plus20"), ("B2", "delta150")]
GROWTHS, CAP_MULTIPLIERS = (0.2, 0.3, 0.4), (1.0, 2.0)
REFERENCE, CANDIDATE = (0.2, 1.0), (0.4, 2.0)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def span(values) -> str:
    values = [int(float(v)) for v in values if v not in ("", None)]
    return f"{min(values)}—{max(values)}" if values else "—"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=VIEWS)
    ap.add_argument("--out", type=Path, default=ANALYSIS / "fixed_manufacturing")
    args = ap.parse_args()
    out, batch_dir = diag_common.check_out_dir(args.out), args.base / "fixed_manufacturing"
    metadata = json.loads((out / "analysis_metadata.json").read_text())
    batch = json.loads((batch_dir / "experiments_meta.json").read_text())
    summary = read_csv(out / "manufacturing_summary.csv")
    annual = read_csv(out / "manufacturing_annual.csv")
    pairs = read_csv(out / "objective_comparisons.csv")
    sustained = read_csv(out / "sustained" / "sustained_summary.csv")
    sustained_annual = read_csv(out / "sustained" / "sustained_annual.csv")
    n_runs = len(metadata["design"])
    n_years = sum(int(r["last_order_year"]) - int(r["first_order_year"]) + 1 for r in sustained)
    # per group: five cells versus growth 20 % / cap x1, cap doubled at each growth, growth raised at each cap
    n_pairs = len(GROUPS) * (len(GROWTHS) * len(CAP_MULTIPLIERS) - 1 + len(GROWTHS) + len(CAP_MULTIPLIERS) * (len(GROWTHS) - 1))
    assert n_runs == len(GROUPS) * len(GROWTHS) * len(CAP_MULTIPLIERS)
    assert len(summary) == len(sustained) == n_runs == batch["n_done"]
    assert len(annual) == len(sustained_annual) == n_years
    assert len(pairs) == n_pairs
    assert all(row["analysis_status"] == "available" for row in sustained)
    assert all(row["original_order_criterion_consistent"] == "True" for row in sustained)
    assert all(float(row["manufacturing_excess_modules"]) == 0 for row in annual)
    assert batch["status"] == "done" and batch["n_error"] == 0
    assert batch["execution_identity_unchanged"]
    assert batch["execution_identity_sha256"] == batch["execution_identity_end_sha256"]

    n_verified_files = 0
    for record in metadata["input_hashes"].values():
        for filename, expected in record["input_sha256"].items():
            assert sha256(at(record["run_dir"]) / filename) == expected
            n_verified_files += 1
    thresholds = {}
    for label, record in metadata["source_thresholds"].items():
        lines = at(record["source_jsonl"]).read_bytes().splitlines()
        selected = lines[record["source_line_number"] - 1]
        assert hashlib.sha256(selected).hexdigest() == record["source_line_sha256"]
        assert json.loads(selected)["required_uplift_usd_per_mwh"] == record["threshold"]
        for filename, expected in record["source_files_sha256"].items():
            assert sha256(at(record["source_run_dir"]) / filename) == expected
            n_verified_files += 1
        thresholds[label] = record["threshold"]
    cross_checks = []
    prices = args.base.parent / "derived_prices.json"
    if prices.exists():   # 25d driver: the thresholds it priced stage 2 with
        derived = json.loads(prices.read_text())["platform_deploy_P0"]
        assert {k: derived[k] for k in thresholds} == thresholds
        cross_checks.append(str(prices))
    saved = batch_dir / "source_thresholds.json"
    if saved.exists():    # a batch that saved its selected source rows
        sources = json.loads(saved.read_text())["sources"]
        assert {k: sources[k]["threshold"] for k in thresholds} == thresholds
        cross_checks.append(str(saved))
    for row in summary:
        assert float(row["source_threshold_usd_per_mwh"]) == thresholds[row["base"]]

    sustained_by_run = {row["run_relative_path"]: row for row in sustained}
    lookup = {(r["base"], r["price_band"], float(r["growth"]), float(r["national_cap_multiplier"])): r for r in summary}
    rows = []
    for base, band in GROUPS:
        reference = lookup[(base, band, *REFERENCE)]
        candidate = lookup[(base, band, *CANDIDATE)]
        pair = next(row for row in pairs if row["comparison_type"] == "versus_growth20_cap1" and row["candidate_run_id"] == candidate["run_id"])
        row = {
            "base": base,
            "price_band": band,
            "delta_usd_per_mwh": float(reference["delta_usd_per_mwh"]),
            "reference_run_id": reference["run_id"],
            "candidate_run_id": candidate["run_id"],
            "reference_growth": REFERENCE[0],
            "reference_cap_multiplier": REFERENCE[1],
            "candidate_growth": CANDIDATE[0],
            "candidate_cap_multiplier": CANDIDATE[1],
            "npv_gain_lower_usd": float(pair["optimal_npv_difference_lower_usd"]),
            "npv_gain_upper_usd": float(pair["optimal_npv_difference_upper_usd"]),
        }
        for label, plan in [("reference", reference), ("candidate", candidate)]:
            run_annual = [item for item in annual if item["run_id"] == plan["run_id"]]
            modules = sum(float(item["ordered_modules"]) for item in run_annual)
            row[f"{label}_objective_usd"] = float(plan["objective_usd"])
            row[f"{label}_bound_usd"] = float(plan["bound_usd"])
            row[f"{label}_ordered_gwe"] = float(plan["total_ordered_gwe"])
            row[f"{label}_module_weighted_order_year"] = sum(int(item["year"]) * float(item["ordered_modules"]) for item in run_annual) / modules if modules else None
            for year in [2035, 2040, 2050]:
                row[f"{label}_modules_ordered_through_{year}"] = int(sum(float(item["ordered_modules"]) for item in run_annual if int(item["year"]) <= year))
            detail = sustained_by_run[plan["run_id"]]
            for field in ["joint_criterion_passed", "joint_first_window_start", "joint_first_window_end", "joint_longest_run_years", "observation_years_after_first_joint_window", "joint_first_failure_after_first_window", "joint_continues_through_order_horizon"]:
                row[f"{label}_{field}"] = detail[field]
        rows.append(row)

    with (out / "timing_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    passed = [row for row in sustained if row["joint_criterion_passed"] == "True"]
    continued = [row for row in passed if row["joint_continues_through_order_horizon"] == "True"]
    negative_years = sum(int(row["post_sunset_negative_cohort_years"]) for row in sustained)
    last_year = {int(row["last_order_year"]) for row in sustained}
    findings = {
        "n_runs": n_runs,
        "n_manufacturing_annual_rows": n_years,
        "n_comparisons": n_pairs,
        "status_counts": metadata["status_counts"],
        "max_main_mip_gap": metadata["max_main_mip_gap"],
        "execution_identity_sha256": batch["execution_identity_sha256"],
        "execution_identity_unchanged": True,
        "analysis_and_source_files_reverified": n_verified_files,
        "source_selected_lines_and_snapshot_reverified": True,
        "original_criterion_disagreements": sum(row["original_order_criterion_consistent"] != "True" for row in sustained),
        "joint_passed": len(passed),
        "joint_failed": n_runs - len(passed),
        # key name fixed (order horizon ends 2060); counts passes continuing through the last order year
        "joint_passed_and_continued_through_2060": len(continued),
        "post_sunset_negative_cohort_years_all_runs": negative_years,
        "order_horizon_last_year": sorted(last_year),
        "source_thresholds_usd_per_mwh": thresholds,
        "source_threshold_cross_checks": cross_checks,
        "endpoint_comparisons": rows,
    }
    (out / "analysis_findings.json").write_text(json.dumps(findings, indent=2) + "\n")

    length = {int(row["consecutive_years"]) for row in sustained}
    line = {float(row["line_modules_per_year"]) for row in sustained}
    sunsets = {row["sunset_year_original"] for row in sustained}
    status = metadata["status_counts"]
    narrative = [
        "## Same-price comparisons",
        "",
        f"The table compares {REFERENCE[0]:.0%} annual growth with the original national cap against {CANDIDATE[0]:.0%} annual growth with a doubled national cap. NPV is the present value in billion 2024 USD; GW is the nameplate capacity ordered over the horizon, not capacity supplying power in any one year. The improvement interval accounts for the bounds of both solves.",
        "",
        "| Base and fixed Delta (USD/MWh) | NPV incumbent: original -> relaxed | NPV improvement bounds | GW ordered: original -> relaxed | Module-weighted order year: original -> relaxed | Joint criterion |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        years = " → ".join("—" if row[f"{k}_module_weighted_order_year"] is None else f"{row[f'{k}_module_weighted_order_year']:.2f}" for k in ("reference", "candidate"))
        narrative.append(f"| {row['base']} / {row['delta_usd_per_mwh']:.6f} | {row['reference_objective_usd']/1e9:.4f} → {row['candidate_objective_usd']/1e9:.4f} | {row['npv_gain_lower_usd']/1e9:.4f} to {row['npv_gain_upper_usd']/1e9:.4f} | {row['reference_ordered_gwe']:.3f} → {row['candidate_ordered_gwe']:.3f} | {years} | {row['reference_joint_criterion_passed']} → {row['candidate_joint_criterion_passed']} |")
    doubled = []
    for base, band in GROUPS:
        cells = [p for p in pairs if p["comparison_type"] == "double_cap_same_growth" and p["base"] == base and p["price_band"] == band]
        bounds = ", ".join(f"{float(p['candidate_growth']):.0%} growth {float(p['optimal_npv_difference_lower_usd'])/1e9:.6f} to {float(p['optimal_npv_difference_upper_usd'])/1e9:.6f}" for p in cells)
        proven = sum(p["optimal_npv_improvement_proven"] == "True" for p in cells)
        doubled.append(f"{base} / {band}: {proven}/{len(cells)} cells with a proven improvement ({bounds})")
    narrative += [
        "",
        "Bounds on the optimal-NPV improvement from doubling the national cap at the same growth rate (billion USD; proven only when the lower end exceeds 1 USD; intervals that cross zero are not read as a certain gain): " + "; ".join(doubled) + ".",
        "",
        "Order years and joint criterion of the six cells of each group (per cell in manufacturing_summary.csv; early module counts in timing_comparison.csv):",
        "",
        "| Base / price band | Order years | Cells passing the joint criterion | First joint window start | Longest joint run, years | Years observed after the first window | First failure after the first window | Cells continuing to the end of the order horizon |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for base, band in GROUPS:
        cells = [r for r in summary if r["base"] == base and r["price_band"] == band]
        details = [sustained_by_run[r["run_id"]] for r in cells]
        ok = [d for d in details if d["joint_criterion_passed"] == "True"]
        narrative.append(f"| {base} / {band} | {span([r['first_order_year'] for r in cells] + [r['last_order_year'] for r in cells])} | {len(ok)}/{len(cells)} | {span(d['joint_first_window_start'] for d in ok)} | {span(d['joint_longest_run_years'] for d in ok)} | {span(d['observation_years_after_first_joint_window'] for d in ok)} | {span(d['joint_first_failure_after_first_window'] for d in ok)} | {sum(d['joint_continues_through_order_horizon'] == 'True' for d in ok)} |")
    narrative += [
        "",
        "## Joint criterion after the end of support",
        "",
        f"The joint criterion is checked after the saved end year of dedicated support ({', '.join(sorted(s or 'none' for s in sunsets))}) over {'/'.join(map(str, sorted(length)))} consecutive years, with at least {'/'.join(f'{x:g}' for x in sorted(line))} modules ordered each year and a full-life cohort NPV of that year of at least minus 1 USD; the Delta and general policy of the scenario are kept. {len(passed)}/{n_runs} cells pass; of those, {len(continued)} keep the joint condition every year up to the end of the order horizon ({'/'.join(map(str, sorted(last_year)))}). Across all {n_runs} cells, {negative_years} annual cohorts after the end of support have an NPV below the tolerance.",
        "",
        "Passing a window, continuing every year to the end of the horizon, and surviving after an L0 succession are three different questions. Only the first two are checked here; no L0 succession was run. Cohorts are summed by order year, allow cross-subsidy among projects of the same year, and include tail cash after the contract; the criterion does not guarantee that each project is viable on its own. These path findings describe the current incumbent and do not prove a unique optimal order path.",
        "",
        "The manufacturing cap is an exogenous stress path, with no factory investment decision, expansion cost or survey of real capacity. Reaching the annual cap, or a higher NPV after relaxing it, cannot be converted directly into real under-investment. Manufacturing utilization uses the annual cap after rounding to whole plants; the cumulative number of plants ordered is not a number of factories.",
        "",
        "## Integrity checks",
        "",
        f"All {n_runs} cells finished: {status.get('optimal', 0)} optimal (original tolerance), {status.get('time_limit', 0)} time_limit, no error; the largest relative gap of the main solves is {metadata['max_main_mip_gap']*100:.8f}%. The original order criterion recomputed for {n_runs} cells shows no difference, and no annual manufacturing limit is exceeded. {n_verified_files} hashes of original run and threshold input files and {len(thresholds)} source threshold rows were checked; the thresholds agree with {(', '.join(Path(p).name for p in cross_checks)) or 'no external record'}.",
        "",
        f"The execution identity was unchanged from start to end: `{batch['execution_identity_sha256']}`. `analysis_metadata.json` keeps the B1 and B2 source rows, thresholds, design and the input hashes of each run.",
        "",
    ]
    figures = [p.name for p in sorted(out.glob("*.png"))]
    if figures:
        narrative += ["Figures: " + ", ".join(f"`{name}`" for name in figures) + " (plot_fixed_manufacturing.py).", ""]
    notes_path = out / "analysis_notes.md"
    notes = notes_path.read_text().split("\n## Same-price comparisons\n")[0].rstrip()
    notes_path.write_text(notes + "\n\n" + "\n".join(narrative))
    print(json.dumps({key: value for key, value in findings.items() if key != "endpoint_comparisons"}, indent=2))


if __name__ == "__main__":
    main()

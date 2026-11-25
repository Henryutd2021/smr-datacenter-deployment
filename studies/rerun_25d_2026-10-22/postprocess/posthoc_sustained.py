#!/usr/bin/env python3
"""Read-only sustained-commercialization diagnostics for saved single-run outputs.

Usage: python posthoc_sustained.py RESULTS_ROOT --out-dir NEW_ANALYSIS_DIRECTORY
Requires PyYAML; uses no repository imports and never calls a solver.
API: analyze_run(run_dir) -> (summary_row, annual_rows, input_metadata)
     analyze_tree(results_root, out_dir) -> metadata
Existing output files are never overwritten. Original run files are never written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import yaml

NPV_TOLERANCE_USD = 1.0
# Absolute comparison allowance for cancellation in saved billion-dollar cash sums.
# This is distinct from the economic tolerance and never changes solver settings.
NPV_COMPARISON_EPSILON_USD = 1e-5
ORDER_TOLERANCE_MODULES = 1e-9
OUTPUT_NAMES = ("sustained_summary.csv", "sustained_annual.csv", "sustained_metadata.json")
DERIVED_FIELDS = (
    "criterion_passed_recomputed",
    "first_window_start_recomputed",
    "longest_run_years_recomputed",
    "criterion_passed_matches",
    "first_window_start_matches",
    "longest_run_years_matches",
    "original_order_criterion_consistent",
    "joint_criterion_passed",
    "joint_first_window_start",
    "joint_first_window_end",
    "joint_longest_run_years",
    "joint_first_window_min_modules",
    "joint_first_window_min_cohort_npv_usd",
    "joint_first_window_sum_cohort_npv_usd",
    "post_sunset_observed_years",
    "post_sunset_ordered_modules",
    "post_sunset_min_cohort_npv_usd",
    "post_sunset_negative_cohort_years",
    "post_sunset_cohort_shortfall_usd",
    "post_sunset_all_cohorts_viable",
    "observation_years_after_first_joint_window",
    "joint_failure_years_after_first_window",
    "joint_first_failure_after_first_window",
    "joint_continues_through_order_horizon",
    "remaining_observation_has_another_full_window",
    "peak_funding_need_usd",
    "funding_before_l3_flexible_support_payments",
)
ANNUAL_FIELDS = (
    "run_dir",
    "run_relative_path",
    "year",
    "ordered_plants",
    "ordered_modules",
    "cohort_npv_pv_usd",
    "after_support_sunset",
    "order_line_met",
    "cohort_viable_with_tolerance",
    "joint_year_pass",
    "order_run_years",
    "joint_run_years",
    "order_window_ending_here",
    "joint_window_ending_here",
    "in_first_joint_window",
    "after_first_joint_window",
)
INTERPRETATION = {
    "purpose": (
        "Conditional descriptive postprocessing of saved deployment plans; no optimization or "
        "new constraints."
    ),
    "whole_plan": (
        "Only optimal or time_limit with finite objective, no top-level/solver failed_year, no "
        "unresolved flag, complete unique cohort years, valid integer plant rows, and "
        "reconciled module totals. Otherwise derived metrics are null and annual rows are "
        "absent. Empty plants with complete zero cohorts is a legitimate zero-deployment plan."
    ),
    "time_limits": (
        "A whole incumbent can be evaluated; time_limit does not certify optimality. Original "
        "time_limit_hit is retained because auxiliary stages can time out even when main status "
        "is optimal."
    ),
    "criterion": (
        "After the saved support sunset, every year in a consecutive configured-length window "
        "must have ordered modules >= configured line minus 1e-9 and cohort NPV >= -1 USD "
        "with a separate 0.00001 USD absolute floating-point comparison allowance. Scan "
        "every possible window. Five-year total NPV is not a substitute for every year's "
        "viability. The configured length is usually five, not hard-coded."
    ),
    "cohort_aggregation": (
        "Cohort NPV is the full-lifetime NPV of all plants ordered within the same year, in the "
        "saved model PV convention and base year; it includes tail/merchant value and permits "
        "cross-subsidy within that annual cohort. It is not calendar-year operating profit or "
        "proof of each plant's viability."
    ),
    "finite_observation": (
        "Passing one full window does not prove indefinite commercialization. Report the "
        "remaining observed order years after its end, subsequent failing years and first "
        "failure. Continued-through-horizon is null if no remaining years exist. Fewer than "
        "another full window provides only that shorter follow-up, and nothing is extrapolated "
        "beyond the order horizon."
    ),
    "support_sunset": (
        "Use summary.sunset_year: the last scheduled supported order year within the modeled "
        "horizon, not the last actual supported order or aid payment. Null means no supported "
        "order years in that horizon. configured_public_support_sunset_year is retained "
        "separately and governs L3, not every lens."
    ),
    "general_policy_delta": (
        "Keep saved carbon/mandated-premium flags and the config WTP uplift Delta. These "
        "conditions are retained by this diagnostic; passing is not evidence of viability after "
        "removing them. Saved policy uplift is demand-volume weighted, not weighted by signed "
        "contracts. No L0 handoff counterfactual is computed."
    ),
    "funding": (
        "Original peak_deficit_usd is a nonpositive minimum of cumulative full-lifetime "
        "undiscounted annual cash in 2024 USD. Positive peak_funding_need_usd is its negation. "
        "Tail and merchant cash remain at their payment years; future cash is not moved "
        "forward. Operating-year y cash is paid in y+1. This is not discounted support or a "
        "financing constraint."
    ),
    "l3_funding": (
        "For public_min_support, flexible L3 support PV has no explicit payment "
        "schedule/injection in the cash ledger. The reported funding need is before those "
        "flexible support payments; ordinary ITC/grant/PTC cash, where applicable, is already "
        "in the ledger. Guarantees affect discounting, not a debt cash-flow schedule."
    ),
    "shortfall": (
        "post_sunset_negative_cohort_years counts NPV < -1 USD minus the 0.00001 USD "
        "comparison allowance; raw NPV values are never rounded or changed. "
        "post_sunset_cohort_shortfall_usd sums max(0,-NPV) across all post-sunset years, "
        "retaining sub-dollar amounts. These are descriptive cohort PVs, not timed financing "
        "payments."
    ),
    "comparison": (
        "Recomputed order-only criterion, first passing window, and longest streak are compared "
        "individually with original summary fields. Missing original comparison fields yield "
        "null, disagreements remain visible and do not erase an otherwise valid plan."
    ),
    "missing_values": (
        "CSV empty cells mean unavailable/not applicable, never inferred zero. Invalid "
        "complete-plan claims are labeled invalid_input; non-run aggregate summaries are "
        "labeled not_run_summary."
    ),
    "frontier": (
        "These are outcomes of individual saved paths. No monotonicity in Delta, binary "
        "frontier, threshold minimality, or post-handoff survival is inferred."
    ),
}


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not a boolean")
    try:
        answer = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(answer):
        raise ValueError(f"{name} must be finite")
    return answer


def _integer(value, name):
    answer = _number(value, name)
    if abs(answer - round(answer)) > 1e-6:
        raise ValueError(f"{name} must be an integer")
    return round(answer)


def _read(path, detail):
    raw = path.read_bytes()
    detail["input_sha256"][path.name] = hashlib.sha256(raw).hexdigest()
    return raw.decode("utf-8-sig")


def _table(path, required, detail):
    reader = csv.DictReader(io.StringIO(_read(path, detail)))
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not set(required) <= set(fields):
        raise ValueError(f"{path.name} needs unique columns including {', '.join(required)}")
    return list(reader)


def _json_cell(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False) if value is not None else None


def _record(run):
    row = dict(
        run_dir=str(run),
        run_relative_path=None,
        analysis_status="invalid_input",
        analysis_reason=None,
        whole_plan=False,
        status_original=None,
        lens=None,
        policy=None,
        objective_usd_original=None,
        total_modules_original=None,
        unresolved_original=None,
        failed_year_original=None,
        solver_failed_year_original=None,
        time_limit_hit_original=None,
        plan_optimality_proven=None,
        criterion_passed_original=None,
        first_window_start_original=None,
        longest_run_years_original=None,
        main_criterion_passed_original=None,
        window_start_l3_original=None,
        sunset_year_original=None,
        configured_public_support_sunset_year=None,
        delta_usd_per_mwh=None,
        market_support_json=None,
        wtp_policy_terms_json=None,
        post_sunset_wtp_policy_dependent_original=None,
        wtp_policy_uplift_usd_per_mwh_original=None,
        peak_deficit_usd_original=None,
        peak_deficit_year_original=None,
        payback_year_original=None,
        first_order_year=None,
        last_order_year=None,
        pv_base_year=None,
        line_modules_per_year=None,
        consecutive_years=None,
        cohort_npv_tolerance_usd=NPV_TOLERANCE_USD,
        cohort_npv_comparison_epsilon_usd=NPV_COMPARISON_EPSILON_USD,
    )
    row.update(dict.fromkeys(DERIVED_FIELDS))
    return row


def analyze_run(run_dir):
    """Return a summary row, complete annual rows (or []), and read-input hashes.

    Malformed individual runs become invalid_input rows so a batch can finish.
    A claimed whole plan is not accepted until its complete input tables validate.
    """
    run = Path(run_dir).resolve()
    row, detail = _record(run), dict(run_dir=str(run), input_sha256={})
    try:
        summary = json.loads(_read(run / "summary.json", detail))
        if not isinstance(summary, dict):
            raise ValueError("summary.json must be an object")
        if "status" not in summary or "objective_usd" not in summary:
            row.update(
                analysis_status="not_run_summary", analysis_reason="Not a single-run summary schema"
            )
            return row, [], detail
        for name in (
            "status",
            "objective_usd",
            "total_modules",
            "unresolved",
            "failed_year",
            "time_limit_hit",
            "criterion_passed",
            "first_window_start",
            "longest_run_years",
            "main_criterion_passed",
            "sunset_year",
            "post_sunset_wtp_policy_dependent",
            "wtp_policy_uplift_usd_per_mwh",
            "peak_deficit_usd",
            "peak_deficit_year",
            "payback_year",
        ):
            row[name + "_original"] = summary.get(name)
        solver_meta = summary.get("solver_meta") or {}
        if not isinstance(solver_meta, dict):
            raise ValueError("solver_meta must be an object or null")
        row.update(
            lens=summary.get("lens"),
            policy=summary.get("policy"),
            solver_failed_year_original=solver_meta.get("failed_year"),
            window_start_l3_original=summary.get("window_start"),
            market_support_json=_json_cell(summary.get("market_support")),
            wtp_policy_terms_json=_json_cell(summary.get("wtp_policy_terms")),
        )
        config = None
        if (run / "config.yaml").is_file():
            config = yaml.safe_load(_read(run / "config.yaml", detail))
            if not isinstance(config, dict):
                raise ValueError("config.yaml must be a mapping")
            row.update(
                configured_public_support_sunset_year=(config.get("public_support") or {}).get(
                    "sunset_year"
                ),
                delta_usd_per_mwh=(config.get("wtp") or {}).get("uplift_usd_per_mwh"),
            )
        if (
            summary.get("status") not in ("optimal", "time_limit")
            or summary.get("objective_usd") is None
            or summary.get("failed_year") is not None
            or solver_meta.get("failed_year") is not None
            or summary.get("unresolved") is True
        ):
            row.update(
                analysis_status="unavailable",
                analysis_reason=(
                    "No complete incumbent: status/objective/failed-year/unresolved check"
                ),
            )
            return row, [], detail
        _number(summary["objective_usd"], "objective_usd")
        if config is None:
            raise ValueError("Whole-plan claim is missing config.yaml")
        if config.get("lens") != summary.get("lens"):
            raise ValueError("config and summary lens disagree")
        if "sunset_year" not in summary:
            raise ValueError(
                "Missing saved support sunset: cannot reconstruct the order-only criterion"
            )
        horizon, criterion = config["horizon"], config["criterion"]
        first = _integer(horizon["first_order_year"], "first order year")
        last = _integer(horizon["last_order_year"], "last order year")
        modules = _integer(config["plant"]["modules_per_plant"], "modules per plant")
        length = _integer(criterion["consecutive_years"], "consecutive years")
        line = _number(criterion["line_modules_per_year"], "line modules per year")
        if first > last or modules <= 0 or length <= 0 or line <= 0:
            raise ValueError("Invalid horizon, plant size, or commercialization criterion")
        sunset = (
            None
            if summary["sunset_year"] is None
            else _integer(summary["sunset_year"], "support sunset")
        )
        if sunset is not None and not first <= sunset <= last:
            raise ValueError("Saved summary sunset must be within the order horizon or null")
        years = list(range(first, last + 1))
        plants = _table(run / "plants.csv", ("region", "mode", "year", "n_plants"), detail)
        cohorts = _table(run / "cohorts.csv", ("year", "npv_pv_usd"), detail)
        counts, npvs, keys = dict.fromkeys(years, 0), {}, set()
        for plant in plants:
            year = _integer(plant["year"], "plant order year")
            count = _integer(plant["n_plants"], "n_plants")
            key = (plant["region"], plant["mode"], year)
            if (
                year not in counts
                or count < 0
                or not plant["region"]
                or not plant["mode"]
                or key in keys
            ):
                raise ValueError("Invalid or duplicate plant row, or order outside the horizon")
            if plant["mode"] != "grid" and not plant["mode"].startswith("colo:"):
                raise ValueError("Unrecognized plant delivery mode")
            keys.add(key)
            counts[year] += count
        for cohort in cohorts:
            year = _integer(cohort["year"], "cohort year")
            if year in npvs:
                raise ValueError("Duplicate cohort year")
            npvs[year] = _number(cohort["npv_pv_usd"], "cohort NPV")
        if set(npvs) != set(years):
            raise ValueError("cohorts.csv must cover every configured order year exactly once")
        if any(counts[y] == 0 and abs(npvs[y]) > NPV_TOLERANCE_USD for y in years):
            raise ValueError(
                "A year with no ordered plants cannot have material nonzero cohort NPV"
            )
        total = _number(summary.get("total_modules"), "summary total_modules")
        if abs(total - sum(counts.values()) * modules) > 1e-6:
            raise ValueError("Plant modules disagree with summary total_modules")
        deficit = summary.get("peak_deficit_usd")
        if deficit is not None:
            deficit = _number(deficit, "peak_deficit_usd")
            if deficit > 0:
                raise ValueError("peak_deficit_usd must be nonpositive")
        annual = []
        order_run = joint_run = order_best = joint_best = 0
        order_first = joint_first = None
        for year in years:
            after = sunset is None or year > sunset
            line_met = counts[year] * modules >= line - ORDER_TOLERANCE_MODULES
            viable = npvs[year] >= -NPV_TOLERANCE_USD - NPV_COMPARISON_EPSILON_USD
            order_run = order_run + 1 if after and line_met else 0
            joint_run = joint_run + 1 if after and line_met and viable else 0
            order_best, joint_best = max(order_best, order_run), max(joint_best, joint_run)
            if order_first is None and order_run >= length:
                order_first = year - length + 1
            if joint_first is None and joint_run >= length:
                joint_first = year - length + 1
            annual.append(
                dict(
                    run_dir=str(run),
                    run_relative_path=None,
                    year=year,
                    ordered_plants=counts[year],
                    ordered_modules=counts[year] * modules,
                    cohort_npv_pv_usd=npvs[year],
                    after_support_sunset=after,
                    order_line_met=line_met,
                    cohort_viable_with_tolerance=viable,
                    joint_year_pass=after and line_met and viable,
                    order_run_years=order_run,
                    joint_run_years=joint_run,
                    order_window_ending_here=order_run >= length,
                    joint_window_ending_here=joint_run >= length,
                )
            )
        row.update(
            analysis_status="available",
            analysis_reason=None,
            whole_plan=True,
            plan_optimality_proven=summary["status"] == "optimal",
            first_order_year=first,
            last_order_year=last,
            pv_base_year=horizon.get("base_year"),
            line_modules_per_year=line,
            consecutive_years=length,
            criterion_passed_recomputed=order_first is not None,
            first_window_start_recomputed=order_first,
            longest_run_years_recomputed=order_best,
            joint_criterion_passed=joint_first is not None,
            joint_first_window_start=joint_first,
            joint_longest_run_years=joint_best,
            peak_funding_need_usd=None if deficit is None else max(0.0, -deficit),
            funding_before_l3_flexible_support_payments=(
                summary.get("lens") == "public_min_support"
            )
            if deficit is not None
            else None,
        )
        checks = []
        for name in ("criterion_passed", "first_window_start", "longest_run_years"):
            match = summary[name] == row[name + "_recomputed"] if name in summary else None
            row[name + "_matches"] = match
            checks.append(match)
        row["original_order_criterion_consistent"] = all(checks) if None not in checks else None
        post = [r for r in annual if r["after_support_sunset"]]
        row.update(
            post_sunset_observed_years=len(post),
            post_sunset_ordered_modules=sum(r["ordered_modules"] for r in post),
            post_sunset_min_cohort_npv_usd=min(
                (r["cohort_npv_pv_usd"] for r in post), default=None
            ),
            post_sunset_negative_cohort_years=sum(
                not r["cohort_viable_with_tolerance"] for r in post
            ),
            post_sunset_cohort_shortfall_usd=sum(max(0.0, -r["cohort_npv_pv_usd"]) for r in post),
            post_sunset_all_cohorts_viable=all(r["cohort_viable_with_tolerance"] for r in post)
            if post
            else None,
        )
        end = joint_first + length - 1 if joint_first is not None else None
        for record in annual:
            record["in_first_joint_window"] = (
                joint_first <= record["year"] <= end if joint_first is not None else False
            )
            record["after_first_joint_window"] = record["year"] > end if end is not None else False
        if end is not None:
            window = [r for r in annual if r["in_first_joint_window"]]
            remaining = [r for r in annual if r["after_first_joint_window"]]
            failures = [r for r in remaining if not r["joint_year_pass"]]
            row.update(
                joint_first_window_end=end,
                joint_first_window_min_modules=min(r["ordered_modules"] for r in window),
                joint_first_window_min_cohort_npv_usd=min(r["cohort_npv_pv_usd"] for r in window),
                joint_first_window_sum_cohort_npv_usd=sum(r["cohort_npv_pv_usd"] for r in window),
                observation_years_after_first_joint_window=len(remaining),
                joint_failure_years_after_first_window=len(failures),
                joint_first_failure_after_first_window=failures[0]["year"] if failures else None,
                joint_continues_through_order_horizon=not failures if remaining else None,
                remaining_observation_has_another_full_window=len(remaining) >= length,
            )
        return row, annual, detail
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
        # No partly calculated annual output or derived claims survive an invalid run.
        row.update(dict.fromkeys(DERIVED_FIELDS))
        row.update(
            analysis_status="invalid_input",
            analysis_reason=f"{type(exc).__name__}: {exc}",
            whole_plan=False,
            plan_optimality_proven=None,
        )
        return row, [], detail


def _write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_tree(results_root, out_dir):
    root, out = Path(results_root).resolve(), Path(out_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Results root is not a directory: {root}")
    summaries = sorted(root.rglob("summary.json"))
    if not summaries:
        raise ValueError(f"No summary.json files found under {root}")
    if any((out / name).exists() for name in OUTPUT_NAMES):
        raise FileExistsError(
            "Refusing to overwrite existing postprocessing outputs; use a new --out-dir"
        )
    if any(path.parent == out for path in summaries):
        raise ValueError("Use a separate analysis directory, not an original single-run directory")
    rows, annual, details = [], [], []
    for path in summaries:
        row, yearly, detail = analyze_run(path.parent)
        relative = str(path.parent.relative_to(root))
        row["run_relative_path"] = relative
        for record in yearly:
            record["run_relative_path"] = relative
        detail["run_relative_path"] = relative
        rows.append(row)
        annual.extend(yearly)
        details.append(detail)
    counts = {
        status: sum(r["analysis_status"] == status for r in rows)
        for status in ("available", "unavailable", "invalid_input", "not_run_summary")
    }
    metadata = dict(
        schema_version=1,
        created_utc=datetime.now(timezone.utc).isoformat(),
        results_root=str(root),
        output_directory=str(out),
        scanned_summaries=len(rows),
        analysis_counts=counts,
        annual_rows=len(annual),
        criterion_disagreements=sum(
            r["original_order_criterion_consistent"] is False for r in rows
        ),
        tolerance=dict(cohort_npv_usd=NPV_TOLERANCE_USD,
                       cohort_npv_comparison_epsilon_usd=NPV_COMPARISON_EPSILON_USD,
                       ordered_modules=ORDER_TOLERANCE_MODULES),
        interpretation=INTERPRETATION,
        sources=details,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / OUTPUT_NAMES[0], rows, list(_record(root)))
    _write_csv(out / OUTPUT_NAMES[1], annual, ANNUAL_FIELDS)
    with (out / OUTPUT_NAMES[2]).open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        meta = analyze_tree(args.results_root, args.out_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "output_directory",
                    "scanned_summaries",
                    "analysis_counts",
                    "criterion_disagreements",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

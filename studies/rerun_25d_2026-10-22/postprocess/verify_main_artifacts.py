"""Independently check source probe verdicts and exported plan totals of the main batch; never solve.

Checks that follow from the verdict definitions (frontier.py) stay assertions; outcomes a batch need not contain
(undecided probes, market entries with open earlier years, frontiers without a threshold plan, incomplete plans) are
counted and listed instead.

Usage: python verify_main_artifacts.py [--base LAYOUT] [--out DIR]   (writes DIR/validation.json)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import ANALYSIS, EXPECTED_RUNS, VIEWS  # noqa: E402

DEPLOY_EPS = 2.0e7
# Design of the main grid: frontier runs, ordinary runs, frontiers with report_plan (frontier_policy + frontier_manufacturing).
DESIGN = dict(frontiers=194, ordinary=98, report_plan=40)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def finite(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(main: Path) -> dict:
    meta = json.loads((main / "experiments_meta.json").read_text())
    assert meta["status"] == "done" and meta["execution_identity_unchanged"] is True
    plans = read_csv(main / "plan.csv")
    summaries = {r["run_id"]: r for r in read_csv(main / "summary.csv")}
    assert len(plans) == EXPECTED_RUNS["main"]
    probes = Counter()
    ledger_differences, undecided, market_open, incomplete = [], [], [], []
    checked_paths = [main / "plan.csv", main / "summary.csv", main / "experiments_meta.json"]
    n_frontiers = n_ordinary = n_report_plan = n_threshold = 0
    for plan in plans:
        directory = main / plan["run_id"]
        config = json.loads(plan["resolved_config"])
        frontier = json.loads(plan["frontier"]) if plan["frontier"] else None
        if frontier:
            n_frontiers += 1
            assert frontier["target"] == "deploy"
            path = directory / "probes.csv"
            checked_paths.append(path)
            for probe in read_csv(path):
                assert probe["met"] in {"True", "False", ""}
                status = probe["status"]
                if probe["met"] == "":
                    undecided.append({"run_id": plan["run_id"], "uplift": finite(probe["uplift"]), "status": status,
                                      "time_limit_hit": probe["time_limit_hit"] == "True"})
                    probes[(plan["lens"], "None", status)] += 1
                    continue
                met = probe["met"] == "True"
                quantity = finite(probe["modules"])
                npv = finite(probe["npv_usd"])
                bound = finite(probe["bound_usd"])
                if plan["lens"] == "platform":
                    if met:
                        assert quantity is not None and quantity > 0
                        assert npv is not None and npv > DEPLOY_EPS
                    else:
                        assert status in {"cutoff", "optimal", "infeasible"} or (
                            bound is not None and bound <= DEPLOY_EPS
                        )
                        assert npv is None or npv <= DEPLOY_EPS
                else:
                    assert plan["lens"] == "market"
                    if met:
                        assert quantity is not None and quantity > 0
                        assert finite(probe["entry_year"]) is not None
                        if status != "optimal" or probe["undecided_years"] != "" or probe["entry_year_proven"] != "True":
                            market_open.append({"run_id": plan["run_id"], "uplift": finite(probe["uplift"]),
                                                "status": status, "undecided_years": probe["undecided_years"],
                                                "entry_year_proven": probe["entry_year_proven"] == "True"})
                    else:
                        assert status == "optimal"
                        assert probe["undecided_years"] == ""
                        assert quantity == 0 and npv == 0
                        assert finite(probe["entry_year"]) is None
                # A settled probe never reports the time limit (time_limit_hit means it stayed undecided).
                assert probe["time_limit_hit"] == "False"
                probes[(plan["lens"], str(met), status)] += 1
            if not frontier.get("report_plan"):
                continue
            n_report_plan += 1
            directory /= "threshold_plan"
            if finite(summaries[plan["run_id"]].get("required_uplift_usd_per_mwh")) is None:
                incomplete.append({"run_id": plan["run_id"], "threshold_plan": True, "reason": "no_finite_threshold"})
                continue
            n_threshold += 1
        else:
            n_ordinary += 1
        summary_path, plants_path = directory / "summary.json", directory / "plants.csv"
        if not summary_path.exists():
            incomplete.append({"run_id": plan["run_id"], "threshold_plan": bool(frontier), "reason": "missing_summary"})
            continue
        summary = json.loads(summary_path.read_text())
        checked_paths.append(summary_path)
        objective = finite(summary.get("objective_usd"))
        if summary["status"] not in {"optimal", "time_limit"} or summary.get("unresolved") is not False or objective is None:
            incomplete.append({"run_id": plan["run_id"], "threshold_plan": bool(frontier), "reason": "no_complete_plan",
                               "status": summary["status"], "unresolved": summary.get("unresolved"),
                               "evidence": str(summary_path.resolve())})
            continue
        checked_paths.append(plants_path)
        exported_plants = sum(float(row["n_plants"]) for row in read_csv(plants_path))
        exported_modules = exported_plants * config["plant"]["modules_per_plant"]
        assert math.isclose(exported_modules, summary["total_modules"], abs_tol=1e-7)
        ledger = finite(summary["ledger_npv_usd"])
        assert ledger is not None
        difference = objective - ledger
        if abs(difference) > 0.01:
            ledger_differences.append({
                "run_id": plan["run_id"], "threshold_plan": bool(frontier),
                "objective_usd": objective, "ledger_npv_usd": ledger,
                "objective_minus_ledger_usd": difference,
                "relative_to_objective": abs(difference) / max(1.0, abs(objective)),
                "evidence": str(summary_path.resolve())})
    assert (n_frontiers, n_ordinary, n_report_plan) == (DESIGN["frontiers"], DESIGN["ordinary"], DESIGN["report_plan"])
    n_complete = n_ordinary + n_threshold - sum(1 for r in incomplete if r["reason"] != "no_finite_threshold")
    return {
        "passed": True,
        "checks": {"frontiers": n_frontiers, "ordinary_plans": n_ordinary,
                   "threshold_plans": n_threshold, "probe_verdicts": sum(probes.values()),
                   "source_probe_verdicts_match_frozen_semantics": True,
                   "exported_plants_match_summary_modules": True,
                   "objectives_and_reported_ledger_npv_finite": True,
                   "n_objective_ledger_differences_over_one_cent": len(ledger_differences),
                   "report_plan_frontiers": n_report_plan,
                   "complete_plans_checked": n_complete,
                   "n_undecided_probes": len(undecided),
                   "n_market_entries_with_open_years": len(market_open),
                   "n_incomplete_plans": len(incomplete)},
        "objective_ledger_differences": ledger_differences,
        "undecided_probes": undecided,
        "market_entries_with_open_years": market_open,
        "incomplete_plans": incomplete,
        "probe_counts": [dict(lens=lens, met=met, status=status, n=count)
                         for (lens, met, status), count in sorted(probes.items())],
        "source_sha256": {str(path.resolve()): sha(path) for path in checked_paths},
        "analysis_script_sha256": sha(Path(__file__)),
        "limits": ["Checks saved source evidence; does not independently re-solve feasibility.",
                   "Market negative verdict uses the saved optimal status and absence of undecided years.",
                   "Platform proof is for NPV > USD 20 million, not any positive NPV."]
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=VIEWS, help="batch layout holding main/ (default: the 25d views)")
    ap.add_argument("--out", type=Path, default=ANALYSIS / "main_analysis")
    args = ap.parse_args()
    report = verify(args.base / "main")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["checks"], indent=2))


if __name__ == "__main__":
    main()

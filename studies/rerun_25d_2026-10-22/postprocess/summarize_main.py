"""Read-only analysis of a completed main batch (292 runs); no assembly, solves or source imports.

Reads <base>/main (the 25d view built by make_views.py). Provenance is the batch's own record: status, unchanged
execution identity, plan hash, git commit and dirty state (and, for a view, its source stage's experiments_meta.json);
no frozen code snapshot is required.

Also writes validation.json (verify_main_artifacts.verify) and findings.json. Every number, list and sentence of
findings.json is computed from the batch; the wording that does not depend on the results is fixed.

Usage: python summarize_main.py [--base LAYOUT] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_check  # noqa: E402
from layout import ANALYSIS, EXPECTED_RUNS, MIN_SUPPORT_CASES, VIEWS, at as repo_path  # noqa: E402
from verify_main_artifacts import verify  # noqa: E402

# OAT parameters itemised in findings.json key_oat (a fixed selection, kept for comparability); the ranking of all
# OAT parameters by upper-estimate change is computed alongside.
KEY_OAT = ["finance.wacc", "finance.contract_years", "demand.reference_price_basis", "delivery.grid.haircut",
           "wtp.speed_value_usd_per_mwh", "cost.learning.background_multiplier"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def boolean(value):
    if value is True or value == "True" or value == "true":
        return True
    if value is False or value == "False" or value == "false":
        return False
    return None


def read_csv(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(out, name, rows, columns=None):
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    with (out / name).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def at(mapping, dotted):
    for key in dotted.split("."):
        mapping = mapping[key]
    return mapping


def cap_2050(cfg):
    caps = cfg["manufacturing"]["national_cap_mwe_per_yr"]
    return caps.get("2050", caps.get(2050))


def family(cfg, experiment):
    if experiment not in {
        "frontier_components",
        "frontier_windows",
        "frontier_substitute_timing",
        "frontier_manufacturing",
        "frontier_oat",
        "frontier_oat_learning",
        "frontier_policy",
    }:
        return None
    form = cfg["cost"]["learning"]["form"]
    return "B1" if form == "component" else "B2" if form == "system_lr" else None


def compare(row, base, prefix="vs_baseline"):
    row[prefix + "_run_id"] = base["run_id"]
    hi, blo = row["required_uplift"], base["uplift_below"]
    lo, bhi = row["uplift_below"], base["required_uplift"]
    row[prefix + "_upper_estimate_change"] = (
        hi - bhi if hi is not None and bhi is not None else None
    )
    # At-zero proven thresholds are the singleton {0}; otherwise lower bounds are strict.
    if hi == 0 and row["bracket_proven"]:
        lo = 0.0
    if bhi == 0 and base["bracket_proven"]:
        blo = 0.0
    row[prefix + "_change_lower_bound"] = lo - bhi if lo is not None and bhi is not None else None
    row[prefix + "_change_upper_bound"] = hi - blo if hi is not None and blo is not None else None
    row[prefix + "_both_brackets_proven"] = (
        row["bracket_proven"] is True and base["bracket_proven"] is True
    )


def identity_digest(identity):
    """The checked digest of an execution_identity.json: a stage identity hashes its own content (or is the documented
    published edit of such a record, code_check.identity_ok); a two-stage view identity (make_views.py) hashes its
    stages' identities, each checked in turn."""
    if set(identity) - {"sha256"} == {"stages"}:
        for stage in identity["stages"].values():
            identity_digest(stage)
        assert hashlib.sha256(json.dumps(identity["stages"], sort_keys=True, default=str).encode()).hexdigest() == identity["sha256"]
    else:
        assert code_check.identity_ok(identity)
    return identity["sha256"]


def source_stages(meta, digest):
    """A view's source stages: each finished done with the unchanged identity and plan the view recorded; a single-stage
    view carries that stage's identity. Empty for a batch directory that is its own stage."""
    out, files = {}, []
    for name, rec in (meta.get("source_stages") or {}).items():
        folder = repo_path(rec["path"])
        smeta = json.loads((folder / "experiments_meta.json").read_text())
        assert smeta.get("status") == "done" and smeta.get("execution_identity_unchanged") is True, name
        assert smeta["execution_identity_sha256"] == smeta["execution_identity_end_sha256"] == rec["execution_identity_sha256"], name
        assert sha(folder / "plan.csv") == smeta["plan_sha256"] == rec["plan_sha256"], name
        assert smeta.get("git_commit") == meta.get("git_commit") and smeta.get("git_dirty") == meta.get("git_dirty"), name
        out[name] = dict(path=str(folder), status=smeta["status"], execution_identity_sha256=smeta["execution_identity_sha256"],
                         git_commit=smeta.get("git_commit"), git_dirty=smeta.get("git_dirty"),
                         git_dirty_paths=smeta.get("git_dirty_paths"), n_runs=smeta.get("n_runs"),
                         n_error=smeta.get("n_error"), n_worker_died=smeta.get("n_worker_died"),
                         workers=smeta.get("workers"), wall_s=smeta.get("wall_s"))
        files += [folder / "experiments_meta.json", folder / "execution_identity.json"]
    if len(out) == 1:
        assert next(iter(out.values()))["execution_identity_sha256"] == digest
    return out, files


def num(x):
    """A number in prose: integral values without a decimal point, others exactly (bisection endpoints are binary)."""
    if x is None:
        return "none"
    x = float(x)
    return str(int(x)) if x.is_integer() else repr(x)


def ints(values):
    return [int(v) if isinstance(v, float) and v.is_integer() else v for v in values]


def bracket(r, **extra):
    return dict(run_id=r["run_id"], family=r["family"], lens=r["lens"], policy=r["policy"],
                lower_exclusive=r["uplift_below"], upper_inclusive=r["required_uplift"], evidence=r["evidence"], **extra)


def sequence(values):
    return "→".join(num(v) for v in values)


def flat(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(flat(value, dotted))
        else:
            out[dotted] = value
    return out


def findings(rows, sections, threshold_rows, duplicates, groups, probes, overrides, report, validation, meta):
    """findings.json: fixed sections, every value computed from this batch."""
    by_id = {r["run_id"]: r for r in rows}
    fronts = [r for r in rows if r["frontier"]]
    ordinary = [r for r in rows if not r["frontier"]]
    outcomes = Counter(r["outcome"] for r in rows)
    batch = report["batch"]
    label = (f"frozen {Path(batch['source_snapshot']).name}" if batch.get("source_snapshot")
             else f"commit {(batch.get('git_commit') or 'unknown')[:7]}{' (with uncommitted changes)' if batch.get('git_dirty') else ''}")
    hi = sorted({r["search_hi"] for r in fronts})
    hi_text = "/".join(num(h) for h in hi)
    finite = [r for r in rows if r["outcome"] == "frontier_bracket_proven"]
    widths = sorted({r["required_uplift"] - r["uplift_below"] for r in finite})
    width_text = num(widths[0]) if len(widths) == 1 else f"{num(widths[0])}–{num(widths[-1])}" if widths else "none"
    n_probes, n_undecided = len(probes), sum(1 for p in probes if p["met"] == "")
    complete = [t for t in threshold_rows if t["complete_plan"]]
    counts = dict(
        ordinary=len(ordinary),
        ordinary_zero_modules=sum(r["total_modules"] == 0 for r in ordinary),
        ordinary_positive_modules=sum((r["total_modules"] or 0) > 0 for r in ordinary),
        frontiers=len(fronts),
        frontiers_finite_positive_brackets=outcomes["frontier_bracket_proven"],
        frontiers_at_zero=outcomes["frontier_at_zero_proven"],
        frontiers_proven_above_150=outcomes["frontier_above_search_limit_proven"],
        frontiers_unresolved=outcomes["frontier_unresolved"],
        execution_errors=outcomes["execution_error"],
        proven_infeasible_complete_runs=outcomes["infeasible_proven"],
        threshold_plans=len(threshold_rows),
        threshold_optimal=sum(t["status"] == "optimal" for t in threshold_rows),
        threshold_time_limit_with_complete_incumbent=sum(t["status"] == "time_limit" for t in complete),
        ordinary_zero_unproven=outcomes["zero_incumbent_unproven"],
        ordinary_no_complete_plan=outcomes["no_complete_plan_unresolved"],
        threshold_without_complete_plan=len(threshold_rows) - len(complete),
    )
    notes = [
        f"Of the {n_probes:,} probes of the {len(fronts)} thresholds, "
        + ("all are decided" if n_undecided == 0 else f"{n_undecided} are undecided (met empty in probes.csv)")
        + (", and every verdict agrees with the frozen semantics" if validation["passed"] else "")
        + "; no NaN is read as zero and no unfinished probe as infeasible.",
        "Platform deploy requires a deployment plan with an NPV above 20 million USD; market deploy requires sequential entry "
        "year by year. The two threshold definitions differ, and neither equals the sustained-commercialization L3 threshold.",
        f"The {len(finite)} positive finite thresholds are all (lower, upper] brackets of width {width_text}; upper in the "
        "tables is the proven feasible upper end, not an exact threshold. A threshold at zero is the proven {0}.",
        (f"{counts['frontiers_proven_above_150']} thresholds >{hi_text} are proven not to reach the target at the search limit "
         f"{hi_text}; this does not mean the whole MILP is infeasible."
         if counts["frontiers_proven_above_150"] else f"No threshold exceeds the search limit {hi_text}."),
        "Platform optimal follows the set MIPGap; market optimal means every annual decision finished and cannot be called "
        "coordinated optimal over the whole horizon. An empty aggregate market bound/gap is part of its definition, not gap=0.",
    ]
    if counts["frontiers_unresolved"]:
        notes.append(f"{counts['frontiers_unresolved']} thresholds are not closed (frontier_unresolved) and cannot be read as "
                     "infeasible or as zero deployment: " + ", ".join(r["run_id"] for r in fronts if r["outcome"] == "frontier_unresolved") + ".")
    baselines = {r["family"]: r for r in sections["baselines"]}

    # Components: interventions on the B1 base cell, by upper estimate.
    comp = sections["components"]
    comp_base = [r for r in comp if by_id[r["run_id"]]["oat_key"] is None]
    moves = sorted((r for r in comp if by_id[r["run_id"]]["oat_key"] is not None),
                   key=lambda r: (r["required_uplift"] is None, r["required_uplift"] or 0.0))
    comp_text = (f"{len(comp)} cells: {len(comp_base)} base and {len(comp) - len(comp_base)} interventions. "
                 + "; ".join(f"{r['family']} base upper end {num(r['required_uplift'])}" for r in comp_base)
                 + "; upper ends of the interventions (low to high): "
                 + "; ".join(f"{by_id[r['run_id']]['oat_key'].removeprefix('cost.learning.')}={by_id[r['run_id']]['oat_level']} "
                             f"{num(r['required_uplift'])}" for r in moves)
                 + f". A change of one step ({width_text}) has to be read against the bisection resolution.")

    # Wait windows and lock years (frontier_windows; lock and recontract OAT on the P0 bases).
    win = sections["windows"]
    waits = sorted({r["wtp.window.wait_years"] for r in win})
    win_upper = {f: [next(r["required_uplift"] for r in win if r["family"] == f and r["wtp.window.wait_years"] == w)
                     for w in waits] for f in ("B1", "B2")}
    win_locks = sorted({r["wtp.window.lock_years"] for r in win})
    oat = [r for r in sections["oat"] if r["experiment"] == "frontier_oat"]
    lock_rows = [r for r in oat if r["oat_key"] in (None, "wtp.window.lock_years")]
    locks = sorted({r["wtp.window.lock_years"] for r in lock_rows})
    lock_upper = {f: [next(r["required_uplift"] for r in lock_rows if r["family"] == f and r["wtp.window.lock_years"] == y)
                      for y in locks] for f in ("B1", "B2")}
    open_upper = {r["family"]: r["required_uplift"] for r in oat if r["oat_key"] == "wtp.window.recontract"}

    def largest(keys):
        changes = [abs(r["vs_baseline_upper_estimate_change"]) for r in oat
                   if r["oat_key"] in keys and r["vs_baseline_upper_estimate_change"] is not None]
        return max(changes) if changes else None

    money = ["finance.wacc", "finance.contract_years", "demand.reference_price_basis",
             "wtp.clean_value_usd_per_mwh.clean_buyer", "wtp.speed_value_usd_per_mwh"]

    # Substitute availability (frontier_substitute_timing).
    sub = sections["substitute_timing"]
    years = sorted({r["wtp.cfe.available_year"] for r in sub})
    sub_upper = {(p, f): [next(r["required_uplift"] for r in sub if r["family"] == f and r["policy"] == p
                               and r["wtp.cfe.available_year"] == y) for y in years]
                 for p in ("P0_48e", "P4b_48e_plus_carbon190") for f in ("B1", "B2")}
    sub_text = []
    for (p, f), uppers in sub_upper.items():
        cells = [r for r in sub if r["family"] == f and r["policy"] == p]
        same = len({r["model_fingerprint"] for r in cells}) == 1
        name = p.split("_")[0]
        if same:
            r = cells[0]
            sub_text.append(f"{name} {f}: the three cells share one fingerprint (clean value {num(r['wtp.clean_value_usd_per_mwh.clean_buyer'])}, "
                            f"substitute premium {num(r['wtp.cfe.premium_usd_per_mwh'])}), so this timing parameter does not change the model")
        elif all(u == 0 for u in uppers):
            sub_text.append(f"{name} {f}: all three cells are feasible at zero, which does not show that profit or scale are unaffected")
        else:
            sub_text.append(f"{name} {f}: with the substitute available in {sequence(years)} the upper ends are {sequence(uppers)}")

    # Manufacturing frontiers: growth x national cap.
    man = sections["manufacturing_frontiers"]
    growth = sorted({r["manufacturing.growth"] for r in man})
    factors = sorted({r["national_cap_factor"] for r in man})
    man_grid = {f: [[next(r["required_uplift"] for r in man if r["family"] == f and r["manufacturing.growth"] == g
                          and r["national_cap_factor"] == c) for c in factors] for g in growth] for f in ("B1", "B2")}
    man_b1 = {u for line in man_grid["B1"] for u in line}
    man_b2 = [line[0] if len(set(line)) == 1 else None for line in man_grid["B2"]]
    man_text = []
    for f, grid in man_grid.items():
        flat_cap = all(len(set(line)) == 1 for line in grid)
        cells = ", ".join(f"growth {num(g)}: {'/'.join(num(u) for u in line)}" for g, line in zip(growth, grid))
        man_text.append(f"{f} (national cap x{'/x'.join(num(c) for c in factors)}) upper ends: {cells}; "
                        f"at each growth rate the thresholds of the two national caps are {'equal' if flat_cap else 'different'}")

    # Policy frontiers by family and lens.
    pol = sections["policy_frontiers"]
    pol_text = []
    for f in ("B1", "B2"):
        for lens in ("platform", "market"):
            cells = [r for r in pol if r["family"] == f and r["lens"] == lens]
            if not cells:
                continue
            finite_cells = [r for r in cells if r["required_uplift"] is not None]
            low = min(finite_cells, key=lambda r: r["required_uplift"]) if finite_cells else None
            zero = [r["policy"] for r in cells if r["outcome"] == "frontier_at_zero_proven"]
            above = [r["policy"] for r in cells if r["outcome"] == "frontier_above_search_limit_proven"]
            pol_text.append(f"{f} {lens}: lowest upper end {low['policy'] + ' ' + num(low['required_uplift']) if low else 'none'}; "
                            f"feasible at zero {', '.join(zero) or 'none'}; above the search limit {', '.join(above) or 'none'}")

    # OAT ranking by the largest absolute upper-estimate change over levels and bases.
    ranking = defaultdict(lambda: dict(max_abs_upper_change=0.0, cases=[]))
    for r in oat:
        if r["oat_key"] is None or r["vs_baseline_upper_estimate_change"] is None:
            continue
        item = ranking[r["oat_key"]]
        item["max_abs_upper_change"] = max(item["max_abs_upper_change"], abs(r["vs_baseline_upper_estimate_change"]))
        item["cases"].append(dict(family=r["family"], level=r["oat_level"], upper_change=r["vs_baseline_upper_estimate_change"]))
    ranked = sorted(({"parameter": k, **v} for k, v in ranking.items()), key=lambda x: -x["max_abs_upper_change"])
    no_change = [r["oat_key"] for r in oat if r["oat_key"] is not None and r["vs_baseline_upper_estimate_change"] is None]

    null = sections["null_table"]
    null_pos = [r for r in null if (r["total_modules"] or 0) > 0]
    null_open = [r for r in null if r["total_modules"] is None]
    null_text = (f"The table of {len({r['policy'] for r in null})} policies x {len({r['lens'] for r in null})} lenses at "
                 f"{'/'.join(dict.fromkeys(r['cost.tier'] for r in null))} cost and "
                 f"{'/'.join(dict.fromkeys(r['cost.learning.form'] for r in null))} learning "
                 + ("has zero deployment throughout." if not null_pos and not null_open else
                    f"has {len(null_pos)} deploying cells ({', '.join(r['run_id'] for r in null_pos) or 'none'}) and "
                    f"{len(null_open)} cells without a complete plan."))

    positive = sections["nonzero_fixed_runs"]
    uniform_zero = all(r["wtp.uplift_usd_per_mwh"] == 0 for r in positive)

    def setting(rid):
        items = {k: v for k, v in flat(overrides[rid]).items() if not k.startswith("solver.")}
        return ", ".join(f"{k}={v}" for k, v in items.items())

    pos_text = (("A uniform extra price of zero does not mean there is no value from clean, speed, carbon or retail-price "
                 "references. " if positive and uniform_zero else "")
                + f"{len(positive)} cells: " + "; ".join(f"{r['run_id']} ({r['lens']}; {setting(r['run_id'])})" for r in positive) + ".")

    fixed_same = sum(d.get("fixed_consistency") == "identical_values" for d in duplicates)
    front_same = sum(d.get("frontier_consistency") == "identical_brackets" for d in duplicates)
    conflicts = sum(d.get("frontier_consistency") == "contradictory_bounds"
                    or d.get("fixed_consistency") == "objective_bounds_conflict" for d in duplicates)
    dup_identical = sum(d.get("frontier_consistency", "identical_brackets") == "identical_brackets"
                        and d.get("fixed_consistency", "identical_values") == "identical_values" for d in duplicates)
    dup_text = ("All repeated main results agree. " if dup_identical == len(duplicates)
                else f"{dup_identical} groups agree, {len(duplicates) - dup_identical - conflicts} are compatible but differ, "
                     f"{conflicts} contradict. ")

    limits = [t for t in complete if t["status"] != "optimal"]
    missing = [t for t in threshold_rows if not t["complete_plan"]]
    ledger = validation["objective_ledger_differences"]
    keys = ["run_id", "family", "policy", "required_uplift", "objective_usd", "bound_usd", "mip_gap", "total_modules",
            "total_plants", "evidence"]
    return {
        "scope": f"Only the {len(rows)} main cells of {label}; the {EXPECTED_RUNS['fixed_manufacturing']} fixed-price "
                 f"manufacturing cells, the {len(MIN_SUPPORT_CASES)} L3 minimum-support cells and other diagnostics are not "
                 "included. All price differences are in 2024 USD/MWh.",
        "completion": batch,
        "counts": counts,
        "proof_notes": notes,
        "baselines": [bracket(baselines[f]) for f in ("B1", "B2")],
        "components": dict(n_cases=len(comp), interpretation=comp_text, evidence="components.csv"),
        "wait_windows": dict(
            n_cases=len(win), wait_years=ints(waits), B1_upper=win_upper["B1"], B2_upper=win_upper["B2"],
            interpretation=f"The lock period stays {'/'.join(num(y) for y in win_locks)} years. A longer wait changes both the "
                           f"cycle and the phase of the opening years; with wait {sequence(waits)} years, the B1 upper end is "
                           f"{sequence(win_upper['B1'])} and the B2 upper end {sequence(win_upper['B2'])}. These feasible sets "
                           "are not nested, so they do not form a general monotone relaxation.",
            evidence="windows.csv"),
        "substitute_availability": dict(
            n_cases=len(sub), available_year=ints(years),
            P0_B1_upper=sub_upper[("P0_48e", "B1")], P0_B2_upper=sub_upper[("P0_48e", "B2")],
            P4b_B1_upper=sub_upper[("P4b_48e_plus_carbon190", "B1")], P4b_B2_upper=sub_upper[("P4b_48e_plus_carbon190", "B2")],
            interpretation="; ".join(sub_text) + ".", evidence="substitute_timing.csv"),
        "manufacturing_frontiers": dict(
            n_cases=len(man), growth=ints(growth), national_cap_factor=ints(factors),
            B1_all_upper=next(iter(man_b1)) if len(man_b1) == 1 else None, B2_upper_by_growth=man_b2,
            upper_by_growth_and_cap=man_grid,
            interpretation="; ".join(man_text) + ". This is entry-threshold evidence only and does not show that the "
                           "manufacturing constraint leaves the fixed-price scale unaffected; the "
                           f"{EXPECTED_RUNS['fixed_manufacturing']} fixed-price cells are summarized separately.",
            evidence="manufacturing_frontiers.csv"),
        "locks": dict(
            lock_years=ints(locks), B1_upper=lock_upper["B1"], B2_upper=lock_upper["B2"], open_upper=open_upper,
            interpretation=f"The largest change of the upper end caused by the lock period is {num(largest(['wtp.window.lock_years']))}; "
                           f"that of the main finance and value parameters ({', '.join(money)}) is {num(largest(money))}. "
                           "Identical brackets only mean the present resolution does not separate them. The lock period is "
                           "not the revenue period finance.contract_years.",
            evidence="oat.csv"),
        "key_oat": dict(
            interpretation="The five largest by change of the upper end are "
                           + ", ".join(f"{x['parameter']} ({num(x['max_abs_upper_change'])})" for x in ranked[:5])
                           + (f"; OAT items without an upper end (not closed or above the search limit): {', '.join(no_change)}" if no_change else "")
                           + ". The numbers below are one-factor changes on their own P0 base and cannot be added; the "
                             "parameters itemised are a fixed selection kept for comparability.",
            evidence="oat.csv",
            cases=[bracket(r, parameter=r["oat_key"], level=r["oat_level"]) for r in oat if r["oat_key"] in KEY_OAT],
            ranking=ranked),
        "policy": dict(
            interpretation="; ".join(pol_text) + ". The scale at a policy threshold should not be compared across policies "
                           "as the net effect of policy at one price, because each cell has a different extra price.",
            evidence="policy_frontiers.csv", cases=[bracket(r) for r in pol]),
        "null_table": dict(n_cases=len(null), n_positive_deployment=len(null_pos), interpretation=null_text,
                           evidence="null_table.csv"),
        "ordinary_positive_deployment": dict(
            n_cases=len(positive), all_uniform_uplift_zero=uniform_zero, interpretation=pos_text,
            evidence="nonzero_fixed_runs.csv",
            cases=[{k: r[k] for k in ("run_id", "lens", "policy", "cost.tier", "total_modules", "total_plants",
                                      "objective_usd", "mip_gap", "evidence")} for r in positive]),
        "duplicate_consistency": dict(
            n_groups=len(duplicates), n_member_runs=sum(d["n_runs"] for d in duplicates),
            n_extra_repeated_runs=sum(d["n_runs"] for d in duplicates) - len(duplicates),
            n_distinct_fingerprints=len(groups),
            fixed_groups_identical=fixed_same,
            frontier_groups_identical_brackets=front_same,
            contradictions=conflicts,
            interpretation=dup_text + "Repeated models need not have identical deployment shapes when there are several optimal solutions.",
            evidence="duplicate_models.csv"),
        "threshold_plan_limits": dict(
            interpretation=f"The following {len(limits)} cells have a complete feasible incumbent and a valid threshold proof; "
                           "their scale and NPV did not reach the set optimality gap."
                           + (f" {len(missing)} more cells have no complete plan at the threshold: " + ", ".join(f"{t['run_id']} ({t['artifact_state']})"
                                                                                                        for t in missing) + "." if missing else ""),
            evidence="threshold_plans.csv",
            cases=[{k: t[k] for k in keys} for t in limits],
            incomplete_cases=[{k: t.get(k) for k in ("run_id", "family", "policy", "required_uplift", "status",
                                                     "artifact_state", "evidence")} for t in missing]),
        "ledger_audit": dict(
            n_differences_above_one_cent=len(ledger),
            max_absolute_usd=max((abs(x["objective_minus_ledger_usd"]) for x in ledger), default=None),
            max_relative=max((x["relative_to_objective"] for x in ledger), default=None),
            interpretation=f"The quantities of all {validation['checks']['complete_plans_checked']} complete plans agree. The "
                           f"{len(ledger)} cells whose objective and ledger differ by more than 1 cent are all listed; the two are "
                           "not reported as identical.",
            evidence="validation.json"),
        "source_evidence": report["sources"],
        "analysis_evidence": ["overview.json", "validation.json", "runs.csv", "probes.csv", "threshold_plans.csv",
                              "duplicate_models.csv", "summarize_main.py", "verify_main_artifacts.py"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=VIEWS, help="batch layout holding main/ (default: the 25d views)")
    ap.add_argument("--out", type=Path, default=ANALYSIS / "main_analysis")
    args = ap.parse_args()
    MAIN, OUT = args.base / "main", args.out
    meta_path = MAIN / "experiments_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"WAIT: {meta_path} missing; build the views first (make_views.py)")
    meta = json.loads(meta_path.read_text())
    if meta.get("status") != "done" or meta.get("execution_identity_unchanged") is not True:
        raise SystemExit(f"WAIT: status={meta.get('status')}; complete unchanged batch required")
    assert meta["execution_identity_end_sha256"] == meta["execution_identity_sha256"]
    assert sha(MAIN / "plan.csv") == meta["plan_sha256"]
    identity = json.loads((MAIN / "execution_identity.json").read_text())
    identity_digest_ = identity_digest(identity)
    assert identity_digest_ == meta["execution_identity_sha256"]
    stages, stage_files = source_stages(meta, identity_digest_)
    plans, summaries = read_csv(MAIN / "plan.csv"), read_csv(MAIN / "summary.csv")
    assert len(plans) == len(summaries) == meta["n_runs"] == meta["n_done"] == EXPECTED_RUNS["main"]
    assert len({r["run_id"] for r in plans}) == len(plans)
    assert len({r["run_id"] for r in summaries}) == len(summaries)
    by_id = {r["run_id"]: r for r in summaries}
    assert set(by_id) == {r["run_id"] for r in plans}
    # national_cap_factor: the 2050 national cap over that of the frontier_oat base cells (12000 MWe/yr in 25d).
    base_caps = {cap_2050(json.loads(p["resolved_config"])) for p in plans if p["experiment"] == "frontier_oat" and not p["oat_key"]}
    assert len(base_caps) == 1
    base_cap = base_caps.pop()
    rows, probes, threshold_rows, anomalies, overrides = [], [], [], [], {}
    numeric_results = [
        "objective_usd",
        "bound_usd",
        "mip_gap",
        "total_modules",
        "total_plants",
        "first_order_year",
        "ordered_gwe_2050",
        "inservice_gwe_2050",
        "wall_s",
        "n_probes",
        "n_undecided",
        "threshold_total_modules",
        "threshold_objective_usd",
    ]
    cfg_keys = [
        "cost.tier",
        "cost.learning.form",
        "cost.learning.case",
        "cost.learning.system_lr.learning_rate",
        "cost.learning.system_lr.floor_share",
        "cost.learning.factory_lr_multiplier",
        "cost.learning.onsite_lr_multiplier",
        "cost.learning.onsite_transfer",
        "cost.learning.indirect_learning_rate",
        "cost.learning.noak_premium_learning_rate",
        "cost.learning.contingency_follows_learning",
        "cost.learning.background_multiplier",
        "wtp.window.recontract",
        "wtp.window.lock_years",
        "wtp.window.wait_years",
        "wtp.cfe.enabled",
        "wtp.cfe.available_year",
        "wtp.cfe.premium_usd_per_mwh",
        "wtp.uplift_usd_per_mwh",
        "wtp.speed_value_usd_per_mwh",
        "wtp.clean_value_usd_per_mwh.clean_buyer",
        "finance.wacc",
        "finance.contract_years",
        "finance.max_merchant_share",
        "demand.reference_price_basis",
        "demand.eligibility",
        "demand.unknown_ba",
        "demand.unannounced_share",
        "demand.existing_turnover_per_year",
        "plant.min_fill",
        "siting.earliest_order_year_shift",
        "manufacturing.growth",
        "manufacturing.modules_per_year_first",
        "solver.time_limit_s",
    ]
    for plan in plans:
        rid = plan["run_id"]
        summary = by_id[rid]
        cfg = json.loads(plan["resolved_config"])
        front = json.loads(plan["frontier"]) if plan["frontier"] else None
        overrides[rid] = json.loads(plan["overrides"])
        assert summary["experiment"] == plan["experiment"] and summary["lens"] == plan["lens"]
        row = dict(
            run_id=rid,
            experiment=plan["experiment"],
            lens=plan["lens"],
            family=family(cfg, plan["experiment"]),
            policy=cfg["policy"]["case"],
            status=summary["status"],
            frontier=bool(front),
            oat_key=plan["oat_key"] or None,
            oat_level=plan["oat_level"] or None,
            required_uplift=number(summary.get("required_uplift_usd_per_mwh")),
            uplift_below=number(summary.get("uplift_below_usd_per_mwh")),
            bracket_proven=boolean(summary.get("bracket_proven")),
            undecided_at=number(summary.get("undecided_at")),
            time_limit_hit=boolean(summary.get("time_limit_hit")),
            unresolved=boolean(summary.get("unresolved")),
            model_fingerprint=summary.get("model_fingerprint") or None,
            threshold_status=summary.get("threshold_status") or None,
            error=summary.get("error") or None,
            evidence=str((MAIN / rid / ("probes.csv" if front else "summary.json")).resolve()),
        )
        for key in cfg_keys:
            row[key] = at(cfg, key)
        row["component_rates"] = json.dumps(
            cfg["cost"]["learning"]["component_rates"], sort_keys=True
        )
        row["manufacturing.national_cap_mwe_per_yr"] = json.dumps(
            cfg["manufacturing"]["national_cap_mwe_per_yr"], sort_keys=True
        )
        row["national_cap_factor"] = cap_2050(cfg) / base_cap
        for key in numeric_results:
            row[key] = number(summary.get(key))
        row["total_plants"] = (
            row["total_modules"] / cfg["plant"]["modules_per_plant"]
            if row["total_modules"] is not None
            else None
        )
        if row["status"] == "error":
            row["outcome"] = "execution_error"
        elif front:
            row["search_hi"] = float(front.get("hi", 150))
            row["search_tol"] = float(front.get("tol", 2))
            if row["bracket_proven"] is True and row["required_uplift"] is not None:
                row["outcome"] = (
                    "frontier_at_zero_proven"
                    if row["required_uplift"] == 0
                    else "frontier_bracket_proven"
                )
            elif row["bracket_proven"] is True and row["uplift_below"] == row["search_hi"]:
                row["outcome"] = "frontier_above_search_limit_proven"
            else:
                row["outcome"] = "frontier_unresolved"
            ppath = MAIN / rid / "probes.csv"
            pdata = read_csv(ppath)
            assert len(pdata) == row["n_probes"]
            positive = [number(p["uplift"]) for p in pdata if boolean(p["met"]) is True]
            negative = [number(p["uplift"]) for p in pdata if boolean(p["met"]) is False]
            unknown = [number(p["uplift"]) for p in pdata if boolean(p["met"]) is None]
            row["observed_success_upper"] = min(positive) if positive else None
            row["observed_failure_lower"] = max(negative) if negative else None
            assert len(unknown) == row["n_undecided"]
            if row["required_uplift"] is not None:
                assert row["required_uplift"] == row["observed_success_upper"]
            if row["uplift_below"] is not None:
                assert row["uplift_below"] == row["observed_failure_lower"]
            if positive and negative and max(negative) >= min(positive):
                anomalies.append({"run_id": rid, "type": "contradictory_probe_bounds"})
            probes.extend(dict(run_id=rid, experiment=plan["experiment"], **p) for p in pdata)
            if front.get("report_plan"):
                tpath = MAIN / rid / "threshold_plan" / "summary.json"
                trow = dict(
                    run_id=rid,
                    family=row["family"],
                    lens=row["lens"],
                    policy=row["policy"],
                    required_uplift=row["required_uplift"],
                    bracket_proven=row["bracket_proven"],
                    status=row["threshold_status"],
                    reported_status=row["threshold_status"],
                    error=summary.get("threshold_error") or None,
                    evidence=str(tpath.resolve()),
                )
                if tpath.exists():
                    ts = json.loads(tpath.read_text())
                    for key in (
                        "status",
                        "unresolved",
                        "objective_usd",
                        "bound_usd",
                        "mip_gap",
                        "total_modules",
                        "total_plants",
                        "first_order_year",
                        "main_criterion_passed",
                        "time_limit_hit",
                    ):
                        trow[key] = ts.get(key)
                    if trow["status"] != row["threshold_status"]:
                        anomalies.append(
                            {
                                "run_id": rid,
                                "type": "threshold_status_artifact_mismatch",
                                "reported_status": row["threshold_status"],
                                "artifact_status": trow["status"],
                            }
                        )
                    trow["total_plants"] = (
                        trow["total_modules"] / cfg["plant"]["modules_per_plant"]
                        if trow["total_modules"] is not None
                        else None
                    )
                    trow["artifact_state"] = "written"
                    trow["complete_plan"] = (
                        trow["status"] in {"optimal", "time_limit"}
                        and trow["unresolved"] is not True
                        and number(trow["objective_usd"]) is not None
                        and trow["total_modules"] is not None
                    )
                else:
                    trow["complete_plan"] = False
                    trow["artifact_state"] = (
                        "not_run_no_finite_threshold"
                        if row["required_uplift"] is None
                        else "reported_error"
                        if row["threshold_status"] == "error"
                        else "missing"
                    )
                    if trow["artifact_state"] == "missing":
                        anomalies.append({"run_id": rid, "type": "missing_threshold_artifact"})
                threshold_rows.append(trow)
        elif row["status"] == "infeasible":
            row["outcome"] = "infeasible_proven"
        elif row["unresolved"] or row["total_modules"] is None:
            row["outcome"] = "no_complete_plan_unresolved"
        elif row["total_modules"] > 0:
            row["outcome"] = (
                "deployment_optimal" if row["status"] == "optimal" else "deployment_incumbent"
            )
        else:
            row["outcome"] = (
                "zero_deployment_optimal"
                if row["status"] == "optimal"
                else "zero_incumbent_unproven"
            )
        rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        if row["model_fingerprint"]:
            groups[row["model_fingerprint"]].append(row)
    duplicates = []
    for fingerprint, group in groups.items():
        if len(group) < 2:
            continue
        front = [r for r in group if r["frontier"]]
        fixed = [r for r in group if not r["frontier"]]
        item = dict(
            model_fingerprint=fingerprint,
            n_runs=len(group),
            run_ids=";".join(r["run_id"] for r in group),
            experiments=";".join(sorted({r["experiment"] for r in group})),
            any_time_limit=any(r["time_limit_hit"] is True for r in group),
        )
        if front:
            lowers = [
                r["observed_failure_lower"]
                for r in front
                if r.get("observed_failure_lower") is not None
            ]
            uppers = [
                r["observed_success_upper"]
                for r in front
                if r.get("observed_success_upper") is not None
            ]
            lo, hi = max(lowers) if lowers else None, min(uppers) if uppers else None
            item.update(frontier_failure_lower=lo, frontier_success_upper=hi)
            brackets = {
                (r["uplift_below"], r["required_uplift"], r["bracket_proven"]) for r in front
            }
            item["frontier_consistency"] = (
                "contradictory_bounds"
                if lo is not None and hi is not None and lo >= hi
                else "identical_brackets"
                if len(brackets) == 1
                else "compatible_different_brackets"
            )
            if item["frontier_consistency"] == "contradictory_bounds":
                anomalies.append(
                    {"model_fingerprint": fingerprint, "type": "duplicate_frontier_bounds_conflict"}
                )
        if fixed:
            objectives = [r["objective_usd"] for r in fixed if r["objective_usd"] is not None]
            modules = {r["total_modules"] for r in fixed if r["total_modules"] is not None}
            bounds = [
                r["bound_usd"] if r["bound_usd"] is not None else r["objective_usd"]
                for r in fixed
                if r["bound_usd"] is not None or r["status"] == "optimal"
            ]
            item.update(
                fixed_objective_min=min(objectives) if objectives else None,
                fixed_objective_max=max(objectives) if objectives else None,
                fixed_modules_distinct=json.dumps(sorted(modules)),
                fixed_best_lower=max(objectives) if objectives else None,
                fixed_best_upper=min(bounds) if bounds else None,
            )
            conflict = bool(
                objectives
                and bounds
                and max(objectives) > min(bounds) + max(1.0, abs(max(objectives)) * 1e-6)
            )
            item["fixed_consistency"] = (
                "objective_bounds_conflict"
                if conflict
                else "identical_values"
                if len(set(objectives)) <= 1 and len(modules) <= 1
                else "compatible_objectives_plan_may_differ"
            )
            if conflict:
                anomalies.append(
                    {
                        "model_fingerprint": fingerprint,
                        "type": "duplicate_fixed_objective_bounds_conflict",
                    }
                )
        duplicates.append(item)
    baselines = [
        r.copy() for r in rows if r["experiment"] == "frontier_oat" and r["oat_key"] is None
    ]
    assert {r["family"] for r in baselines} == {"B1", "B2"} and len(baselines) == 2
    sections = {}
    experiments = {
        "components": "frontier_components",
        "windows": "frontier_windows",
        "substitute_timing": "frontier_substitute_timing",
        "manufacturing_frontiers": "frontier_manufacturing",
        "policy_frontiers": "frontier_policy",
    }
    for label, experiment in experiments.items():
        section = [r.copy() for r in rows if r["experiment"] == experiment]
        for r in section:
            if label == "substitute_timing":
                base = next(
                    x
                    for x in section
                    if x["family"] == r["family"]
                    and x["policy"] == r["policy"]
                    and x["wtp.cfe.available_year"] == 2034
                )
            elif label == "policy_frontiers":
                base = next(
                    x
                    for x in section
                    if x["family"] == r["family"]
                    and x["lens"] == r["lens"]
                    and x["policy"] == "P0_48e"
                )
            else:
                base = next(x for x in baselines if x["family"] == r["family"])
            compare(r, base)
        sections[label] = section
    sections["oat"] = [
        r.copy() for r in rows if r["experiment"] in ("frontier_oat", "frontier_oat_learning")
    ]
    for r in sections["oat"]:
        compare(r, next(x for x in baselines if x["family"] == r["family"]))
    sections["null_table"] = [r.copy() for r in rows if r["experiment"] == "null_table"]
    sections["nonzero_fixed_runs"] = [
        r.copy()
        for r in rows
        if not r["frontier"] and r["total_modules"] is not None and r["total_modules"] > 0
    ]
    sections["baselines"] = baselines
    validation = verify(MAIN)
    # No outputs are published until all reading and consistency checks have completed.
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT, "runs.csv", rows)
    write_csv(OUT, "probes.csv", probes)
    write_csv(OUT, "threshold_plans.csv", threshold_rows)
    write_csv(OUT, "duplicate_models.csv", duplicates)
    common = [
        "run_id",
        "family",
        "lens",
        "policy",
        "outcome",
        "status",
        "required_uplift",
        "uplift_below",
        "bracket_proven",
        "undecided_at",
        "n_undecided",
        "time_limit_hit",
        "cost.tier",
        "cost.learning.form",
        "vs_baseline_run_id",
        "vs_baseline_upper_estimate_change",
        "vs_baseline_change_lower_bound",
        "vs_baseline_change_upper_bound",
        "vs_baseline_both_brackets_proven",
        "model_fingerprint",
        "evidence",
    ]
    extra = {
        "components": [
            "component_rates",
            "cost.learning.factory_lr_multiplier",
            "cost.learning.onsite_lr_multiplier",
            "cost.learning.indirect_learning_rate",
            "cost.learning.noak_premium_learning_rate",
            "cost.learning.contingency_follows_learning",
        ],
        "windows": ["wtp.window.wait_years", "wtp.window.lock_years", "wtp.window.recontract"],
        "substitute_timing": ["wtp.cfe.available_year", "wtp.cfe.premium_usd_per_mwh"],
        "manufacturing_frontiers": [
            "manufacturing.growth",
            "national_cap_factor",
            "manufacturing.national_cap_mwe_per_yr",
        ],
        "policy_frontiers": [
            "threshold_status",
            "threshold_total_modules",
            "threshold_objective_usd",
        ],
        "oat": ["oat_key", "oat_level"],
        "baselines": [],
        "null_table": [
            "total_modules",
            "total_plants",
            "objective_usd",
            "bound_usd",
            "mip_gap",
            "first_order_year",
            "ordered_gwe_2050",
            "inservice_gwe_2050",
            "wtp.uplift_usd_per_mwh",
        ],
        "nonzero_fixed_runs": [
            "experiment",
            "total_modules",
            "total_plants",
            "objective_usd",
            "bound_usd",
            "mip_gap",
            "first_order_year",
            "ordered_gwe_2050",
            "inservice_gwe_2050",
            "wtp.uplift_usd_per_mwh",
            "demand.reference_price_basis",
            "wtp.cfe.enabled",
            "wtp.cfe.premium_usd_per_mwh",
            "wtp.clean_value_usd_per_mwh.clean_buyer",
            "wtp.speed_value_usd_per_mwh",
        ],
    }
    for label, section in sections.items():
        write_csv(OUT, label + ".csv", section, columns=common + extra[label])
    counts = Counter((r["experiment"], r["outcome"]) for r in rows)
    write_csv(
        OUT,
        "outcome_counts.csv",
        [dict(experiment=e, outcome=o, n=n) for (e, o), n in sorted(counts.items())],
    )
    stage_meta = next(iter(stages.values()), {})
    report = dict(
        batch=dict(
            status=meta["status"],
            n_runs=len(rows),
            identity_unchanged=True,
            execution_identity_sha256=identity_digest_,
            source_snapshot=meta.get("code_snapshot"),
            snapshot_identity_sha256=meta.get("snapshot_identity_sha256"),
            wall_s=meta.get("wall_s"),
            git_commit=meta.get("git_commit"),
            git_dirty=meta.get("git_dirty"),
            git_dirty_paths=meta.get("git_dirty_paths", stage_meta.get("git_dirty_paths")),
            source_stages=stages or None,
        ),
        sources={
            str(path.resolve()): sha(path)
            for path in [MAIN / name for name in (
                "plan.csv",
                "summary.csv",
                "experiments_meta.json",
                "execution_identity.json",
            )] + stage_files
        },
        script_sha256=sha(Path(__file__)),
        outcome_counts=dict(Counter(r["outcome"] for r in rows)),
        raw_status_counts=dict(Counter(r["status"] for r in rows)),
        n_runs_with_any_undecided_probe=sum((r["n_undecided"] or 0) > 0 for r in rows),
        n_runs_reporting_time_limit=sum(r["time_limit_hit"] is True for r in rows),
        threshold_status_counts=dict(
            Counter(r["reported_status"] or r["artifact_state"] for r in threshold_rows)
        ),
        n_distinct_model_fingerprints=len(groups),
        n_duplicate_groups=len(duplicates),
        duplicate_consistency_counts=dict(
            Counter(r.get("frontier_consistency", r.get("fixed_consistency")) for r in duplicates)
        ),
        baselines=baselines,
        anomalies=anomalies,
        definitions={
            "units": "Uplift and changes: 2024 USD/MWh; deployment: modules; GWe fields explicitly labelled.",
            "deployment_frontier": "Platform requires a feasible plan with NPV > USD 20 million (DEPLOY_EPS); market requires first sequential entry. These are not identical entry tests or sustained-commercialization tests.",
            "optimal_status": "Platform optimal is within configured MIPGap; market optimal means all sequential year decisions settled, not a globally coordinated full-horizon optimum. Market aggregate bound/gap are absent by design, not zero.",
            "frontier_bracket": "(uplift_below, required_uplift]; required=0 is a singleton; exact threshold is not estimated.",
            "above_search_limit": "Only when high-end probe is proven negative; never infer from NaN alone.",
            "unresolved": "Unknown probe/absent complete plan is not infeasibility or zero deployment.",
            "cutoff": "A deployment probe proves no objective above the preset cutoff; not necessarily MILP infeasibility.",
            "duplicate_plans": "Same fingerprint need not have identical deployment under time limits or multiple optima.",
            "baseline_changes": "Upper-estimate difference is approximate; interval endpoint differences carry bracket uncertainty.",
            "scope": f"Main {len(rows)} runs only; excludes fixed-price manufacturing batch and fuel/cash diagnostics.",
        },
    )
    (OUT / "overview.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")
    record = findings(rows, sections, threshold_rows, duplicates, groups, probes, overrides, report, validation, meta)
    (OUT / "findings.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "batch",
                    "outcome_counts",
                    "threshold_status_counts",
                    "n_duplicate_groups",
                    "duplicate_consistency_counts",
                    "anomalies",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(json.dumps({"validation": validation["checks"], "out": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()

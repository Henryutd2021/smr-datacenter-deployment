"""Paired comparisons of the 22 new 25d cases with their baselines; reads saved run outputs only (no solves).

- new_pairs.csv: A' (recontract open), B' (siting S8), C (learning speed / scope), E (P1, P4, P4b) against the B1 P0
  fixed-price baseline at the same uplift (fixed_b1_threshold_plus20-0000 at T1 + 20, fixed_b1_delta150-0000 at 150;
  manufacturing growth 0.2, national cap x1).
- delta_curve.csv: the B1 and B2 platform P0 paths by uplift: the threshold plan (frontier_policy report_plan), the
  fixed-price runs at T + 20 and 150, the new curve points (B1 T1 + 10/30/40/50, B2 75/100), and B1 at zero uplift
  (null_table, platform, mid, P0).
- l3_five_vs_ten.csv: D, the low/sys20 and low/sys15 sunset-2035 minimum-support cells with the 5-year criterion
  (l3_min_support) and the 10-year criterion (new_d_l3_ten_year) at the same uplift.
- diag_p4.csv: the two P4 market frontiers of the main batch and the same frontiers without private wire (stage 4).
- runs.csv: every metric of every run used; notes.json: the derived prices and the reading rules.

Ordered GW counts plants x 6 x 77 MWe; contracted GW is the plants' contracted MW; the mean order year weights order
years by plants; the final unit cost is the last order year's capex increment per kW of the modules ordered that year.
Differences inside the solve gaps (mip_gap, time-limited plans) are not findings.

Usage: python analyze_new_cases.py [--base VIEWS] [--out DIR] [--prices derived_prices.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import ANALYSIS, MIN_SUPPORT_CASES, RUN, VIEWS  # noqa: E402

MODULE_MW = 77.0
B1 = {"tier": "mid", "learning": {"form": "component", "case": "base"}}
B2 = {"tier": "low", "learning": {"form": "system_lr", "system_lr": {"learning_rate": 0.2}}}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def plan(base: Path, view: str) -> list[dict]:
    path = base / view / "plan.csv"
    rows = read_csv(path) if path.exists() else []
    for r in rows:
        r["ov"] = json.loads(r["overrides"])
    return rows


def find(rows: list[dict], lens: str | None = None, **match) -> list[dict]:
    def ok(r):
        if lens and r["lens"] != lens:
            return False
        o = r["ov"]
        for key, val in match.items():
            cur = o
            for part in key.split("__"):
                cur = cur.get(part, {}) if isinstance(cur, dict) else {}
            if cur != val:
                return False
        return True
    return [r for r in rows if ok(r)]


def metrics(run_dir: Path) -> dict:
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return dict(run_dir=str(run_dir), has_plan=False)
    s = json.loads(s_path.read_text())
    plants = read_csv(run_dir / "plants.csv") if (run_dir / "plants.csv").exists() else []
    n = sum(float(p["n_plants"]) for p in plants)
    years = {}
    for p in plants:
        years[int(p["year"])] = years.get(int(p["year"]), 0.0) + float(p["n_plants"])
    learn = read_csv(run_dir / "learning.csv") if (run_dir / "learning.csv").exists() else []
    final_cost = None
    if learn and years:
        last = max(years)
        row = next((r for r in learn if int(r["year"]) == last), None)
        cum = {int(r["year"]): float(r["cum_modules"]) for r in learn}
        prev = max((c for y, c in cum.items() if y < last), default=0.0)
        mods = cum.get(last, 0.0) - prev
        if row and mods > 0:
            final_cost = float(row["capex_increment_usd"]) / (mods * MODULE_MW * 1000.0)
    funnel = s.get("funnel_mw") or {}
    contractable = funnel.get("contractable") if isinstance(funnel, dict) else None
    contracted = sum(float(p["contracted_mw"]) for p in plants)
    ordered = s.get("ordered_gwe_by_year") or {}
    return dict(run_dir=str(run_dir), has_plan=True, status=s.get("status"), mip_gap=s.get("mip_gap"),
                time_limit_hit=s.get("time_limit_hit"), npv_billion=None if s.get("objective_usd") is None else s["objective_usd"] / 1e9,
                total_modules=s.get("total_modules"), ordered_gw=n * 6 * MODULE_MW / 1000.0,
                ordered_gw_2040=ordered.get("2040", ordered.get(2040)), ordered_gw_2050=ordered.get("2050", ordered.get(2050)),
                contracted_gw=contracted / 1000.0, contractable_gw=None if contractable is None else contractable / 1000.0,
                contracted_share=None if not contractable else contracted / contractable,
                first_order_year=min(years) if years else None, last_order_year=max(years) if years else None,
                mean_order_year=sum(y * k for y, k in years.items()) / n if n else None, n_order_years=len(years),
                colo_plants=s.get("colo_plants"), final_unit_cost_usd_per_kw=final_cost,
                criterion_passed=s.get("criterion_passed"), first_window_start=s.get("first_window_start"),
                longest_run_years=s.get("longest_run_years"), peak_deficit_billion=None if s.get("peak_deficit_usd") is None else s["peak_deficit_usd"] / 1e9,
                public_support_pv_billion=None if s.get("public_support_pv_usd") is None else s["public_support_pv_usd"] / 1e9,
                min_support_no_recovery_billion=None if s.get("min_support_no_recovery_usd") is None else s["min_support_no_recovery_usd"] / 1e9,
                min_support_lower_bound_billion=None if s.get("min_support_lower_bound_usd") is None else s["min_support_lower_bound_usd"] / 1e9,
                min_support_status=s.get("min_support_status"), min_support_window_start=s.get("min_support_window_start"),
                postsunset_gap_billion=None if s.get("postsunset_gap_usd") is None else s["postsunset_gap_usd"] / 1e9,
                postsunset_gap_status=s.get("postsunset_gap_status"), window_start=s.get("window_start"))


def uplift(row: dict) -> float | None:
    v = row["ov"].get("wtp", {}).get("uplift_usd_per_mwh")
    return None if v is None else float(v)


def write(path: Path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=VIEWS)
    ap.add_argument("--out", type=Path, default=ANALYSIS / "new_cases")
    ap.add_argument("--prices", type=Path, default=RUN / "derived_prices.json")
    args = ap.parse_args()
    base, out = args.base, args.out
    out.mkdir(parents=True, exist_ok=True)
    runs, pairs, curve, l3 = [], [], [], []

    def record(view, row, label, **extra):
        m = metrics(base / view / row["run_id"])
        # a minimum-support view renames its run to l3_min_support-0000; source_run_id is the stage-3 run id
        m.update(view=view, run_id=row["run_id"], source_run_id=row.get("source_run_id") or row["run_id"], experiment=row["experiment"],
                 label=label, uplift=uplift(row), **extra)
        runs.append(m)
        return m

    fixed = plan(base, "fixed_manufacturing")
    baseline = {}
    for exp in ("fixed_b1_threshold_plus20", "fixed_b1_delta150"):
        rows = [r for r in fixed if r["experiment"] == exp and r["run_id"].endswith("-0000")]
        if rows:
            m = record("fixed_manufacturing", rows[0], f"baseline {exp}")
            baseline[round(m["uplift"], 6)] = m
    new = plan(base, "new_fixed")
    labels = {"new_a_window_open": "A' recontract open", "new_b_siting_s8": "B' siting S8"}
    for r in new:
        exp, o = r["experiment"], r["ov"]
        if exp in labels:
            label = labels[exp]
        elif exp == "new_c_learning":
            lv = o["cost"]["learning"]
            label = ("C factory x2 + onsite x3" if lv.get("factory_lr_multiplier") == 2.0
                     else "C indirect 3 % + contingency follows")
        elif exp == "new_e_policy_equal_delta":
            label = f"E {o['policy']['case']}"
        else:
            continue
        m = record("new_fixed", r, label)
        b = baseline.get(round(m["uplift"], 6))
        row = dict(label=label, run_id=r["run_id"], uplift=m["uplift"], baseline_run_id=None if b is None else b["run_id"])
        for k in ("ordered_gw", "contracted_gw", "contracted_share", "npv_billion", "mean_order_year", "first_order_year",
                  "final_unit_cost_usd_per_kw", "longest_run_years"):
            row[k] = m.get(k)
            row[k + "_baseline"] = None if b is None else b.get(k)
            row[k + "_change"] = (None if b is None or m.get(k) is None or b.get(k) is None else m[k] - b[k])
        row.update(criterion_passed=m.get("criterion_passed"), criterion_passed_baseline=None if b is None else b.get("criterion_passed"),
                   mip_gap=m.get("mip_gap"), mip_gap_baseline=None if b is None else b.get("mip_gap"))
        pairs.append(row)

    labels4 = {"new_a2_window_extend": "A windows close 2 years later", "new_b2_slots_relaxed": "B slot caps x100",
               "new_b3_slots_halved": "B slot caps x0.5"}
    for r in plan(base, "new_fixed4"):                      # stage 4: groups A and B as planned
        label = labels4.get(r["experiment"])
        if label is None:
            continue
        m = record("new_fixed4", r, label)
        b = baseline.get(round(m["uplift"], 6))
        row = dict(label=label, run_id=r["run_id"], uplift=m["uplift"], baseline_run_id=None if b is None else b["run_id"])
        for k in ("ordered_gw", "contracted_gw", "contracted_share", "npv_billion", "mean_order_year", "first_order_year",
                  "final_unit_cost_usd_per_kw", "longest_run_years"):
            row[k] = m.get(k)
            row[k + "_baseline"] = None if b is None else b.get(k)
            row[k + "_change"] = (None if b is None or m.get(k) is None or b.get(k) is None else m[k] - b[k])
        row.update(criterion_passed=m.get("criterion_passed"), criterion_passed_baseline=None if b is None else b.get("criterion_passed"),
                   mip_gap=m.get("mip_gap"), mip_gap_baseline=None if b is None else b.get("mip_gap"))
        pairs.append(row)

    diag = []                                               # P4 market frontiers: 25d, 25d without private wire
    main_summary = {x["run_id"]: x for x in read_csv(base / "main" / "summary.csv")} if (base / "main" / "summary.csv").exists() else {}
    diag_rows = plan(base, "diag4")
    diag_summary = {x["run_id"]: x for x in read_csv(base / "diag4" / "summary.csv")} if (base / "diag4" / "summary.csv").exists() else {}
    for r in diag_rows:
        tier = r["ov"]["cost"]["tier"]
        twin = next((x for x in find(plan(base, "main"), "market", policy__case="P4_carbon190")
                     if x["experiment"] == "frontier_policy" and x["ov"]["cost"]["tier"] == tier), None)
        if twin is None:
            continue
        row = dict(cost_tier=tier, run_id=r["run_id"], twin_run_id=twin["run_id"])
        for tag, summ in (("25d", main_summary.get(twin["run_id"], {})), ("25d_no_colo", diag_summary.get(r["run_id"], {}))):
            for k in ("uplift_below_usd_per_mwh", "required_uplift_usd_per_mwh", "bracket_proven", "threshold_total_modules"):
                row[f"{k}_{tag}"] = summ.get(k)
        for tag, folder in (("25d", base / "main" / twin["run_id"] / "threshold_plan"),
                            ("25d_no_colo", base / "diag4" / r["run_id"] / "threshold_plan")):
            m = metrics(folder)
            row[f"first_order_year_plan_{tag}"], row[f"colo_plants_plan_{tag}"] = m.get("first_order_year"), m.get("colo_plants")
            row[f"ordered_gw_plan_{tag}"] = m.get("ordered_gw")
        diag.append(row)

    main_plan = plan(base, "main")
    for name, cost, prefix in (("B1", B1, "fixed_b1"), ("B2", B2, "fixed_b2")):
        pts = []
        for r in find(main_plan, "platform", cost=cost, policy__case="P0_48e"):
            if r["experiment"] == "frontier_policy" and (base / "main" / r["run_id"] / "threshold_plan" / "summary.json").exists():
                m = metrics(base / "main" / r["run_id"] / "threshold_plan")
                m.update(view="main", run_id=r["run_id"] + "/threshold_plan", experiment=r["experiment"], label=f"{name} threshold plan")
                summ = {x["run_id"]: x for x in read_csv(base / "main" / "summary.csv")}.get(r["run_id"], {})
                m["uplift"] = float(summ["required_uplift_usd_per_mwh"]) if summ.get("required_uplift_usd_per_mwh") else None
                runs.append(m)
                pts.append(m)
        if name == "B1":        # null_table sets only cost.tier (the default learning is B1's component base)
            for r in find(main_plan, "platform", cost={"tier": "mid"}, policy__case="P0_48e"):
                if r["experiment"] == "null_table":
                    m = record("main", r, "B1 zero uplift")
                    m["uplift"] = 0.0
                    pts.append(m)
        for r in fixed:
            if r["experiment"].startswith(prefix) and r["run_id"].endswith("-0000"):
                pts.append(next((m for m in runs if m["run_id"] == r["run_id"]), None) or record("fixed_manufacturing", r, r["experiment"]))
        for r in new:
            if r["experiment"] == f"new_f_delta_curve_{name.lower()}":
                pts.append(record("new_fixed", r, f"F {name} curve"))
        for m in sorted((p for p in pts if p and p.get("uplift") is not None), key=lambda p: p["uplift"]):
            curve.append(dict(base_cell=name, uplift=m["uplift"], label=m["label"], run_id=m["run_id"],
                              **{k: m.get(k) for k in ("ordered_gw", "contracted_gw", "contractable_gw", "contracted_share",
                                                       "npv_billion", "first_order_year", "last_order_year", "mean_order_year",
                                                       "final_unit_cost_usd_per_kw", "criterion_passed", "first_window_start",
                                                       "longest_run_years", "status", "mip_gap")}))

    ten = plan(base, "new_l3")
    for case in ("low20_s2035", "low15_s2035"):
        five_rows = plan(base, f"min_support_{case}")
        five = record(f"min_support_{case}", five_rows[0], f"D {case} 5-year") if five_rows else None
        tl = [r for r in ten if r["ov"]["cost"]["learning"].get("system_lr", {}).get("learning_rate") == (0.2 if case.startswith("low20") else 0.15)]
        tenm = record("new_l3", tl[0], f"D {case} 10-year") if tl else None
        long_rows = plan(base, "min_support_long")
        rate, sunset = (0.2 if case.startswith("low20") else 0.15), 2035
        cell = lambda x: (x["ov"]["cost"]["tier"] == "low" and x["ov"]["public_support"]["sunset_year"] == sunset  # noqa: E731
                          and x["ov"]["cost"]["learning"].get("system_lr", {}).get("learning_rate") == rate)
        five_long = next((record("min_support_long", x, f"D {case} 5-year 1800 s") for x in long_rows
                          if x["experiment"] == "l3_min_support_long" and cell(x)), None)
        ten_long = next((record("min_support_long", x, f"D {case} 10-year 1800 s") for x in long_rows
                         if x["experiment"] == "new_d_l3_ten_year_long" and cell(x)), None)
        row = dict(case=case)
        for tag, m in (("five", five), ("ten", tenm), ("five_long", five_long), ("ten_long", ten_long)):
            for k in ("run_id", "source_run_id", "uplift", "status", "min_support_status", "min_support_no_recovery_billion", "min_support_lower_bound_billion",
                      "min_support_window_start", "postsunset_gap_billion", "postsunset_gap_status", "ordered_gw", "first_window_start",
                      "longest_run_years", "criterion_passed"):
                row[f"{k}_{tag}"] = None if m is None else m.get(k)
        l3.append(row)

    write(out / "runs.csv", runs)
    write(out / "new_pairs.csv", pairs)
    write(out / "delta_curve.csv", curve)
    write(out / "l3_five_vs_ten.csv", l3)
    write(out / "diag_p4.csv", diag)
    prices = json.loads(args.prices.read_text()) if args.prices.exists() else None
    (out / "notes.json").write_text(json.dumps(dict(
        base=str(base), derived_prices=prices, min_support_cases=MIN_SUPPORT_CASES,
        n_runs=len(runs), n_pairs=len(pairs), n_curve_points=len(curve), n_l3_pairs=len(l3), n_diag_p4=len(diag),
        reading=["uplift = extra contract price on every contract, 2024 USD/MWh; not a willingness to pay",
                 "time-limited plans differ by up to their mip_gap; read small changes as no discernible change",
                 "B' S8 changes the whole siting screen (site set, earliest order years, lead times), not only the slot count",
                 "A' open re-tender is the nested upper bound of any wider re-tender window",
                 "A (stage 4) extends every window by 2 years and keeps its opening year; B scales the slot caps, not the sites",
                 "stage 4 ran from a later commit that added two configuration keys at no-op defaults; "
                 "model_fingerprints.json shows that every stage 1-4 model is unchanged"]), indent=1))
    print(f"{len(runs)} runs, {len(pairs)} pairs, {len(curve)} curve points, {len(l3)} L3 pairs -> {out}")


if __name__ == "__main__":
    main()

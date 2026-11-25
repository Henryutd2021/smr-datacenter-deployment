"""Record how each minimum-support price was derived: the cell's proven feasible L3 frontier upper end + 5 (2024 USD/MWh).

A read-only check. The 25d driver (../run_all.py) derived the prices itself (derived_prices.json) and ran them in
stage3_l3; this script re-derives each price from the verified l3_frontiers cell, compares it with derived_prices.json
and, when the case's min_support view exists, with the uplift in its stage-3 grid cell, plan row and config.yaml, and
writes <out>/<case>.json in the schema summarize_support.py reads. A cell without a finite proven feasible upper end
gets a record with status no_finite_l3_threshold and no price. Never solves. Exits non-zero, after writing the records,
if a cross-check fails.

Usage (after stage1_l3; the stage-3 check needs the min_support views): python derive_min_support.py [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_check  # noqa: E402
import l3_helpers as h  # noqa: E402
from layout import EXPECTED_RUNS, ROOT, VIEWS  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

SPREAD = 5.0  # USD/MWh above the proven feasible upper end


def system(tier: str, rate: float) -> dict:
    return {"tier": tier, "learning": {"form": "system_lr", "system_lr": {"learning_rate": rate}}}


# case -> (run_all.L3_CELLS name, cost, sunset year), in the cell order of the l3_min_support grid
CASES = {"low20_s2035": ("low20_s2035", system("low", 0.20), 2035), "s2040": ("low20_s2040", system("low", 0.20), 2040),
         "low15_s2035": ("low15_s2035", system("low", 0.15), 2035), "high20_s2035": ("high20_s2035", system("high", 0.20), 2035)}


def matches(overrides: dict, cost: dict, sunset: int) -> bool:
    return (overrides["cost"]["tier"] == cost["tier"] and overrides["cost"]["learning"] == cost["learning"]
            and overrides["public_support"]["sunset_year"] == sunset)


def relative(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def support_batch(folder: Path, cost: dict, sunset: int, derived: float, root: Path, experiments, runner) -> dict:
    """The case's minimum-support run: its grid cell, plan row and config.yaml must carry the derived uplift."""
    meta = json.loads((folder / "experiments_meta.json").read_text())
    h.check_code(folder, meta, root, runner)
    runs, scenarios = h.expected_runs(folder, meta, "l3_min_support", experiments)
    chosen = [run for run in runs.values() if matches(run["overrides"], cost, sunset)]
    assert len(chosen) == 1, (folder, len(chosen))
    run = chosen[0]
    plan = pd.read_csv(folder / "plan.csv", dtype=str, keep_default_na=False)
    assert len(plan) == 1, folder
    plan_row = plan.iloc[0].to_dict()
    source_run_id = plan_row.get("source_run_id") or plan_row["run_id"]
    assert source_run_id == run["run_id"] and json.loads(plan_row["overrides"]) == run["overrides"], \
        f"{folder} holds another cell ({source_run_id}); its view mapping is wrong"
    config_path = folder / plan_row["run_id"] / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    assert code_check.same_config(cfg, experiments.run_config(run)), config_path
    grid_uplift = float(run["overrides"]["wtp"]["uplift_usd_per_mwh"])
    config_uplift = float(cfg["wtp"]["uplift_usd_per_mwh"])
    return dict(batch=str(folder), batch_status=meta["status"], derived_scenarios=relative(scenarios),
                derived_scenarios_sha256=h.file_hash(scenarios), stage_run_id=run["run_id"], derived_run_id=plan_row["run_id"],
                grid_uplift_usd_per_mwh=grid_uplift, config_uplift_usd_per_mwh=config_uplift,
                config_sha256=h.file_hash(config_path),
                config_matches_derivation=derived is not None and grid_uplift == config_uplift == derived)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, default=VIEWS, help="batch layout (default: the 25d views)")
    ap.add_argument("--out", type=Path, help="default <base>/min_support_derivation")
    ap.add_argument("--code-root", type=Path, default=ROOT, help="the code the batches ran (default: this repository)")
    ap.add_argument("--prices", type=Path, help="driver record to cross-check (default <base>/../derived_prices.json if present)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    base, root = args.base.resolve(), args.code_root.resolve()
    out_path = (args.out or base / "min_support_derivation").resolve()
    prices_path = (args.prices or base.parent / "derived_prices.json").resolve()
    prices = json.loads(prices_path.read_text()) if prices_path.is_file() else None
    h.load_code(root)
    from smr_dc_learning.commercialization import experiments, provenance, runner

    batch = base / "l3_frontiers"
    batch_meta = json.loads((batch / "experiments_meta.json").read_text())
    state = h.check_code(batch, batch_meta, root, runner)
    identity = h.run_identity(batch_meta)
    expected, scenarios = h.expected_runs(batch, batch_meta, "frontier_l3", experiments)
    h.check_plan(batch, expected, "frontier_l3")
    h.verify_completed_batch(batch, root, provenance, EXPECTED_RUNS["l3_frontiers"])
    partial = batch / "summary.partial.jsonl"
    rows = h.partial_rows(partial.read_bytes())
    official = yaml.safe_load((root / "config/commercialization/scenarios.yaml").read_text())["experiments"]["l3_min_support"]
    for index, (case, (_, cost, sunset)) in enumerate(CASES.items()):
        cell = official["cells"][index]
        assert cell["cost"] == cost and cell["public_support"] == {"sunset_year": sunset}, (case, "grid cell order")
    refinements, ref_hashes = {}, {}
    out = h.prepare_out(out_path, [VIEWS / "min_support_derivation"], args.overwrite)
    failures = []
    for index, (case, (cell_name, cost, sunset)) in enumerate(CASES.items()):
        chosen = [run_id for run_id, run in expected.items() if matches(run["overrides"], cost, sunset)]
        assert len(chosen) == 1, case
        run_id = chosen[0]
        row, line = rows[run_id]
        folder = batch / run_id
        evidence = h.verify_cell(folder, row, expected[run_id], identity, root, experiments)
        bounds = [h.endpoints(row, pd.read_csv(folder / "probes.csv"))]
        independent = refinements.get(run_id)
        if independent:
            bounds.append(independent["bounds"])
            evidence.update({p: d for p, d in ref_hashes.items() if p.startswith(str(independent["folder"]))})
        effective = h.combine(bounds)
        upper, lower = effective["required_uplift_usd_per_mwh"], effective["uplift_below_usd_per_mwh"]
        derived = None if upper is None else upper + SPREAD
        record = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), case=case, run_all_cell=cell_name,
                      base=str(base), source_snapshot=str(root), source_git_commit=batch_meta["git_commit"],
                      git_head=state["git_commit"], source_snapshot_identity=h.code_commit(batch_meta, state),
                      source_scenarios=str(scenarios), source_scenarios_sha256=h.file_hash(scenarios),
                      original_cell_index=index, original_run_id=f"l3_min_support-{index:04d}",
                      derived_run_id="l3_min_support-0000", cost=cost, sunset_year=sunset,
                      source_evidence_type="original_plus_independent" if independent else "original",
                      source_frontier_run_id=run_id, source_frontier_row=row, source_partial_line=line,
                      source_partial=str(partial), source_partial_sha256=h.file_hash(partial),
                      independent_frontier_bracket=independent["bracket"] if independent else None,
                      source_independent_evidence=relative(independent["folder"]) if independent else None,
                      effective_bracket=effective,
                      formula="tightest proven feasible upper endpoint required_uplift_usd_per_mwh of this cell + 5",
                      status="derived" if derived is not None else "no_finite_l3_threshold",
                      required_uplift_usd_per_mwh=upper, uplift_below_usd_per_mwh=lower,
                      derived_uplift_usd_per_mwh=derived, threshold_precision_met=effective["threshold_precision_met"],
                      margin_above_unknown_threshold_min_usd_per_mwh=SPREAD if derived is not None else None,
                      margin_above_unknown_threshold_supremum_usd_per_mwh=None if derived is None or lower is None
                      else upper - lower + SPREAD,
                      margin_upper_is_open=True,
                      margin_explanation="The threshold lies in (proven lower, proven upper]; the price exceeds it by "
                                         "[5, width + 5) USD/MWh, exactly 5 only in the limit of a closed bracket.",
                      source_cell_evidence_sha256=evidence)
        if prices is not None:
            driver = prices.get("l3_frontier", {}).get(cell_name)
            match = driver is not None and h.clean(driver.get("required")) == h.clean(row["required_uplift_usd_per_mwh"]) \
                and driver.get("uplift_used") == derived
            record.update(driver_prices=str(prices_path), driver_prices_sha256=h.file_hash(prices_path), driver_record=driver,
                          driver_prices_match=match)
            if not match:
                failures.append(f"{case}: derived_prices.json {driver} vs derived {derived}")
        support = base / f"min_support_{case}"
        if derived is None:
            record.update(support_batch=None, support_batch_checked=False,
                          support_batch_reason="no finite L3 threshold, so no minimum-support run")
        elif (support / "experiments_meta.json").exists():
            check = support_batch(support, cost, sunset, derived, root, experiments, runner)
            record.update(support_batch=check, support_batch_checked=True, derived_run_id=check["derived_run_id"],
                          derived_scenarios=check["derived_scenarios"], derived_scenarios_sha256=check["derived_scenarios_sha256"])
            if not check["config_matches_derivation"]:
                failures.append(f"{case}: {support} runs {check['config_uplift_usd_per_mwh']}, derived {derived}")
        else:
            record.update(support_batch=None, support_batch_checked=False, support_batch_reason=f"{support} not built yet")
        record.update(script_path=str(Path(__file__).resolve()), script_sha256=h.file_hash(Path(__file__)),
                      helper_sha256=h.file_hash(Path(h.__file__)), solver_started=False)
        provenance.write_json_atomic(out / f"{case}.json", h.clean(record))
        print(json.dumps(dict(case=case, frontier=run_id, status=record["status"], upper=upper, derived=derived,
                              precision=record["threshold_precision_met"], driver_match=record.get("driver_prices_match"),
                              support_checked=record["support_batch_checked"])), flush=True)
    assert runner.git_state(root) == state
    if failures:
        sys.exit("cross-check failed:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()

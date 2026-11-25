"""Export the L3 frontier evidence, the anchor and absolute-floor batches and the fixed-FOAK learning-form comparison
from completed batches, without altering any source result or solving.

Without --refinements every overlay column is false or empty and the effective bounds are the batch's own; with
--refinements the finished cells of refine_l3/ (refine_l3/refine_cell.py) tighten the brackets of their cells. The batch
must be complete. Building the cost curves loads the inputs but assembles no model.

Usage: python export_l3.py [--refinements] [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l3_helpers as h  # noqa: E402  (sets the single-thread environment before numpy loads)
from layout import ANALYSIS, EXPECTED_RUNS, ROOT, VIEWS, rel  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

# low cost, sunset 2035: the four learning forms compared at one first-plant anchor (label -> learning_label)
FORMS = [("frontier_l3-0000", "component_base", "component_base"),
         ("frontier_l3-0006", "component_workbook_high", "component_high"),
         ("frontier_l3-0012", "component_base_premium_9.5pct", "component_base_premium_9.5pct"),
         ("frontier_l3-0030", "system_20pct", "system_20pct")]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def summary(name, frame, category, upper, completed, original_status):
    count = frame[category].value_counts()
    return dict(evidence_view=name, execution_completed=completed, original_l3_batch_status=original_status,
                n_results=len(frame), zero_uplift_proven=int(count.get("zero", 0)),
                finite_brackets_proven_within_2_usd_per_mwh=int(count.get("finite_bracket", 0)),
                above_150_usd_per_mwh_proven=int(count.get("above_scan_max", 0)),
                threshold_precision_unresolved=int(count.get("unresolved", 0)),
                proven_finite_feasible_upper_endpoints=int(frame[upper].notna().sum()))


def fmt(value):
    if value is None or pd.isna(value):
        return "none"
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def support_records(folder: Path, hashes: dict) -> dict:
    """Minimum-support derivation records present under folder: price, precision and the scenarios they name."""
    records, found = {}, []
    for path in folder.glob("*.json") if folder.is_dir() else []:
        record = json.loads(path.read_text())
        if "derived_uplift_usd_per_mwh" in record:
            found.append((record.get("original_cell_index", 99), path.name, path, record))
    for _, _, path, record in sorted(found):
        hashes[str(path)] = h.file_hash(path)
        entry = dict(path=str(path), sha256=hashes[str(path)], status=record.get("status", "derived"),
                     derived_uplift_usd_per_mwh=record["derived_uplift_usd_per_mwh"],
                     threshold_precision_met=record.get("threshold_precision_met", True),
                     margin_above_unknown_threshold_supremum_usd_per_mwh=record.get("margin_above_unknown_threshold_supremum_usd_per_mwh"))
        if record.get("derived_scenarios"):
            scenarios = Path(record["derived_scenarios"])
            scenarios = scenarios if scenarios.is_absolute() else ROOT / scenarios
            assert h.file_hash(scenarios) == record["derived_scenarios_sha256"], f"{scenarios} changed since {path}"
            hashes[str(scenarios)] = record["derived_scenarios_sha256"]
        records[path.stem] = entry
    return records


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, default=VIEWS, help="batch layout (default: the 25d views)")
    ap.add_argument("--out", type=Path, default=ANALYSIS / "l3_analysis")
    ap.add_argument("--code-root", type=Path, default=ROOT, help="the code the batches ran (default: this repository)")
    ap.add_argument("--derivation", type=Path, help="minimum-support derivation records (default <base>/min_support_derivation)")
    ap.add_argument("--refinements", action="store_true",
                    help="overlay the finished refinement cells of refine_l3/")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    base, root = args.base.resolve(), args.code_root.resolve()
    derivation = (args.derivation or base / "min_support_derivation").resolve()
    h.load_code(root)
    import pyarrow as pa
    from smr_dc_learning.commercialization import costs, experiments, inputs, learning_analysis, provenance, runner
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    batch = base / "l3_frontiers"
    batch_meta = json.loads((batch / "experiments_meta.json").read_text())
    source_status = batch_meta["status"]
    state = h.check_code(batch, batch_meta, root, runner)
    identity = h.run_identity(batch_meta)
    n_cells = EXPECTED_RUNS["l3_frontiers"]
    expected, scenarios = h.expected_runs(batch, batch_meta, "frontier_l3", experiments)
    assert len(expected) == n_cells
    h.check_plan(batch, expected, "frontier_l3")
    assert all(run["frontier"]["hi"] == h.SCAN_MAX for run in expected.values())
    raw = (batch / "summary.partial.jsonl").read_bytes()
    rows = h.partial_rows(raw)
    batch_summary, _ = h.verify_completed_batch(batch, root, provenance, n_cells)
    batch_identity = batch_meta["execution_identity_sha256"]
    assert set(rows) == set(expected), "the L3 batch is incomplete"
    hashes = {str(scenarios): h.file_hash(scenarios)}
    for run_id, (row, line) in rows.items():
        hashes.update(h.verify_cell(batch / run_id, row, expected[run_id], identity, root, experiments))
    refinements, independent_rows = {}, []
    floor_refinements = {}
    if args.refinements:                                                  # refine_l3/
        refinements, independent_rows, ref_hashes = h.load_refinements_25d(run_ids=set(expected))
        floor_refinements, floor_rows, floor_hashes = h.load_refinements_25d(run_ids=None)
        floor_refinements = {k: v for k, v in floor_refinements.items() if k not in expected}
        independent_rows += [r for r in floor_rows if r["run_id"] in floor_refinements]
        hashes.update(ref_hashes)
        hashes.update(floor_hashes)
    out = h.prepare_out(args.out, [ANALYSIS], args.overwrite)
    (out / "original_partial_snapshot.jsonl").write_bytes(raw)
    provenance.write_json_atomic(out / "original_batch_metadata_snapshot.json", batch_meta)
    pd.DataFrame([r for r, n in rows.values()]).to_csv(out / "l3_original_results.csv", index=False)
    pd.DataFrame(independent_rows, columns=None if independent_rows else ["run_id", "evidence_path"]).to_csv(
        out / "l3_independent_results.csv", index=False)
    source_identity = h.code_commit(batch_meta, state)
    records = []
    for run_id, run in expected.items():
        original = rows[run_id][0]
        lo, up = h.endpoints(original, pd.read_csv(batch / run_id / "probes.csv"))
        bounds, sources = [(lo, up)], [rel(batch / run_id)]
        independent = refinements.get(run_id)
        if independent:
            bounds.append(independent["bounds"])
            sources.append(rel(independent["folder"]))
        effective = h.combine(bounds)
        ov = run["overrides"]
        learning = ov["cost"]["learning"]
        ref_bracket = independent["bracket"] if independent else {}
        cfg = experiments.run_config(run)
        record = dict(run_id=run_id, cost_tier=ov["cost"]["tier"], learning_label=h.learning_label(ov),
                      learning_form=cfg["cost"]["learning"]["form"], learning_case=cfg["cost"]["learning"]["case"],
                      system_learning_rate=learning.get("system_lr", {}).get("learning_rate"),
                      premium_learning_rate=cfg["cost"]["learning"]["noak_premium_learning_rate"],
                      sunset_year=ov["public_support"]["sunset_year"], policy_case=ov["policy"]["case"],
                      uniform_uplift_units="2024 USD/MWh", scan_max_usd_per_mwh=150,
                      original_result_available=True, original_batch_status=source_status,
                      original_batch_metadata_status=source_status, original_batch_execution_completed=source_status == "done",
                      original_classification=h.classification(original), original_required_uplift_usd_per_mwh=up,
                      original_uplift_below_usd_per_mwh=lo, original_bracket_proven=original.get("bracket_proven"),
                      original_upper_endpoint_proven_feasible=up is not None, original_lower_endpoint_proven_infeasible=lo is not None,
                      original_status=original.get("status"), original_n_undecided=original.get("n_undecided"),
                      original_undecided_at=original.get("undecided_at"),
                      independent_required_uplift_usd_per_mwh=ref_bracket.get("required_uplift_usd_per_mwh"),
                      independent_uplift_below_usd_per_mwh=ref_bracket.get("uplift_below_usd_per_mwh"),
                      independent_bracket_proven=ref_bracket.get("bracket_proven"),
                      independent_refinement_overlay=independent is not None,
                      effective_cell_execution_completed=True,
                      effective_evidence_source="original_plus_independent" if independent else "original",
                      evidence_path=";".join(sources), source_model_fingerprint=original["model_fingerprint"],
                      source_snapshot_identity=source_identity, analysis_final=True, **effective)
        records.append(record)
    frame = pd.DataFrame(records)
    assert len(frame) == n_cells
    frame.to_csv(out / "l3_thresholds_with_refinement.csv", index=False)
    counts = []
    for view, column in [("original_completed_cells", "original_classification"),
                         ("effective36_with_independent_evidence", "classification")]:
        for category in ("zero", "finite_bracket", "above_scan_max", "unresolved"):
            counts.append(dict(evidence_view=view, classification=category, count=int(frame[column].eq(category).sum()),
                               n_results=len(frame), analysis_final=True))
    pd.DataFrame(counts).to_csv(out / "l3_classification_counts.csv", index=False)
    matrix = frame.pivot(index=["learning_label", "cost_tier"], columns="sunset_year",
                         values=["classification", "uplift_below_usd_per_mwh", "required_uplift_usd_per_mwh", "bracket_proven"])
    matrix.columns = [f"{name}_{year}" for name, year in matrix.columns]
    matrix.reset_index().to_csv(out / "l3_threshold_matrix.csv", index=False)
    summaries = [summary("original_completed_l3_cells", frame, "original_classification",
                         "original_required_uplift_usd_per_mwh", source_status == "done", source_status),
                 summary("effective36_with_independent_evidence", frame, "classification", "required_uplift_usd_per_mwh",
                         True, source_status)]
    supplemental = {}
    frontier_columns = list(batch_summary.columns)
    for name in ("anchors", "floor_sensitivity"):
        folder = base / name
        h.check_code(folder, json.loads((folder / "experiments_meta.json").read_text()), root, runner)
        extra, extra_meta = h.verify_completed_batch(folder, root, provenance, EXPECTED_RUNS[name])
        # a view unites its stages' summary columns: keep the frontier columns and any other column with data
        extra = extra[[c for c in frontier_columns if c in extra]
                      + [c for c in extra if c not in frontier_columns and extra[c].notna().any()]]
        extra.to_csv(out / f"{name}_original_results.csv", index=False)
        extra["classification"] = [h.classification(row) for row in extra.to_dict("records")]
        extra["batch_execution_completed"] = True
        for row in extra.to_dict("records"):
            run_folder = folder / row["run_id"]
            h.endpoints(row, pd.read_csv(run_folder / "probes.csv"))
            hashes.update({str(run_folder / f): h.file_hash(run_folder / f) for f in ("config.yaml", "run_meta.json", "probes.csv")})
        extra["independent_refinement_overlay"] = False
        for i, row in extra.iterrows():                                   # 25d: refine_l3/ cells of this batch
            ref = floor_refinements.get(row["run_id"])
            if ref is None:
                continue
            lo, up = h.endpoints(row.to_dict(), pd.read_csv(folder / row["run_id"] / "probes.csv"))
            eff = h.combine([(lo, up), ref["bounds"]])
            extra.loc[i, "original_required_uplift_usd_per_mwh"], extra.loc[i, "original_uplift_below_usd_per_mwh"] = up, lo
            extra.loc[i, "original_bracket_proven"] = bool(row.get("bracket_proven"))
            extra.loc[i, ["required_uplift_usd_per_mwh", "uplift_below_usd_per_mwh", "bracket_proven"]] = [
                eff["required_uplift_usd_per_mwh"], eff["uplift_below_usd_per_mwh"], eff["bracket_proven"]]
            extra.loc[i, "classification"] = eff["classification"]
            extra.loc[i, "independent_refinement_overlay"] = True
            extra.loc[i, "evidence_path"] = f"{rel(folder / row['run_id'])};{rel(ref['folder'])}"
        extra.to_csv(out / f"{name}_classified.csv", index=False)
        if name == "anchors":
            summaries.append(summary(name, extra, "classification", "required_uplift_usd_per_mwh", True, source_status))
        else:
            for experiment in ("floor_absolute_platform", "floor_absolute_l3"):
                summaries.append(summary(experiment, extra.loc[extra.experiment.eq(experiment)], "classification",
                                         "required_uplift_usd_per_mwh", True, source_status))
        supplemental[name] = dict(completed=True, n_results=len(extra), execution_identity=extra_meta["execution_identity_sha256"])
        hashes.update({str(folder / f): h.file_hash(folder / f) for f in ("summary.csv", "experiments_meta.json", "execution_identity.json")})
    pd.DataFrame(summaries).to_csv(out / "run_completion_and_threshold_precision.csv", index=False)
    common, comparison = None, []
    indexed = frame.set_index("run_id")
    for run_id, label, expected_label in FORMS:
        cfg = yaml.safe_load((batch / run_id / "config.yaml").read_text())
        assert cfg["cost"]["tier"] == "low" and cfg["public_support"]["sunset_year"] == 2035
        assert h.learning_label(expected[run_id]["overrides"]) == expected_label, run_id
        if common is None:
            common = inputs.load_inputs(root, cfg)
        curve = costs.build_cost_curve(root, cfg, common.price_index)
        row = indexed.loc[run_id]
        entry = dict(run_id=run_id, cost_tier="low", sunset_year=2035, learning_label=label,
                     lower_infeasible_uplift_usd_per_mwh=row.uplift_below_usd_per_mwh,
                     upper_feasible_uplift_usd_per_mwh=row.required_uplift_usd_per_mwh,
                     bracket_width_usd_per_mwh=row.bracket_width_usd_per_mwh, bracket_proven=bool(row.bracket_proven),
                     foak_usd_per_kw=curve.foak_usd_per_kw, infinite_volume_limit_usd_per_kw=curve.asymptote_usd_per_kw,
                     infinite_limit_share_of_foak=curve.asymptote_usd_per_kw / curve.foak_usd_per_kw,
                     factory_lr_multiplier=cfg["cost"]["learning"]["factory_lr_multiplier"],
                     onsite_lr_multiplier=cfg["cost"]["learning"]["onsite_lr_multiplier"],
                     premium_learning_rate=cfg["cost"]["learning"]["noak_premium_learning_rate"],
                     module_mwe=cfg["plant"]["module_mwe"], modules_per_plant=cfg["plant"]["modules_per_plant"],
                     changing_form_is_not_a_pure_lr_effect=True, cost_dollar_year=2024, uplift_dollar_year=2024)
        for scale in (10, 50, 100):
            plant = learning_analysis.plant_at(scale, cfg)
            entry[f"plant_index_at_{scale}gwe"] = plant
            entry[f"actual_cumulative_gwe_at_{scale}gwe"] = plant * cfg["plant"]["module_mwe"] * cfg["plant"]["modules_per_plant"] / 1000
            entry[f"capex_usd_per_kw_at_{scale}gwe"] = costs.plant_average_cost(curve, plant)
        comparison.append(entry)
    comparison = pd.DataFrame(comparison)
    assert comparison.foak_usd_per_kw.max() - comparison.foak_usd_per_kw.min() < 1e-8
    comparison.to_csv(out / "l3_low_cost_s2035_form_comparison.csv", index=False)
    support = support_records(derivation, hashes)
    uppers = " / ".join(fmt(v) for v in comparison.upper_feasible_uplift_usd_per_mwh)
    third = comparison.iloc[2]
    multipliers = "are both 1, so it cannot be called factory x2 / site x3" if third.factory_lr_multiplier == 1 and third.onsite_lr_multiplier == 1 \
        else f"are {third.factory_lr_multiplier:g} / {third.onsite_lr_multiplier:g}"
    overlay = (f"Independent refinements cover {len(refinements)} cells ({', '.join(refinements)}). " if refinements
               else "This batch has no independent refinement: the effective endpoints are the batch's own and the overlay columns are false or empty. ")
    support_text = "; ".join(
        f"{case} support price {fmt(r['derived_uplift_usd_per_mwh'])}" + ("" if r["threshold_precision_met"] or r["derived_uplift_usd_per_mwh"] is None
                                                                        else f" (threshold precision not met; the margin above the unknown threshold lies in [5, {fmt(r['margin_above_unknown_threshold_supremum_usd_per_mwh'])}))")
        for case, r in support.items()) if support else "no minimum-support derivation record found"
    (out / "README.md").write_text(
        "# Effective L3 evidence\n\n"
        f"This folder holds the final analysis. The original batch records status `{source_status}`; {len(rows)} original cells are saved, "
        f"covering all {n_cells} cells. {overlay}"
        "Original results, configurations and support prices are unchanged.\n\n"
        "`l3_original_results.csv` holds only the saved original cells; `l3_independent_results.csv` holds the independent refinements; "
        "`l3_thresholds_with_refinement.csv` lists the original, independent and effective endpoints side by side. Evidence of one cell "
        "takes the largest proven infeasible lower end and the smallest proven feasible upper end; nothing is carried across cost tiers "
        "or sunset years. `zero` means zero uplift is proven feasible; `finite_bracket` means both ends are proven and the width is at "
        "most 2 USD/MWh; `above_scan_max` means 150 is proven infeasible, which is not permanent impossibility; `unresolved` means the "
        "required precision was not reached, possibly with a proven finite feasible upper end. Execution completion and threshold "
        "precision are reported separately. Every uplift is a uniform extra contract price in 2024 USD/MWh.\n\n"
        f"At low cost and sunset 2035, the feasible upper ends of component base / workbook high / component base with the 9.5% premium "
        f"learning / system 20% are {uppers}. The factory/site multipliers of the third form {multipliers}. "
        "Changing the learning form changes coverage, clock and fixed floor at once, so it is not a pure learning-rate effect. The comparison "
        "table uses one first-plant anchor; finite-scale records give the first complete plant reaching the target GW and its actual "
        "capacity. The infinite-volume floor is a model setting, not an empirically identified floor intrinsic to SMRs.\n\n"
        f"Each minimum-support price is the proven feasible upper end at derivation plus 5: {support_text}. Tighter threshold evidence "
        "obtained later only updates the precision notes; it does not change support configurations that have already run.\n")
    hashes.update({str(batch / f): h.file_hash(batch / f) for f in ("plan.csv", "execution_identity.json")})
    assert all(h.file_hash(Path(path)) == digest for path, digest in hashes.items())
    assert runner.git_state(root) == state
    meta = dict(created_utc=now(), analysis_final=True, base=rel(base), source_snapshot=rel(root), source_identity=state,
                batch_git_commit=batch_meta.get("git_commit"), source_code_identity=source_identity,
                source_scenarios=rel(scenarios), batch_execution_identity=batch_identity, batch_execution_identity_unchanged=True,
                original_batch_metadata_status=source_status, original_batch_status=source_status,
                original_batch_completed=source_status == "done", n_original_runs=len(rows), n_effective_runs=n_cells,
                effective36_execution_completed=True, original_results_unchanged=True, overlay_run_ids=list(refinements),
                support_derivations=support, input_evidence_sha256=hashes, classification_counts=counts,
                supplemental_batches=supplemental, fixed_foak_comparison_verified=True, cost_comparison_input_hashes=common.hashes,
                script_path=rel(Path(__file__).resolve()), script_sha256=h.file_hash(Path(__file__)),
                helper_sha256=h.file_hash(Path(h.__file__)), no_optimization=True, wall_s=round(time.time() - t0, 1), workers=1,
                output_sha256={str(p.relative_to(out)): h.file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()})
    provenance.write_json_atomic(out / "run_meta.json", meta)
    print(json.dumps(dict(output=str(out), n_original=len(rows), overlay=list(refinements), counts=counts, summaries=summaries),
                     default=str), flush=True)


if __name__ == "__main__":
    main()

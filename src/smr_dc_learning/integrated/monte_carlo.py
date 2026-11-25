"""Monte Carlo / Latin-hypercube propagation of the uncertainty priors.

One draw table (common random numbers across policy cases) feeds two stages through the *same* assembly path
(``runner.build_run``: draw -> policy, learning, demand panel rebuilt from the pipeline records, edges, outside options):

* ``screening``: the project evaluator at one screening year reports the opportunity range of every draw (finance-
  eligible demand upper bound, project counts, cost-recovery prices); only inputs that reach the evaluator are active;
* ``full``: the central planner runs per draw and policy case (process fan-out with a bounded thread count).

Outputs distinguish continuous outcomes, events, observation flags, failed runs and missing results. Local screening
activity is reported for every policy; absence of a local effect does not exclude a parameter from sensitivity analysis.
Full-stage activity is explicitly unassessed. Optional hierarchical object draws use common random numbers across policies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from smr_dc_learning.integrated import ROOT, outputs, runner, schema
from smr_dc_learning.integrated import evaluator as ev
from smr_dc_learning.integrated.ledgers import APPLICABILITY_FIELDS, SOLVER_QUALITY_FIELDS
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated import priors as pr
from smr_dc_learning.integrated import solver as sv
from smr_dc_learning.integrated import uncertainty_inputs as ui
from smr_dc_learning.integrated.candidates import MODULE_CAPACITY_BASIS
from smr_dc_learning.integrated.experiments import _guarded_outputs, _iter_job_results, _write_execution_failure

SUCCESS_DEFAULT = "commercialization_success_no_project_support"
MC_GENERATED_OUTPUTS = (
    "resolved_priors.csv", "draws.csv", "draw_parameters.csv", "scope_activity.csv",
    "parameter_activity.csv", "policy_provenance.csv", "draw_results.csv",
    "policy_comparison_quantiles.csv", "policy_success_probability.csv", "policy_event_probability.csv",
    "policy_observation_coverage.csv", "metric_classification.csv", "sensitivity_rank.csv",
    "sensitivity_by_group.csv", "sensitivity_diagnostics.csv", "policy_paired_comparison.csv",
    "convergence_diagnostics.csv", "mc_meta.json", "execution_failure.json", "resource_usage.json",
)


def convergence_diagnostics(results: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Nested-sample stability diagnostic, not an IID confidence guarantee for LHS.

    The half-sample check is necessary, not sufficient: multiple independent seeds
    and structural cases are still needed before interpreting precision as evidence.
    """
    cfg = cfg or {}
    metrics = cfg.get("metrics", ["envelope_gw_last", "realized_anchor_demand_gw_last", "existing_load_replaced_gw_last"])
    minimum = int(cfg.get("min_draws", 128))
    tolerance = float(cfg.get("relative_tolerance", .05))
    absolute = float(cfg.get("absolute_tolerance", .01))
    rows = []
    sampled = results[results.draw_id > 0]
    for case, group in sampled.groupby("policy_case"):
        group = group.sort_values("draw_id")
        for metric in metrics:
            values = pd.to_numeric(group.get(metric, pd.Series(index=group.index, dtype=float)), errors="coerce")
            complete = group.run_status.eq("completed") & values.notna() & np.isfinite(values)
            n = int(complete.sum())
            changes = []
            if n == len(group) and n >= 4:
                first = values.iloc[:n // 2]
                for statistic in ("mean", "p10", "p50", "p90"):
                    full = values.mean() if statistic == "mean" else values.quantile(int(statistic[1:]) / 100)
                    half = first.mean() if statistic == "mean" else first.quantile(int(statistic[1:]) / 100)
                    changes.append(abs(full - half) / max(absolute, abs(full)))
            error = max(changes) if changes else np.nan
            status = ("failed_or_missing_draws" if n != len(group) else "insufficient_draws" if n < minimum
                      else "stable_nested_sample_only" if error <= tolerance else "unstable")
            rows.append(dict(policy_case=case, metric=metric, n_attempted=len(group), n_complete=n, minimum_draws=minimum,
                             max_relative_statistic_change=error, tolerance=tolerance, status=status,
                             interpretation="numerical stability within assumed distribution; not empirical validity"))
    return pd.DataFrame(rows)


def make_draws(priors_csv: Path, n: int, seed: int, sampler: str, correlation_case: str, structural_keys: list[str] | None = None) -> pd.DataFrame:
    table = pr.PriorTable.from_csv(priors_csv)
    draws = table.sample(n, seed, sampler, correlation_case)
    if structural_keys:
        draws = table.apply_overrides(draws, structural_keys)
    return draws


def draw_dict(row: pd.Series) -> dict:
    out = {k: v if k == "_object_draws" else float(v) for k, v in row.items() if k not in ("draw_id", "draw_kind")}
    if "draw_id" in row:
        out["_draw_id"] = int(row["draw_id"])
    return out


def _failed_result(draw_id: int, policy_id: str, exc: Exception) -> dict:
    return dict(draw_id=int(draw_id), policy_case=policy_id, run_status="failed",
                error_type=type(exc).__name__, error_message=str(exc))


# ---------------------------------------------------------------------------------------------------------------
# screening stage
# ---------------------------------------------------------------------------------------------------------------
def screen_draw(cfg: dict, tables: dict, draw: dict, policy_id: str, year: int, overrides: dict | None, policy_cases: dict) -> dict:
    data, state = runner.build_run(cfg, tables, policy_id=policy_id, overrides=overrides, draw=draw, policy_cases=policy_cases,
                                   **tables.get("run_selection", {}))
    params = data.params
    deflator = params.deflator(state.dollar_year)
    cy = data.cluster_frame(year, 1)
    edges = data.edges[data.edges.delivery_tier.isin(params.allowed_tiers)] if params.spatial_constraints else data.edges
    proj = ev.evaluate_projects(data.sites, edges, cy, params, {d: state.factory_cost(d) * deflator for d in state.sets},
                                {d: state.onsite_cost(d, 1) * deflator for d in state.sets}, year, demand_basis="delivery_year")
    feas = proj[proj.feasible]
    fin = proj[proj.finance_eligible]
    screen_col = ev.screening_demand_column(cy, params, "delivery_year")
    wf = ev.screening_waterfall(proj, cy, screen_col).set_index("stage").mw
    # The eligibility metrics count the screened demand column (SMR-serviceable load by default; the full envelope
    # when exports are allowed or the scope is ``envelope``). Recorded so results of different columns are not mixed.
    return dict(policy_case=policy_id, year=year, screening_demand_column=screen_col, n_feasible=int(len(feas)), n_price_eligible=int(proj.price_eligible.sum()), n_finance_eligible=int(len(fin)),
                envelope_gw=float(wf["envelope_at_year"] / 1000.0), smr_serviceable_gw=float(wf["smr_serviceable_at_year"] / 1000.0),
                delivery_eligible_gw=float(wf["delivery_eligible"] / 1000.0),
                price_eligible_gw=float(wf["price_eligible"] / 1000.0), finance_eligible_demand_gw=float(wf["finance_eligible"] / 1000.0),
                best_margin_usd_per_mwh=float(feas.buyer_margin_usd_per_mwh.max()) if len(feas) else np.nan,
                median_margin_usd_per_mwh=float(feas.buyer_margin_usd_per_mwh.median()) if len(feas) else np.nan,
                median_ppa_cost_recovery_usd_per_mwh=float(feas.ppa_cost_recovery_usd_per_mwh.median()) if len(feas) else np.nan,
                opportunity_modules_overlapping=int(fin.packs.sum()) if len(fin) else 0,
                capacity_count_basis=MODULE_CAPACITY_BASIS,
                # Legacy output name retained as an alias; its count is individual modules.
                opportunity_packs_overlapping=int(fin.packs.sum()) if len(fin) else 0,
                n_clusters_finance_eligible=int(fin.cluster_id.nunique()) if len(fin) else 0,
                interpretation="diagnostic opportunity bound; excludes joint bridge investment and cohort adoption decisions")


def _screen_job(args):
    cfg, tables, draw_row, policy_id, year, overrides, policy_cases = args
    try:
        out = screen_draw(cfg, tables, draw_dict(draw_row), policy_id, year, overrides, policy_cases)
        out.update(draw_id=int(draw_row["draw_id"]), run_status="completed")
    except MemoryError:
        raise
    except Exception as exc:
        out = _failed_result(draw_row["draw_id"], policy_id, exc)
        out["year"] = year
    return out


# ---------------------------------------------------------------------------------------------------------------
# full-model stage
# ---------------------------------------------------------------------------------------------------------------
def _full_job(args):
    # Keep the existing eight-field dispatch contract when recovery is disabled.
    cfg, tables, draw_row, policy_id, overrides, out_dir, policy_cases, threads = args[:8]
    checkpoint_root = args[8] if len(args) == 9 else None
    t0 = time.time()
    try:
        draw = draw_dict(draw_row)
        ov = dict(overrides or {})
        ov["solver"] = dict(ov.get("solver", {}), threads=int(threads))
        run_id = f"draw{int(draw_row['draw_id']):04d}_{policy_id}"
        checkpoint_options = {}
        if checkpoint_root is not None:
            token = hashlib.sha256(run_id.encode()).hexdigest()[:20]
            checkpoint_dir = Path(checkpoint_root) / token
            manifest = checkpoint_dir / "checkpoint.json"
            checkpoint_options = dict(checkpoint_dir=checkpoint_dir,
                                      resume=manifest.exists() or manifest.is_symlink())
        res = runner.run_case(cfg, tables, run_id=run_id, out_dir=Path(out_dir) / run_id, policy_id=policy_id,
                              overrides=ov, draw=draw, write=True, policy_cases=policy_cases,
                              **tables.get("run_selection", {}), **checkpoint_options)
        head = {k: v for k, v in res["headline"].items() if not isinstance(v, (dict, list))}
        head.update(draw_id=int(draw_row["draw_id"]), policy_case=policy_id, run_status="completed")
    except MemoryError:
        raise
    except Exception as exc:
        head = _failed_result(draw_row["draw_id"], policy_id, exc)
    head["wall_s"] = round(time.time() - t0, 1)
    return head


# ---------------------------------------------------------------------------------------------------------------
# activity check
# ---------------------------------------------------------------------------------------------------------------
SCREEN_METRICS = ("finance_eligible_demand_gw", "n_finance_eligible", "median_ppa_cost_recovery_usd_per_mwh", "envelope_gw", "best_margin_usd_per_mwh")


def parameter_activity(cfg: dict, tables: dict, priors: pr.PriorTable, policy_id: str, year: int, overrides: dict | None, policy_cases: dict,
                       stage: str = "screening", enabled: bool = True) -> pd.DataFrame:
    """Policy-specific local evidence, never proof of global inactivity or a surrogate full-model activity test."""
    if stage not in ("screening", "full"):
        raise ValueError(f"unknown MC stage {stage!r}")
    base = priors.central()
    context = json.dumps(dict(model=cfg.get("model", {}), overrides=overrides or {}), sort_keys=True, default=str)
    ref, reference_error = {}, ""
    if enabled and stage == "screening":
        try:
            ref = screen_draw(cfg, tables, base, policy_id, year, overrides, policy_cases)
        except MemoryError:
            raise
        except Exception as exc:
            reference_error = f"{type(exc).__name__}: {exc}"
    rows = []
    for r in priors.priors.itertuples(index=False):
        deltas, changed, errors = {}, [], [reference_error] if reference_error else []
        tested = enabled and stage == "screening" and not reference_error
        if tested:
            for q in ("p05", "p95"):
                d = dict(base); d[r.parameter_id] = float(getattr(r, q))
                try:
                    res = screen_draw(cfg, tables, d, policy_id, year, overrides, policy_cases)
                except MemoryError:
                    raise
                except Exception as exc:
                    errors.append(f"{q}: {type(exc).__name__}: {exc}")
                    continue
                for mtr in SCREEN_METRICS:
                    a, b = ref.get(mtr), res.get(mtr)
                    observed_a, observed_b = pd.notna(a), pd.notna(b)
                    changed_observation = observed_a != observed_b
                    delta = float(b) - float(a) if observed_a and observed_b else np.nan
                    deltas[f"{mtr}_{q}"] = delta
                    deltas[f"{mtr}_{q}_observation_changed"] = bool(changed_observation)
                    if changed_observation or (np.isfinite(delta) and abs(delta) > 1e-9):
                        changed.append(mtr)
        active = bool(changed) if tested and not errors else (True if changed else pd.NA)
        status = "observed_active" if changed else ("failed" if errors else "no_effect_observed" if tested else "unassessed")
        reason = {"observed_active": "local p05/p95 perturbation changes a metric or its observation status",
                  "no_effect_observed": "no effect at the median background; interactions and other backgrounds remain untested",
                  "unassessed": "full-stage activity has not been tested" if stage == "full" else "activity checking disabled",
                  "failed": "; ".join(errors)}[status]
        rows.append(dict(parameter_id=r.parameter_id, correlation_group=r.correlation_group, policy_case=policy_id,
                         stage=stage, screening_year=year if stage == "screening" else None, active=active,
                         activity_status=status, eligible_for_sensitivity=True, reason=reason,
                         target_metrics=json.dumps(list(SCREEN_METRICS) if stage == "screening" else []),
                         changed_metrics=json.dumps(sorted(set(changed))), structural_context=context, **deltas))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------------
def runtime_priors(cfg: dict, mc: dict, built_csv: Path, *, root: Path = ROOT) -> tuple[pr.PriorTable, dict]:
    """Resolve current config priors; a custom CSV/subset must be explicitly selected.

    The prepared CSV is provenance, not an implicit override of a newer model
    configuration. ``prior_source: csv`` retains deliberate custom distributions;
    ``parameter_ids`` declares an intentional subset in either source mode.
    """
    uncertainty = cfg.get("uncertainty", {})
    source = Path(root) / uncertainty.get("priors_config", "config/integrated/priors.yaml")
    raw = P.load_yaml(source)
    additions = copy.deepcopy(uncertainty.get("additional_priors", []))
    replacements = {row["parameter_id"]: row for row in additions}
    raw["priors"] = [replacements.pop(row["parameter_id"], row) for row in raw["priors"]] + list(replacements.values())
    raw.setdefault("correlation_groups", {}).update(uncertainty.get("correlation_groups", {}))
    active = pr.PriorTable.from_mapping(raw)
    built_csv = Path(built_csv)
    built = pr.PriorTable.from_csv(built_csv) if built_csv.exists() else None
    active_ids = set(active.priors.parameter_id)
    built_ids = set(built.priors.parameter_id) if built is not None else set()
    mode = mc.get("prior_source", "config")
    if mode not in {"config", "csv"}:
        raise ValueError("prior_source must be 'config' or 'csv'")
    selected = mc.get("parameter_ids")
    if mode == "csv":
        if built is None:
            raise ValueError(f"custom prior_source='csv' requires {built_csv}")
        if selected is None and active_ids - built_ids:
            raise ValueError("custom prior CSV is missing active parameters; declare an intentional subset with "
                             f"parameter_ids or refresh the CSV: {sorted(active_ids - built_ids)}")
        active = built
    if selected is not None:
        if (not isinstance(selected, list) or not selected or any(not isinstance(pid, str) for pid in selected)
                or len(selected) != len(set(selected))):
            raise ValueError("parameter_ids must be a nonempty list of unique parameter IDs")
        missing = set(selected) - set(active.priors.parameter_id)
        if missing:
            raise ValueError(f"selected parameter_ids absent from {mode} priors: {sorted(missing)}")
        active.priors = active.priors.set_index("parameter_id").loc[selected].reset_index()
    provenance = dict(prior_source=mode, config_priors_path=str(source), config_priors_sha256=schema.sha256_of(source),
                      built_priors_path=str(built_csv), built_priors_sha256=schema.sha256_of(built_csv),
                      missing_from_built_csv=sorted(active_ids - built_ids), extra_in_built_csv=sorted(built_ids - active_ids),
                      selected_parameter_ids=list(active.priors.parameter_id), additional_priors=additions,
                      correlation_group_overrides=uncertainty.get("correlation_groups", {}))
    return active, provenance


def validate_policy_cases(mc: dict) -> dict:
    """Resolve policy IDs before creating outputs or generating any draws."""
    definitions = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    cases = list(mc.get("policy_cases", ["P0_48e"]))
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("policy_cases must be nonempty and unique")
    unknown = [case for case in cases if case not in definitions]
    if unknown:
        raise ValueError(f"unknown MC policy cases: {unknown}")
    return definitions


def run_monte_carlo(cfg: dict, mc: dict, tables: dict, out_dir: Path, *, overrides: dict | None = None, stage: str | None = None,
                    n_draws: int | None = None, workers: int | None = None, log=print, activity: bool = True,
                    execute_jobs=None, annual_checkpoints: bool = False) -> dict[str, pd.DataFrame]:
    if annual_checkpoints and (stage or mc.get("stage", "screening")) != "full":
        raise ValueError("annual checkpoints require the full Monte Carlo stage")
    # Same check build_params makes for every draw; done once here so that a misspelt override refuses the run
    # instead of being caught per draw and recorded as a failed draw.
    P.validate_override_keys(cfg["model"], overrides or {})
    active = P._deep_update(copy.deepcopy(cfg["model"]), overrides or {})
    P.validate_active_model_config(active)
    policy_cases = validate_policy_cases(mc)
    with _guarded_outputs(active.get("solver", {}), Path(out_dir), MC_GENERATED_OUTPUTS) as guard:
        result = _run_monte_carlo(cfg, mc, tables, out_dir, overrides=overrides, stage=stage,
                                 n_draws=n_draws, workers=workers, log=log, activity=activity,
                                 execute_jobs=execute_jobs, guard=guard, policy_cases=policy_cases,
                                 annual_checkpoints=annual_checkpoints)
    (Path(out_dir) / "execution_failure.json").unlink(missing_ok=True)
    return result


def _run_monte_carlo(cfg, mc, tables, out_dir, *, overrides, stage, n_draws, workers, log,
                     activity, execute_jobs, guard, policy_cases, annual_checkpoints=False):
    active = P._deep_update(copy.deepcopy(cfg["model"]), overrides or {})
    P.validate_active_model_config(active)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = stage or mc.get("stage", "screening")
    if stage not in ("screening", "full"):
        raise ValueError(f"unknown MC stage {stage!r}")
    n = int(mc["n_draws"] if n_draws is None else n_draws)
    if n < 1:
        raise ValueError("n_draws must be positive")
    # The configured budget is provisional and applies to either stage's process fan-out.
    fixed_threads = mc.get("solver_threads")
    settings = active.get("solver", {})
    workers, threads = sv.size_fan_out(
        int(mc.get("workers", 1) if workers is None else workers),
        memory_gb_per_worker=settings.get("run_memory_gb"),
        threads=None if fixed_threads is None else int(fixed_threads),
        memory_fraction=settings.get("memory_fraction", 0.8), reserve_gb=settings.get("memory_reserve_gb", 100.0),
        memory_limit_gb=settings.get("memory_limit_gb", 400.0),
        solves_per_worker=sv.concurrent_window_solves(active) if stage == "full" else 1)
    source_hashes = outputs.source_hashes(ROOT)
    priors_csv = Path(tables["dir"]) / "uncertainty_priors.csv"
    corr = str(mc.get("correlation_case", "moderate"))
    table, prior_provenance = runtime_priors(cfg, mc, priors_csv)
    resolved_priors = out_dir / "resolved_priors.csv"
    table.to_frame().to_csv(resolved_priors, index=False)
    priors_hash = schema.sha256_of(resolved_priors)
    draws = table.sample(n, int(mc["seed"]), mc.get("sampler", "latin_hypercube"), corr)
    draws.to_csv(out_dir / "draws.csv", index=False)
    parameters = draws.melt(id_vars=["draw_id", "draw_kind"], var_name="parameter_id", value_name="value")
    parameters = parameters.assign(level="national", object_type="national", object_id="national", region_id="national")
    parameters = parameters.merge(table.parameter_provenance(), on="parameter_id", validate="many_to_one")
    hierarchy = mc.get("hierarchical") or {}
    if hierarchy.get("enabled", False):
        objects = hierarchy.get("objects", tables.get("uncertainty_objects"))
        if objects is None:
            raise ValueError("hierarchical MC requires explicit objects or tables['uncertainty_objects']")
        parameters = table.sample_hierarchical(n, int(mc["seed"]), pd.DataFrame(objects),
            variance_shares=hierarchy.get("variance_shares"), sampler=mc.get("sampler", "latin_hypercube"), correlation_case=corr)
    parameters.to_csv(out_dir / "draw_parameters.csv", index=False)
    job_draws = draws.copy()
    if hierarchy.get("enabled", False):
        object_rows = {int(i): g.to_dict("records") for i, g in parameters[parameters.level == "object"].groupby("draw_id")}
        job_draws["_object_draws"] = job_draws.draw_id.map(lambda i: object_rows.get(int(i), []))
    cases = list(mc.get("policy_cases", ["P0_48e"]))
    scope_act = ui.scope_activity({}).assign(value=pd.Series(dtype=float), draw_id=pd.Series(dtype=int),
        draw_kind=pd.Series(dtype=str), policy_case=pd.Series(dtype=str), stage=pd.Series(dtype=str), run_status=pd.Series(dtype=str))
    scope_file = "scope_activity.csv" if hierarchy.get("enabled", False) else None
    if scope_file:
        scope_frames = []
        for _, draw_row in job_draws.iterrows():
            payload = draw_dict(draw_row)
            try:
                audit = ui.scope_activity(payload)
                audit["value"] = [r["value"] for r in payload["_object_draws"]]
            except (ValueError, TypeError) as exc:
                # A malformed scope remains a failed draw; its diagnostic must not abort the other jobs.
                audit = pd.DataFrame(payload["_object_draws"]).reindex(columns=["parameter_id", "object_type", "object_id", "region_id", "value"])
                audit = audit.assign(supported=False, active=False, activity_status="invalid_object_draw", reason=f"{type(exc).__name__}: {exc}")
            scope_frames.append(audit.assign(draw_id=int(draw_row.draw_id), draw_kind=draw_row.draw_kind))
        scope_act = pd.concat(scope_frames, ignore_index=True).merge(pd.DataFrame({"policy_case": cases}), how="cross")
        scope_act["active"] = scope_act.active.astype("boolean")
        scope_act = scope_act.assign(stage=stage, run_status="pending")
        scope_act.to_csv(out_dir / scope_file, index=False)
    year = int(mc.get("screening_year", cfg["model"]["start_year"] + 5))
    act = pd.concat([parameter_activity(cfg, tables, table, c, year, overrides, policy_cases, stage, enabled=activity)
                     for c in cases], ignore_index=True)
    act.to_csv(out_dir / "parameter_activity.csv", index=False)
    eligible_params = {c: list(act.loc[act.policy_case.eq(c) & act.eligible_for_sensitivity, "parameter_id"]) for c in cases}
    observed_active = act.active.astype("boolean").fillna(False)
    active_params = {c: list(act.loc[act.policy_case.eq(c) & observed_active, "parameter_id"]) for c in cases}
    parameters_hash = schema.sha256_of(out_dir / "draw_parameters.csv")
    policy_provenance = pd.DataFrame([dict(policy_case=c, stage=stage, planner="central" if stage == "full" else "screening",
        policy_definition=json.dumps(policy_cases[c].to_dict() if c in policy_cases else None, sort_keys=True),
        structural_context=json.dumps(dict(config=cfg, overrides=overrides or {}), sort_keys=True, default=str),
        draw_parameters_file="draw_parameters.csv", draw_parameters_sha256=parameters_hash,
        scope_activity_file=scope_file,
        priors_sha256=priors_hash, priors_file=resolved_priors.name,
        prior_provenance=json.dumps(prior_provenance, sort_keys=True),
        activity_scope="local_screening_only" if activity and stage == "screening" else "unassessed")
        for c in cases])
    policy_provenance.to_csv(out_dir / "policy_provenance.csv", index=False)
    rows = []
    t0 = time.time()
    if stage == "screening":
        jobs = [(cfg, tables, job_draws.iloc[i], c, year, overrides, policy_cases) for i in range(len(draws)) for c in cases]
        worker = _screen_job
    else:
        jobs = [(cfg, tables, job_draws.iloc[i], c, overrides, out_dir / "runs", policy_cases, threads) for i in range(len(draws)) for c in cases]
        if annual_checkpoints:
            jobs = [(*job, out_dir / ".checkpoints") for job in jobs]
        worker = _full_job
    try:
        if execute_jobs is not None:
            rows = execute_jobs(worker, jobs, workers, log)
        else:
            def failed(job, exc):
                return _failed_result(job[2]["draw_id"], job[3], exc)

            for k, row in enumerate(_iter_job_results(worker, jobs, workers, guard, on_error=failed,
                                                     executor_factory=ProcessPoolExecutor)):
                rows.append(row)
                if log and (stage == "full" or (k + 1) % 50 == 0):
                    log(f"{stage} run {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
    except BaseException as exc:
        _write_execution_failure(out_dir, rows, "draw_results.csv", exc, len(jobs))
        raise
    results = pd.DataFrame(rows).sort_values(["policy_case", "draw_id"]).reset_index(drop=True)
    results.to_csv(out_dir / "draw_results.csv", index=False)
    if scope_file:
        scope_act = scope_act.drop(columns="run_status").merge(results[["policy_case", "draw_id", "run_status"]],
            on=["policy_case", "draw_id"], how="left", validate="many_to_one")
        scope_act.to_csv(out_dir / scope_file, index=False)
    summary = summarize(results, draws, dict(mc, stage=stage), eligible_params, table)
    summary["convergence_diagnostics"] = convergence_diagnostics(results, mc.get("convergence"))
    for name, df in summary.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    source_hashes_after = outputs.source_hashes(ROOT)
    json.dump(dict(stage=stage, n_draws=n, policy_cases=cases, seed=int(mc["seed"]), sampler=mc.get("sampler"), correlation_case=corr, workers=workers,
                   solver_threads=threads, annual_checkpoints=annual_checkpoints,
                   screening_year=year, wall_seconds=round(time.time() - t0, 1), overrides=overrides or {},
                   common_random_numbers=True, active_parameters=sorted({p for ps in active_params.values() for p in ps}),
                   active_parameters_by_policy=active_params, sensitivity_parameters_by_policy=eligible_params,
                   activity_scope="local_screening_only" if activity and stage == "screening" else "unassessed",
                   sensitivity_scope="national_scalars; object effects are not separately ranked",
                   hierarchical_enabled=bool(hierarchy.get("enabled", False)),
                   scope_activity_file=scope_file, scope_activity_sha256=schema.sha256_of(out_dir / scope_file) if scope_file else None,
                   hierarchical_variance_shares=hierarchy.get("variance_shares", {"national": 1.0, "region": 0.0, "object": 0.0}),
                   n_failed=int(results.run_status.eq("failed").sum()), priors_sha256=priors_hash,
                   priors_file=resolved_priors.name, prior_provenance=prior_provenance,
                   draw_parameters_sha256=parameters_hash, source_sha256=source_hashes,
                   source_changed_during_run=[p for p in source_hashes.keys() | source_hashes_after.keys() if source_hashes.get(p) != source_hashes_after.get(p)]),
              open(out_dir / "mc_meta.json", "w"), indent=2)
    return dict(results=results, draws=draws, parameter_activity=act, draw_parameters=parameters,
                policy_provenance=policy_provenance, scope_activity=scope_act, **summary)


def _metric_types(results: pd.DataFrame, mc: dict) -> dict[str, str]:
    kinds = dict(mc.get("metric_types", {}))
    metadata = {"draw_id", "policy_case", "year", "wall_s", "run_status", "error_type", "error_message",
                "cost_basis_year", "support_sunset_year", "cost_pv_base_year", "resource_cost_includes_penalties"} | SOLVER_QUALITY_FIELDS | APPLICABILITY_FIELDS
    for name in results:
        if name in metadata or name in kinds:
            continue
        values = results[name].dropna()
        if name.endswith("_observed") or name.startswith("observed_"):
            kinds[name] = "observation"
        elif (name == mc.get("success_metric", SUCCESS_DEFAULT)
              or name.startswith(("commercialization_success_", "post_sunset_commercialization_success_"))
              or pd.api.types.is_bool_dtype(results[name]) or (len(values) and values.map(lambda v: isinstance(v, (bool, np.bool_))).all())):
            kinds[name] = "event"
        elif pd.api.types.is_numeric_dtype(results[name]):
            kinds[name] = "continuous"
    if mc.get("stage") == "full":
        kinds.setdefault(mc.get("success_metric", SUCCESS_DEFAULT), "event")
    if set(kinds.values()) - {"continuous", "event", "observation"}:
        raise ValueError("metric_types must be continuous, event or observation")
    return kinds


def _not_applicable(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Only an explicit completed-run applicability flag removes an event from its domain.

    Missing flags (including legacy outputs and failed draws) remain unknown,
    and stay in the potential event population rather than being discarded.
    """
    flag = frame.get(metric + "_applicable", pd.Series(True, index=frame.index))
    return frame.run_status.eq("completed") & flag.map(
        lambda value: value is False or isinstance(value, (bool, np.bool_)) and not value
        or isinstance(value, str) and value.strip().lower() == "false")


def _metric_values(frame: pd.DataFrame, metric: str, kind: str) -> pd.Series:
    values = frame.get(metric, pd.Series(np.nan, index=frame.index))
    if kind in ("event", "observation"):
        def event(v):
            if pd.isna(v):
                return np.nan
            if isinstance(v, str):
                v = {"true": 1, "false": 0, "1": 1, "0": 0}.get(v.strip().lower(), v)
            if v not in (0, 1, False, True):
                raise ValueError(f"{metric}: expected boolean event, got {v!r}")
            return float(v)
        values = values.map(event).astype(float)
    else:
        values = pd.to_numeric(values, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    return values.where(frame.run_status.eq("completed") & ~_not_applicable(frame, metric))


def _observation_counts(frame: pd.DataFrame, values: pd.Series, not_applicable: pd.Series) -> dict:
    return dict(n_draws=len(frame), n_observed=int(values.notna().sum()),
                n_not_applicable=int(not_applicable.sum()), n_applicable_draws=int((~not_applicable).sum()),
                n_unobserved=int((frame.run_status.eq("completed") & values.isna() & ~not_applicable).sum()),
                n_failed=int(frame.run_status.eq("failed").sum()),
                n_missing_results=int(frame.run_status.eq("missing_result").sum()))


def _event_statistics(values: pd.Series) -> dict:
    planned = len(values)
    values = values.dropna()
    n, k = len(values), int(values.sum())
    prob = k / n if n else np.nan
    lo = hi = np.nan
    if n:
        z = float(stats.norm.ppf(0.975))
        denom = 1 + z ** 2 / n
        center = (prob + z ** 2 / (2 * n)) / denom
        half = z * np.sqrt(prob * (1 - prob) / n + z ** 2 / (4 * n ** 2)) / denom
        lo, hi = max(0.0, center - half), min(1.0, center + half)
    return dict(n_true=k, n_false=n - k, success_probability=prob,
                success_probability_all_draws=prob if n == planned else np.nan,
                observation_fraction=n / planned if planned else np.nan,
                probability_conditional_on_observation=n < planned,
                estimate_basis="no_observed_outcomes" if not n else
                               "conditional_on_observed_draws" if n < planned else "all_planned_draws_observed",
                all_draws_probability_lower_bound=k / planned if planned else np.nan,
                all_draws_probability_upper_bound=(k + planned - n) / planned if planned else np.nan,
                mc_standard_error=float(np.sqrt(prob * (1 - prob) / n)) if n else np.nan,
                ci95_low=lo, ci95_high=hi, interval_method="wilson_observed_draws",
                uncertainty_scope="descriptive binomial approximation; dependence from LHS is not adjusted")


def summarize(results: pd.DataFrame, draws: pd.DataFrame, mc: dict,
              active_params: list[str] | dict[str, list[str]], table: pr.PriorTable) -> dict[str, pd.DataFrame]:
    """Summarize planned sampled draws; the median reference never enters MC denominators.

    Event rates condition on observed outcomes. Missing horizons, failed jobs and missing result rows are separate;
    none is silently interpreted as an unsuccessful event. Quantiles use only continuous observed values.
    """
    qs = list(mc.get("quantiles", [0.1, 0.5, 0.9]))
    cases = list(dict.fromkeys([*mc.get("policy_cases", []), *results.policy_case.unique()]))
    ids = draws.loc[draws.draw_id > 0, "draw_id"].tolist()
    if len(set(ids)) != len(ids) or results.duplicated(["policy_case", "draw_id"]).any():
        raise ValueError("draw and policy result identities must be unique")
    sampled = results[results.draw_id > 0].copy()
    if not sampled.draw_id.isin(ids).all():
        raise ValueError("results contain draws absent from the planned draw table")
    if "run_status" not in sampled:
        sampled["run_status"] = "completed"
    if not sampled.run_status.isin(["completed", "failed", "missing_result"]).all():
        raise ValueError("unknown or missing run_status")
    index = pd.MultiIndex.from_product([cases, ids], names=["policy_case", "draw_id"])
    sampled = sampled.set_index(["policy_case", "draw_id"]).reindex(index).reset_index()
    sampled["run_status"] = sampled.run_status.fillna("missing_result")
    kinds = _metric_types(results, mc)
    rows, events, coverage = [], [], []
    for case, g in sampled.groupby("policy_case", sort=False):
        for metric, kind in kinds.items():
            values = _metric_values(g, metric, kind)
            not_applicable = _not_applicable(g, metric)
            counts = _observation_counts(g, values, not_applicable)
            obs = values.dropna()
            row = dict(policy_case=case, metric=metric, metric_type=kind, **counts)
            if kind == "continuous":
                row.update(mean=float(obs.mean()), mc_se_mean=float(obs.std(ddof=1) / np.sqrt(len(obs))) if len(obs) > 1 else np.nan)
                row.update({f"p{int(round(q * 100)):02d}": float(obs.quantile(q)) if len(obs) else np.nan for q in qs})
                rows.append(row)
            elif kind == "event":
                event = _event_statistics(values[~not_applicable])
                event.update(
                    probability_denominator="draws_not_known_inapplicable",
                    probability_conditional_on_applicability=bool(not_applicable.any()),
                    success_probability_applicable_draws=event["success_probability_all_draws"],
                    applicable_draws_probability_lower_bound=event["all_draws_probability_lower_bound"],
                    applicable_draws_probability_upper_bound=event["all_draws_probability_upper_bound"],
                    applicable_observation_fraction=event["observation_fraction"],
                    observation_fraction=counts["n_observed"] / counts["n_draws"] if counts["n_draws"] else np.nan,
                )
                if not_applicable.any():
                    # A probability over all planned draws is undefined when
                    # the event itself does not apply to part of that set.
                    for name in ("success_probability_all_draws", "all_draws_probability_lower_bound", "all_draws_probability_upper_bound"):
                        event[name] = np.nan
                    event["estimate_basis"] = ("structurally_not_applicable" if not counts["n_applicable_draws"] else
                        "no_observed_applicable_outcomes" if not counts["n_observed"] else
                        "conditional_on_observed_applicable_draws" if counts["n_observed"] < counts["n_applicable_draws"] else
                        "all_applicable_draws_observed")
                events.append(dict(row, success_metric=metric, **event))
            else:
                coverage.append(dict(row, n_true=int(obs.sum()), n_false=int(len(obs) - obs.sum()),
                                     observed_fraction=float(obs.mean()) if len(obs) else np.nan))
    count_columns = ["n_draws", "n_observed", "n_unobserved", "n_failed", "n_missing_results", "n_not_applicable", "n_applicable_draws"]
    quant = pd.DataFrame(rows, columns=["policy_case", "metric", "metric_type", *count_columns, "mean", "mc_se_mean",
                                       *[f"p{int(round(q * 100)):02d}" for q in qs]])
    event_frame = pd.DataFrame(events, columns=["policy_case", "metric", "metric_type", *count_columns, "success_metric", "n_true", "n_false",
                                              "success_probability", "success_probability_all_draws", "observation_fraction",
                                              "probability_conditional_on_observation", "estimate_basis",
                                              "all_draws_probability_lower_bound", "all_draws_probability_upper_bound",
                                              "probability_denominator", "probability_conditional_on_applicability",
                                              "success_probability_applicable_draws", "applicable_observation_fraction",
                                              "applicable_draws_probability_lower_bound", "applicable_draws_probability_upper_bound",
                                              "mc_standard_error", "ci95_low", "ci95_high", "interval_method", "uncertainty_scope"])
    success_metric = mc.get("success_metric", SUCCESS_DEFAULT)
    num = [m for m, kind in kinds.items() if kind == "continuous"]
    target = mc.get("sensitivity_target") or (success_metric if success_metric in kinds else
             "finance_eligible_demand_gw" if "finance_eligible_demand_gw" in num else num[0] if num else None)
    if target is not None and (target not in kinds or kinds[target] == "observation"):
        raise ValueError("sensitivity_target must name a continuous outcome or event")
    sens, comp, diagnostics = [], [], []
    groups = dict(zip(table.priors.parameter_id, table.priors.correlation_group))
    if target is not None:
        for case, g in sampled.groupby("policy_case", sort=False):
            m = g.merge(draws, on="draw_id", validate="one_to_one")
            y = _metric_values(m, target, kinds[target])
            candidates = active_params.get(case, []) if isinstance(active_params, dict) else active_params
            for pid in candidates:
                x = pd.to_numeric(m[pid], errors="coerce").astype(float)
                ok = np.isfinite(x) & y.notna()
                status = "ranked"
                if ok.sum() < 2:
                    status = "insufficient_observations"
                elif x[ok].nunique() < 2:
                    status = "constant_input_in_observed_draws"
                elif y[ok].nunique() < 2:
                    status = "constant_target_in_observed_draws"
                diagnostics.append(dict(policy_case=case, stage=mc.get("stage", "unspecified"), target=target,
                                        parameter_id=pid, status=status, n_observed=int(ok.sum()), n_draws=len(g)))
                if status != "ranked":
                    continue
                rho, pval = stats.spearmanr(x[ok], y[ok])
                if np.isfinite(rho):
                    sens.append(dict(policy_case=case, target=target, parameter_id=pid, correlation_group=groups.get(pid),
                                     n_observed=int(ok.sum()), spearman_rho=float(rho), p_value=float(pval), abs_rho=abs(float(rho))))
        base = sampled[sampled.policy_case == cases[0]].set_index("draw_id")
        base_values = _metric_values(base, target, kinds[target])
        for case in cases[1:]:
            other = sampled[sampled.policy_case == case].set_index("draw_id")
            diff = (_metric_values(other, target, kinds[target]) - base_values).dropna()
            failed = base.run_status.eq("failed") | other.run_status.eq("failed")
            missing = base.run_status.eq("missing_result") | other.run_status.eq("missing_result")
            inapplicable = (_not_applicable(base, target) | _not_applicable(other, target)) & ~failed & ~missing
            comp.append(dict(reference_case=cases[0], policy_case=case, metric=target,
                             mean_difference=float(diff.mean()) if len(diff) else np.nan,
                             p10_difference=float(diff.quantile(0.1)) if len(diff) else np.nan,
                             p90_difference=float(diff.quantile(0.9)) if len(diff) else np.nan,
                             share_improved=float((diff > 0).mean()) if len(diff) else np.nan,
                             n_paired=len(diff), n_draws=len(ids), n_failed_pairs=int(failed.sum()),
                             n_missing_pairs=int((missing & ~failed).sum()),
                             n_not_applicable_pairs=int(inapplicable.sum()),
                             n_unobserved_pairs=int((~failed & ~missing & ~inapplicable).sum() - len(diff))))
    sens = pd.DataFrame(sens, columns=["policy_case", "target", "parameter_id", "correlation_group", "n_observed", "spearman_rho", "p_value", "abs_rho"])
    grouped = pd.DataFrame(columns=["policy_case", "correlation_group", "mean_abs_rho", "n_parameters", "rank"])
    if len(sens):
        sens["rank"] = sens.groupby("policy_case").abs_rho.rank(ascending=False, method="min").astype(int)
        sens = sens.sort_values(["policy_case", "rank"])
        grouped = sens.groupby(["policy_case", "correlation_group"], as_index=False).agg(mean_abs_rho=("abs_rho", "mean"), n_parameters=("parameter_id", "size"))
        grouped["rank"] = grouped.groupby("policy_case").mean_abs_rho.rank(ascending=False, method="min").astype(int)
    else:
        sens["rank"] = pd.Series(dtype=int)
    return dict(policy_comparison_quantiles=quant,
                policy_success_probability=event_frame[event_frame.success_metric == success_metric].reset_index(drop=True),
                policy_event_probability=event_frame,
                policy_observation_coverage=pd.DataFrame(coverage, columns=["policy_case", "metric", "metric_type", *count_columns, "n_true", "n_false", "observed_fraction"]),
                metric_classification=pd.DataFrame([dict(metric=m, metric_type=k) for m, k in kinds.items()], columns=["metric", "metric_type"]),
                sensitivity_rank=sens, sensitivity_by_group=grouped,
                sensitivity_diagnostics=pd.DataFrame(diagnostics, columns=["policy_case", "stage", "target", "parameter_id", "status", "n_observed", "n_draws"]),
                policy_paired_comparison=pd.DataFrame(comp, columns=["reference_case", "policy_case", "metric", "mean_difference", "p10_difference", "p90_difference",
                                                                   "share_improved", "n_paired", "n_draws", "n_failed_pairs", "n_missing_pairs", "n_unobserved_pairs", "n_not_applicable_pairs"]))

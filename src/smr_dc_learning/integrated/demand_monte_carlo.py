"""Demand-only national uncertainty propagation; never an SMR adoption result.

Run ``run_demand_monte_carlo(root, config_path, n_draws=128, workers=None,
out_dir=..., seed=20260916, record_sample_size=0)``. Only the seven implemented
global demand priors are sampled from the built CSV, preserving PriorTable's
signed factor correlations and LHS latent sampling. Draw 0 is the prior-median
expected-value reference, excluded from sample quantiles and convergence.

Every draw goes through macro_demand.load_forecast and demand_projection's full
national rebuild. Cluster panels are transient and never exported. Under the
production ``sequential_deferral`` reconciliation the sampled project events are
kept and retimed to fit the macro room, so the configured priors stay the event
marginals. Only the optional ``condition_odds`` mode rejection-samples events;
its odds-adjusted probabilities/expectations are explicitly labelled PROPOSALS,
not posterior conditional probabilities. Quantiles summarize successful scenario
draws, not confidence intervals. Failed draws retain annual rows with unavailable
components missing, and are counted.

Processes use spawn after inherited BLAS/OpenMP thread limits are set, including
when one worker is requested. No solver, optimization, siting, or adoption run is
performed. The existing MC module is used only for its convergence diagnostic.
"""

from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.integrated import demand_projection as dp
from smr_dc_learning.integrated import macro_demand as macro
from smr_dc_learning.integrated.demand import load_config
from smr_dc_learning.integrated.demand_history import audit_project_history
from smr_dc_learning.integrated.priors import PriorTable

PARAMETERS = (
    "macro_demand_quantile", "demand_realization_under_construction",
    "demand_realization_planned", "demand_realization_gw_scale",
    "service_year_shift_years", "existing_load_growth_rate", "demand_ramp_years_multiplier",
)
METRICS = (
    "total_avg_mw", "total_twh", "stock_mw", "announced_nominal_mw",
    "announced_prior_expected_mw", "announced_proposal_expected_mw",
    "announced_modelled_mw", "unannounced_unresolved_mw",
)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS",
)
SCOPE = "full_national_demand_uncertainty_not_smr_adoption"
CONVERGENCE_YEARS = (2050, 2070)
_WORKER_INPUTS = None


def demand_prior_table(path: Path | str) -> PriorTable:
    """Select implemented global priors only, retaining built group correlations."""
    full = PriorTable.from_csv(path)
    selected = full.priors[full.priors.parameter_id.isin(PARAMETERS)].copy()
    missing = set(PARAMETERS) - set(selected.parameter_id)
    if missing:
        raise ValueError(f"missing implemented demand priors: {sorted(missing)}")
    if selected.parameter_id.duplicated().any() or not selected.object_type.eq("demand").all():
        raise ValueError("demand priors must have unique parameter IDs and demand object_type")
    selected = selected.set_index("parameter_id").loc[list(PARAMETERS)].reset_index()
    return PriorTable(selected, full.groups)


def physical_core_count() -> int:
    """Count physical cores available to this process, respecting Linux affinity."""
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)
    try:
        topology = Path("/sys/devices/system/cpu")
        return max(1, len({tuple(
            (topology / f"cpu{cpu}/topology" / field).read_text().strip()
            for field in ("physical_package_id", "core_id")
        ) for cpu in affinity}))
    except OSError:
        return max(1, len(affinity) // 2)


def worker_count(requested: int | None, jobs: int) -> int:
    cores = physical_core_count()
    requested = min(8, cores) if requested is None else requested
    if isinstance(requested, bool) or not isinstance(requested, Integral) or requested < 1:
        raise ValueError("workers must be a positive integer")
    return max(1, min(int(requested), cores, jobs))


@contextmanager
def _thread_environment():
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    try:
        for name in THREAD_VARIABLES:
            os.environ[name] = "1"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _years(cfg: dict) -> list[int]:
    span = cfg["demand"]["years"]
    if (len(span) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in span)
            or span[0] > span[1]):
        raise ValueError("demand.years must be [first_year, last_year]")
    return list(range(int(span[0]), int(span[1]) + 1))


def _failure_result(cfg, row, error, unknown, macro_path=None):
    annual = pd.DataFrame({"year": _years(cfg)}) if macro_path is None else macro_path.copy()
    for metric in METRICS:
        if metric not in annual:
            annual[metric] = np.nan
    message = str(error)
    attempts = (int(cfg["demand"].get("projection", {}).get("max_conditional_attempts", 1000))
                if "project event sampling could not satisfy" in message else np.nan)
    return annual, {
        "draw_id": int(row["draw_id"]), "draw_kind": row["draw_kind"], "run_status": "failed",
        "error_type": type(error).__name__, "error_message": message,
        "unknown_capacity_records": unknown, "n_probability_zero": np.nan,
        "n_proposal_probability_zero": np.nan, "n_nonrealized_projects": np.nan,
        "conditional_sampling_attempts": attempts,
        "total_avg_mw_last": np.nan, "announced_mw_last": np.nan,
    }


def propagate_draw(root, cfg, clusters, records, row, *, record_sample_ids=()) -> dict:
    """One full national draw, returning compact annual/status/sample results."""
    started = time.monotonic()
    unknown = int((~records.get("capacity_known", pd.Series(True, index=records.index)).astype(bool)).sum())
    forecast, project_sample = None, pd.DataFrame()
    try:
        unexpected = set(row) - set(PARAMETERS) - {"draw_id", "draw_kind"}
        if unexpected:
            raise ValueError(f"unsupported demand-only draw parameters: {sorted(unexpected)}")
        draw = {p: float(row[p]) for p in PARAMETERS if p in row}
        draw["_draw_id"] = int(row["draw_id"])
        forecast = macro.load_forecast(root, cfg, _years(cfg), draw)
        result = dp.project_demand(records, clusters, forecast, cfg["demand"], draw)
        annual = result["reconciliation"].copy()
        projects = result["projects"].copy()
        last = annual.sort_values("year").iloc[-1]
        status = {
            "draw_id": int(row["draw_id"]), "draw_kind": row["draw_kind"], "run_status": "completed",
            "error_type": "", "error_message": "", "unknown_capacity_records": unknown,
            "n_probability_zero": int(projects.probability_prior.eq(0).sum()),
            "n_proposal_probability_zero": int(projects.probability_proposal.eq(0).sum()),
            "n_nonrealized_projects": int(projects.realized_share.eq(0).sum()),
            "conditional_sampling_attempts": int(last.conditional_sampling_attempts),
            "total_avg_mw_last": float(last.total_avg_mw),
            "announced_mw_last": float(last.announced_modelled_mw),
        }
        if record_sample_ids:
            project_sample = projects[projects.row_id.isin(record_sample_ids)].copy()
            project_sample.insert(0, "draw_id", int(row["draw_id"]))
            project_sample.insert(1, "draw_kind", row["draw_kind"])
        del result
    except Exception as error:
        annual, status = _failure_result(cfg, row, error, unknown, forecast)
    for name in ("draw_id", "draw_kind", "run_status", "error_type", "error_message",
                 "unknown_capacity_records", "n_probability_zero", "n_proposal_probability_zero",
                 "n_nonrealized_projects", "conditional_sampling_attempts"):
        annual[name] = status[name]
    status["elapsed_seconds"] = time.monotonic() - started
    status["worker_pid"] = os.getpid()
    status["blas_thread_limit"] = 1 if all(os.environ.get(k) == "1" for k in THREAD_VARIABLES) else None
    return {"annual": annual, "status": status, "project_sample": project_sample}


def _worker_init(root, cfg, clusters, records, sample_ids):
    global _WORKER_INPUTS
    if any(os.environ.get(name) != "1" for name in THREAD_VARIABLES):
        raise RuntimeError("spawned worker did not inherit one-thread BLAS/OpenMP limits")
    _WORKER_INPUTS = (root, cfg, clusters, records, sample_ids)


def _worker(row):
    root, cfg, clusters, records, sample_ids = _WORKER_INPUTS
    return propagate_draw(root, cfg, clusters, records, row, record_sample_ids=sample_ids)


def scenario_quantiles(annual: pd.DataFrame) -> pd.DataFrame:
    """Complete-case scenario summaries, with failed-draw denominators visible."""
    rows = []
    for year, group in annual[annual.draw_id > 0].groupby("year"):
        for metric in METRICS:
            if metric not in group:
                continue
            value = pd.to_numeric(group[metric], errors="coerce")
            available = group.run_status.eq("completed") & np.isfinite(value)
            quantiles = value[available].quantile([.1, .5, .9])
            rows.append({
                "year": int(year), "metric": metric, "unit": "TWh" if metric == "total_twh" else "MW",
                "n_attempted": len(group), "n_completed": int(available.sum()),
                "n_failed": int(group.run_status.ne("completed").sum()),
                "n_missing_metric": int((group.run_status.eq("completed") & ~available).sum()),
                "p10": quantiles.loc[.1], "p50": quantiles.loc[.5], "p90": quantiles.loc[.9],
                "interpretation": "scenario_quantiles_of_successful_draws_not_confidence_intervals",
            })
    return pd.DataFrame(rows)


def demand_convergence(draw_status: pd.DataFrame, annual: pd.DataFrame | None = None) -> pd.DataFrame:
    """Check last-year metrics and both requested horizons, retaining missing draws."""
    from smr_dc_learning.integrated.monte_carlo import convergence_diagnostics

    metrics = ["total_avg_mw_last", "announced_mw_last"]
    status = draw_status.copy()
    if annual is not None:
        for year in CONVERGENCE_YEARS:
            selected = annual[annual.year.eq(year)].set_index("draw_id", verify_integrity=True)
            for source, prefix in (("total_avg_mw", "total_avg_mw"), ("announced_modelled_mw", "announced_mw")):
                name = f"{prefix}_{year}"
                status[name] = status.draw_id.map(selected[source])
                metrics.append(name)
    result = convergence_diagnostics(status.assign(policy_case="national_demand_only"), {
        "metrics": metrics, "min_draws": 128,
        "relative_tolerance": .05, "absolute_tolerance": .01,
    })
    return result.rename(columns={"policy_case": "scope"})


def _config_files(path: Path) -> set[Path]:
    path = path.resolve()
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    parents = raw.get("extends", [])
    parents = [parents] if isinstance(parents, str) else parents
    result = {path}
    for parent in parents:
        result.update(_config_files(path.parent / parent))
    return result


def _hashes(paths) -> dict:
    return {str(path.resolve()): {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in sorted(set(paths))}


def _function_hashes(functions) -> dict:
    """Track standalone demand helpers without unrelated solver-module edits."""
    result = {}
    for path, name in functions.items():
        tree = ast.parse(path.read_text())
        node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        result[f"{path.resolve()}::{name}"] = {
            "path": str(path.resolve()), "function": name,
            "sha256": hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
            "method": "python_function_ast_without_locations",
        }
    return result


def _table_path(built, name):
    parquet = built / f"{name}.parquet"
    return parquet if parquet.is_file() else built / f"{name}.csv"


def _read_table(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def run_demand_monte_carlo(
    root: Path | str, config_path: Path | str = "config/integrated/national_demand.yaml", *,
    n_draws: int = 128, workers: int | None = None, out_dir: Path | str | None = None,
    seed: int = 20260916, record_sample_size: int = 0, log=print,
) -> dict:
    """Run a common-draw, correlated LHS demand ensemble and write compact artifacts."""
    if isinstance(n_draws, bool) or not isinstance(n_draws, Integral) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer")
    if (isinstance(record_sample_size, bool) or not isinstance(record_sample_size, Integral)
            or record_sample_size < 0):
        raise ValueError("record_sample_size must be a nonnegative integer")
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    root = Path(root).resolve()
    config_path = (root / config_path).resolve()
    cfg = load_config(config_path)
    cfg["demand"]["projection"]["seed"] = int(seed)
    years = _years(cfg)
    built = (root / cfg["output"]["processed_dir"]).resolve()
    out = (root / (out_dir or "data/processed/integrated_demand_mc")).resolve()
    if out == built:
        raise ValueError("out_dir must differ from the built input directory")
    if (out / "metadata.json").exists():
        raise FileExistsError(f"completed or existing run at {out}; choose a new out_dir")
    inventory_meta_path = built / "build_meta_anchor_demand.json"
    from smr_dc_learning.integrated.input_provenance import validate_integrated_inputs

    validate_integrated_inputs(root, cfg, built, stages=("demand", "priors"))
    inventory_meta = json.loads(inventory_meta_path.read_text())
    cluster_path = _table_path(built, "demand_clusters")
    record_path = _table_path(built, "anchor_demand_pipeline_records")
    prior_path = built / "uncertainty_priors.csv"
    clusters, records = _read_table(cluster_path), _read_table(record_path)
    if "status_group" in records and not records.status_group.isin(["planned", "under_construction", "on_hold"]).all():
        raise ValueError("built pipeline must contain only active projects; do not resample absorbing outcomes")
    history_audit = audit_project_history(root, cfg, records)["summary"]
    table = demand_prior_table(prior_path)
    draws = table.sample(int(n_draws), int(seed), sampler="latin_hypercube", correlation_case="moderate")
    count = worker_count(workers, len(draws))
    sample_ids = records.sort_values("row_id").sample(
        n=min(int(record_sample_size), len(records)), random_state=int(seed),
    ).row_id.tolist()
    configs = _config_files(config_path)
    forecast_config = (root / cfg["demand"]["macro"]["forecasts_config"]).resolve()
    configs.add(forecast_config)
    with forecast_config.open() as handle:
        forecast_settings = yaml.safe_load(handle)
    manifest_path = root / forecast_settings["manifest"]
    with manifest_path.open() as handle:
        manifest = json.load(handle)
    evidence = [root / item["path"] for item in manifest["snapshots"].values()]
    evidence.append(root / manifest["normalized"]["path"])
    paths = set(configs) | {cluster_path, record_path, prior_path, manifest_path, *evidence}
    source_files = {Path(__file__).with_name(name) for name in (
        "demand_monte_carlo.py", "demand_projection.py", "macro_demand.py", "priors.py",
        "demand.py", "demand_history.py", "project_history.py", "uncertainty_inputs.py",
        "input_provenance.py", "schema.py",
    )}
    shared_helpers = {Path(__file__).with_name("monte_carlo.py"): "convergence_diagnostics"}
    source_files.add(Path(__file__).resolve().parents[3] / "scripts/run_integrated_demand_mc.py")
    paths.add(inventory_meta_path)
    build_metadata = {inventory_meta_path.name: inventory_meta}
    for name in ("build_meta_uncertainty_priors.json", "demand_history_audit.json"):
        path = built / name
        if path.exists():
            paths.add(path)
            build_metadata[name] = json.loads(path.read_text())
    if history_audit["source_path"] and Path(history_audit["source_path"]).is_file():
        paths.add(Path(history_audit["source_path"]))
    input_hashes, source_hashes = _hashes(paths), _hashes(source_files)
    helper_hashes = _function_hashes(shared_helpers)
    out.mkdir(parents=True, exist_ok=True)
    for path in configs:
        relative = path.relative_to(root) if path.is_relative_to(root) else Path(path.name)
        destination = out / "source_configs" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2, default=str, allow_nan=False) + "\n")
    draws.to_csv(out / "draws.csv", index=False)
    parameters = draws.melt(id_vars=["draw_id", "draw_kind"], var_name="parameter_id", value_name="value")
    parameters = parameters.merge(table.parameter_provenance(), on="parameter_id", validate="many_to_one")
    parameters.assign(scope="national").to_csv(out / "draw_parameters.csv", index=False)
    table.to_frame().to_csv(out / "selected_demand_priors.csv", index=False)
    if log:
        log(f"Demand only: {n_draws} LHS draws + reference; {len(clusters)} clusters, "
            f"{len(records)} records; {count} processes x 1 BLAS thread.")
    annual_parts, statuses, samples = [], [], []
    with _thread_environment(), ProcessPoolExecutor(
        max_workers=count, mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init, initargs=(root, cfg, clusters, records, sample_ids),
    ) as executor:
        jobs = {executor.submit(_worker, row): row for row in draws.to_dict("records")}
        for future in as_completed(jobs):
            row = jobs[future]
            try:
                result = future.result()
            except Exception as error:
                annual, status = _failure_result(cfg, row, error, int((~records.capacity_known.astype(bool)).sum()))
                for key in ("draw_id", "draw_kind", "run_status", "error_type", "error_message"):
                    annual[key] = status[key]
                result = {"annual": annual, "status": status, "project_sample": pd.DataFrame()}
            annual_parts.append(result["annual"])
            statuses.append(result["status"])
            if not result["project_sample"].empty:
                samples.append(result["project_sample"])
            pd.DataFrame(statuses).sort_values("draw_id").to_csv(out / "draw_status.csv", index=False)
            if log and (len(statuses) % 8 == 0 or len(statuses) == len(draws) or result["status"]["run_status"] != "completed"):
                log(f"{len(statuses)}/{len(draws)} finished; draw {row['draw_id']}: {result['status']['run_status']}")
    annual = pd.concat(annual_parts, ignore_index=True).sort_values(["draw_id", "year"]).reset_index(drop=True)
    draw_status = pd.DataFrame(statuses).sort_values("draw_id").reset_index(drop=True)
    quantiles = scenario_quantiles(annual)
    convergence = demand_convergence(draw_status, annual)
    project_sample = pd.concat(samples, ignore_index=True).sort_values(["draw_id", "row_id"]) if samples else pd.DataFrame(columns=["draw_id", "row_id", "probability_proposal"])
    for name, frame in (("annual_national", annual), ("draw_status", draw_status),
                        ("scenario_quantiles", quantiles), ("convergence", convergence)):
        frame.to_csv(out / f"{name}.csv", index=False)
    annual.to_parquet(out / "annual_national.parquet", index=False)
    if record_sample_size:
        project_sample.to_csv(out / "project_audit_sample.csv", index=False)
    completed = draw_status.run_status.eq("completed")
    helpers_unchanged = helper_hashes == _function_hashes(shared_helpers)
    metadata = {
        "scope": SCOPE, "optimization_executed": False, "geographic_subset": False,
        "run_status": "completed" if completed.all() else "completed_with_failures" if completed.any() else "failed",
        "started_at_utc": started_at,
        "n_sampled_draws": int(n_draws), "n_total_draws": len(draws), "reference_draw_id": 0,
        "reference_interpretation": "prior_median_expected_proposal_reference_not_event_ensemble_mean",
        "n_completed": int(completed.sum()), "n_failed": int((~completed).sum()),
        "n_sampled_completed": int((completed & draw_status.draw_id.gt(0)).sum()),
        "n_clusters": len(clusters), "n_pipeline_records": len(records), "years": [years[0], years[-1]],
        "seed": int(seed), "sampler": "latin_hypercube_latent_factors", "correlation_case": "moderate",
        "common_random_numbers": "draw IDs shared across macro and project propagation; fixed event seed",
        "workers": count, "physical_core_cap": physical_core_count(), "blas_threads_per_process": 1,
        "process_start_method": "spawn", "thread_environment": dict.fromkeys(THREAD_VARIABLES, "1"),
        "selected_parameters": list(PARAMETERS), "parameter_provenance": table.parameter_provenance().to_dict("records"),
        "quantile_interpretation": "scenario_quantiles_of_successful_draws_not_confidence_intervals",
        "failure_interpretation": "failed draws retained; successful-only quantiles can be selection-biased",
        "event_probability_interpretation": ("configured_priors_sampled_then_retimed_to_fit_macro_room"
                                             if cfg["demand"].get("projection", {}).get("reconciliation") == "sequential_deferral"
                                             else "pre_rejection_odds_adjusted_proposals_not_conditional_marginals"),
        "convergence_years": list(CONVERGENCE_YEARS), "convergence_relative_tolerance": .05,
        "residual_interpretation": "unannounced_plus_unresolved_inventory_not_observed_future_projects",
        "history": history_audit, "input_build_metadata": build_metadata,
        "record_sample_size": len(sample_ids), "record_sample_ids": sample_ids,
        "input_hashes": input_hashes, "source_hashes": source_hashes,
        "shared_helper_hashes": helper_hashes, "shared_helpers_unchanged": helpers_unchanged,
        "source_hash_scope": "demand modules plus standalone inventory/convergence helpers; excludes unrelated edge/solver code",
        "inputs_unchanged": input_hashes == _hashes(paths),
        "sources_unchanged": source_hashes == _hashes(source_files) and helpers_unchanged,
        "elapsed_seconds": time.monotonic() - started,
    }
    # DataFrame JSON converts missing optional provenance fields to null.
    metadata["parameter_provenance"] = json.loads(table.parameter_provenance().to_json(orient="records"))
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False) + "\n")
    last = quantiles[quantiles.year.eq(years[-1]) & quantiles.metric.isin([
        "total_avg_mw", "stock_mw", "announced_modelled_mw", "unannounced_unresolved_mw",
    ])][["metric", "p10", "p50", "p90", "n_completed", "n_failed"]]
    report = (
        "# National Demand Uncertainty\n\n"
        "This is full-national demand propagation, NOT SMR adoption or an optimization result.\n\n"
        f"- Run status: {metadata['run_status']}\n"
        f"- Sampled draws: {n_draws}; additional prior-median reference: draw 0\n"
        f"- Completed including reference: {metadata['n_completed']}; failed: {metadata['n_failed']}\n"
        f"- Inventory: {len(clusters)} receiving clusters; {len(records)} active pipeline records\n"
        f"- Years: {years[0]}-{years[-1]}; processes: {count}; BLAS threads per process: 1\n"
        f"- Input files unchanged during run: {metadata['inputs_unchanged']}\n"
        f"- Source code unchanged during run: {metadata['sources_unchanged']}\n\n"
        "## Interpretation\n\n"
        "P10/P50/P90 are scenario quantiles of successful sampled draws, not confidence intervals. "
        "Failed draws remain in annual_national.csv and draw_status.csv; failures can bias successful-only summaries. "
        "Draw 0 is excluded from quantiles and convergence. The prior-median reference uses expected proposal "
        "shares; it is not the mean of the sampled event ensemble.\n\n"
        "Project proposal probabilities are not conditional event marginals. Unknown capacities stay explicitly "
        "counted, and the residual combines unannounced demand with unresolved inventory coverage. "
        "No historical calibration or observed future siting is claimed.\n\n"
        f"## {years[-1]} National Average Load (MW)\n\n{last.to_markdown(index=False, floatfmt=',.1f')}\n\n"
        f"## Convergence\n\n{convergence.to_markdown(index=False)}\n\n"
        "The half-sample check assesses numerical stability only. Independent seeds and structural scenarios "
        "are still required; apparent stability does not validate the assumptions.\n\n"
        "## Files\n\n"
        "annual_national.csv/parquet contain compact annual results. draws.csv and draw_parameters.csv "
        "retain sampled parameters and source provenance. metadata.json contains input/code SHA-256 hashes, "
        "history evidence status, concurrency settings and build provenance. source_configs/ and "
        "resolved_config.json preserve the source and resolved settings. No annual cluster panel is exported.\n"
    )
    (out / "README.md").write_text(report)
    return {"annual": annual, "draws": draws, "draw_status": draw_status,
            "quantiles": quantiles, "convergence": convergence, "metadata": metadata}

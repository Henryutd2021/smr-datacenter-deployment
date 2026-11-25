"""Read-only intake of historical evidence for the national demand build.

``audit_project_history(root, cfg, pipeline)`` returns exactly ``summary`` (a
JSON-compatible dict) and ``probabilities`` (a DataFrame). It writes no output
and never mutates or calibrates pipeline records. The parent build owns exports.

Configuration is under ``cfg['demand']['history']``:
  snapshots: optional CSV path, relative to root unless absolute
  complete_history: explicit cancellation-inclusive provenance assertion
  min_projects / min_followup_years: passed to project_history (defaults 20 / 1)
  as_of_date: evidence cutoff; defaults only to explicit cfg['release_date']
  prediction_years: elapsed years from first observed stage (default [1, 3, 5])
  validation_cutoff / validation_years: optional temporal holdout, bounded by as_of

CSV requires project_id, snapshot_date, status_group. CSV IDs are lexical strings,
including leading zeros. Pipeline project_id takes precedence over row_id; integer
IDs are matched by their decimal spelling and ambiguous duplicates are rejected.
No operator, campus, or geography matching is inferred. An observed historical
landmark is required for each pipeline project's current status. Missing source,
provenance, landmarks, or support is reported, never replaced with a scenario fit.
Malformed configured evidence raises ValueError. If projection.probability_evidence
is 'empirical', this audit-only implementation ALWAYS raises ValueError: insufficient
evidence fails the evidence gate; estimable diagnostics fail the unimplemented
annual-integration gate. An estimable audit never authorizes an empirical label.
Callers must require summary['empirical_projection_supported'] before using or
labelling an empirical projection. That flag is currently always False and cannot
be enabled by configuration. Scenario builds may still export these diagnostics.

Probability rows are UNCONDITIONAL cohort cumulative incidences at elapsed-stage
endpoints, not probabilities conditional on this project's survival to as_of.
Each row carries landmark_date, elapsed_years_at_as_of, target_date, and whether
that endpoint lies in the future. Past endpoints remain labelled diagnostics;
no clock is reset to the build date. Matching the latest known status is not proof
that status remained unchanged after its observation; latest_history_date makes
that staleness visible. No current-status observation is synthesized at as_of.

Validation trains on observations through its cutoff and scores only fresh
transient-stage landmarks at that cutoff. Older stages and absorbing states are
excluded from scoring, but retained in training. Outcomes after as_of are hidden.
Scores are observed-outcome diagnostics, not censoring-adjusted population scores.
"""

from __future__ import annotations

from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import project_history as history

SEMANTICS = "unconditional_cumulative_incidence_from_first_observed_stage"
RECOMMENDATION = (
    "Do not assign these cumulative incidences to realization_probability. First condition "
    "on observed state and survival at as_of under an explicit stage/cohort model, then "
    "difference consecutive annual endpoint CDFs into mutually exclusive completion and "
    "cancellation masses. Integrate completion timing with the load ramp to obtain annual "
    "average MW; a year-end operating probability is not annual average consumption. "
    "Apply realization once and reconcile residual demand to the unchanged macro path. "
    "Do not extrapolate beyond supported follow-up or label the pipeline calibrated until "
    "that annual integration is implemented and validated."
)
COLUMNS = [
    *history.PREDICTION_COLUMNS, "row_id", "landmark_date", "as_of_date",
    "latest_history_date", "elapsed_years_at_as_of", "target_date",
    "is_future_endpoint", "probability_semantics",
]


def _date(value, name: str) -> pd.Timestamp:
    if isinstance(value, (Real, bool)) or value is None:
        raise ValueError(f"{name} must be an explicit date")
    try:
        result = pd.to_datetime(value, utc=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not isinstance(result, pd.Timestamp) or pd.isna(result):
        raise ValueError(f"invalid {name}")
    return result


def _durations(values, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a nonempty list of elapsed years")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0
           for x in values):
        raise ValueError(f"{name} must contain finite nonnegative elapsed years")
    return list(dict.fromkeys(float(x) for x in values))


def _identity(value) -> str:
    if isinstance(value, str) and value and value == value.strip():
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return str(value)
    raise ValueError("pipeline project identities must be nonempty strings or integers")


def _prediction_rows(model: dict, snapshots: pd.DataFrame, pipeline: pd.DataFrame,
                     as_of: pd.Timestamp, years: list[float]) -> pd.DataFrame:
    if pipeline.empty:
        return pd.DataFrame(columns=COLUMNS)
    id_column = "project_id" if "project_id" in pipeline else "row_id"
    if id_column not in pipeline or "status_group" not in pipeline:
        raise ValueError("pipeline requires project_id or row_id, and status_group")
    identities = pipeline[id_column].map(_identity)
    if identities.duplicated().any():
        raise ValueError("duplicate or ambiguous pipeline project identities")
    if not pipeline.status_group.isin(history.STATUSES).all():
        raise ValueError("invalid pipeline status_group")
    groups = {pid: g.sort_values("snapshot_date") for pid, g in snapshots.groupby("project_id")}
    rows = []
    for project_id, record in zip(identities, pipeline.to_dict("records"), strict=True):
        status = record["status_group"]
        group = groups.get(project_id)
        issue, origin, latest = None, None, None
        observed = record.get("snapshot_date")
        observed = _date(observed, "pipeline snapshot_date") if observed is not None and not pd.isna(observed) else None
        if observed is not None and observed > as_of:
            issue = "pipeline_observed_after_as_of"
        if group is not None:
            latest = group.iloc[-1]
            same_stage = group[group.status_group.eq(status)]
            if not same_stage.empty:
                origin = same_stage.snapshot_date.iloc[0]
            if latest.status_group != status and issue is None:
                issue = "status_conflict"
        if origin is None and issue is None:
            issue = "missing_stage_landmark"
        if origin is not None and observed is not None and observed < origin and issue is None:
            issue = "pipeline_precedes_stage_landmark"
        query = pd.DataFrame([{"project_id": project_id, "status_group": status}])
        predictions = history.project_probabilities(model, query, years)
        if issue is not None:
            predictions[history.PROBABILITY_COLUMNS] = np.nan
            predictions["prediction_status"] = issue
        for prediction in predictions.to_dict("records"):
            target = origin + prediction["years"] * history.YEAR if origin is not None else None
            prediction.update({
                "row_id": record.get("row_id", project_id),
                "landmark_date": origin.isoformat() if origin is not None else None,
                "as_of_date": as_of.isoformat(),
                "latest_history_date": latest.snapshot_date.isoformat() if latest is not None else None,
                "elapsed_years_at_as_of": float((as_of - origin) / history.YEAR) if origin is not None else None,
                "target_date": target.isoformat() if target is not None else None,
                "is_future_endpoint": bool(target > as_of) if target is not None else None,
                "probability_semantics": SEMANTICS,
            })
            rows.append(prediction)
    return pd.DataFrame(rows, columns=COLUMNS)


def _validation(snapshots: pd.DataFrame, cutoff: pd.Timestamp, years: list[float],
                fit_options: dict) -> dict:
    result = history.temporal_holdout_validation(
        snapshots, cutoff_date=cutoff, years=years, **fit_options,
    )
    first = snapshots.sort_values("snapshot_date").drop_duplicates(["project_id", "status_group"])
    eligible = first[(first.snapshot_date == cutoff) & first.status_group.isin(history.TRANSIENT)]
    predictions = result["predictions"]
    predictions = predictions[predictions.project_id.isin(eligible.project_id)]
    metrics = []
    for year in years:
        group = predictions[predictions.years == year]
        predicted = group.completion_probability.notna()
        row = {
            "years": year, "n_projects": len(group), "n_predictions": int(predicted.sum()),
            "prediction_coverage": float(predicted.mean()) if len(group) else None,
        }
        for cause in ("completion", "cancellation"):
            observed = group[f"observed_{cause}"].notna()
            scored = group[observed & predicted]
            row[f"n_{cause}_observed"] = int(observed.sum())
            row[f"n_{cause}_scored"] = len(scored)
            row[f"{cause}_outcome_coverage"] = float(observed.mean()) if len(group) else None
            row[f"{cause}_brier"] = float((
                scored[f"{cause}_probability"] - scored[f"observed_{cause}"]
            ).pow(2).mean()) if len(scored) else None
        metrics.append(row)
    n = int(eligible.project_id.nunique())
    return {
        "status": "evaluated" if n else "not_estimable",
        "cutoff_date": cutoff.isoformat(), "fit_status": result["model"]["fit_status"],
        "training_end": result["model"]["training_end"],
        "n_training_snapshots": result["n_training_snapshots"],
        "n_landmark_cohort_projects": n,
        "n_excluded_preexisting_or_absorbing_projects": result["n_cutoff_projects"] - n,
        "scoring_method": "first_observed_stage_at_cutoff_observed_outcomes_only",
        "metrics": metrics,
    }


def audit_project_history(root: Path | str, cfg: dict, pipeline: pd.DataFrame) -> dict:
    """Audit available history; return summary and explicitly unapplied diagnostics.

    Summary status is estimable only when the historical fit and every requested
    pipeline endpoint are supported. Partial support is reported as partial.
    Empirical projection mode raises even for estimable history until conditional
    annual profiles are integrated; callers must not use status as that capability
    gate. Check empirical_projection_supported, which is always False here.
    """
    dcfg = cfg.get("demand", {})
    hcfg = dcfg.get("history", {}) or {}
    strict = dcfg.get("projection", {}).get("probability_evidence") == "empirical"
    fit_options = {
        "complete_history": hcfg.get("complete_history", False),
        "min_projects": hcfg.get("min_projects", 20),
        "min_followup_years": hcfg.get("min_followup_years", 1.0),
    }
    # Validate provenance and thresholds even if the configured file is absent.
    empty = pd.DataFrame(columns=["project_id", "snapshot_date", "status_group"])
    history.fit_transition_model(empty, **fit_options)
    years = _durations(hcfg.get("prediction_years", [1, 3, 5]), "prediction_years")
    source = hcfg.get("snapshots")
    source = (Path(root) / source).resolve() if source else None
    explicit_as_of = hcfg.get("as_of_date") is not None
    as_of_value = hcfg["as_of_date"] if explicit_as_of else cfg.get("release_date")
    as_of = _date(as_of_value, "as_of_date") if as_of_value is not None else None
    summary = {
        "status": "not_estimable", "fit_status": "not_attempted", "reasons": [],
        "source_path": str(source) if source else None,
        "as_of_date": as_of.isoformat() if as_of is not None else None,
        "as_of_source": "history.as_of_date" if explicit_as_of else "release_date",
        "complete_history": fit_options["complete_history"],
        "min_projects": int(fit_options["min_projects"]),
        "min_followup_years": float(fit_options["min_followup_years"]),
        "prediction_years": years,
        "n_source_snapshots": 0, "n_as_of_snapshots": 0, "n_future_snapshots_excluded": 0,
        "n_pipeline_records": len(pipeline), "n_supported_predictions": 0, "n_predictions": 0,
        "history_fit_available": False, "pipeline_empirically_calibrated": False,
        "probabilities_applied": False, "annual_integration_ready": False,
        "empirical_projection_supported": False,
        "empirical_projection_blocker": "annual_conditional_profile_integration_not_implemented",
        "probability_semantics": SEMANTICS,
        "bounds_method": "finite_cohort_identification_not_confidence_intervals",
        "annual_integration_recommendation": RECOMMENDATION,
        "support": {}, "stage_support": {}, "training_end": None, "validation": None,
    }
    if source is None:
        summary["reasons"].append("snapshots_not_configured")
    elif not source.is_file():
        summary["reasons"].append("snapshots_file_missing")
    if as_of is None:
        summary["reasons"].append("missing_as_of_date")
    predictions = pd.DataFrame(columns=COLUMNS)
    if not summary["reasons"]:
        data = pd.read_csv(source, dtype={"project_id": str}, keep_default_na=False)
        required = {"project_id", "snapshot_date", "status_group"}
        if not required.issubset(data.columns):
            raise ValueError(f"history CSV missing required columns: {sorted(required - set(data.columns))}")
        data["snapshot_date"] = data.snapshot_date.map(lambda x: _date(x, "snapshot_date"))
        eligible = data[data.snapshot_date <= as_of].copy()
        model = history.fit_transition_model(eligible, **fit_options)
        predictions = _prediction_rows(model, eligible, pipeline, as_of, years)
        supported = predictions.prediction_status.isin(["fitted", "absorbing"])
        summary.update({
            "fit_status": model["fit_status"], "history_fit_available": model["empirically_calibrated"],
            "n_source_snapshots": len(data), "n_as_of_snapshots": len(eligible),
            "n_future_snapshots_excluded": len(data) - len(eligible),
            "n_supported_predictions": int(supported.sum()), "n_predictions": len(predictions),
            "training_end": model["training_end"], "support": model["support"],
            "stage_support": {stage: {key: value[key] for key in (
                "fit_status", "support", "support_horizon_years",
            )} for stage, value in model["stages"].items()},
        })
        if model["fit_status"] != "fitted":
            summary["reasons"].append(model["fit_status"])
        if predictions.empty:
            summary["reasons"].append("no_pipeline_endpoints")
        summary["reasons"].extend(sorted(set(predictions.loc[~supported, "prediction_status"])))
        summary["reasons"] = list(dict.fromkeys(summary["reasons"]))
        if model["fit_status"] == "fitted" and len(predictions) and supported.all():
            summary["status"] = "estimable"
        elif model["fit_status"] == "fitted" and supported.any():
            summary["status"] = "partial"
        if hcfg.get("validation_cutoff") is not None:
            cutoff = _date(hcfg["validation_cutoff"], "validation_cutoff")
            if cutoff > as_of:
                raise ValueError("validation cutoff must not be after as_of_date")
            validation_years = _durations(hcfg.get("validation_years", years), "validation_years")
            summary["validation"] = _validation(eligible, cutoff, validation_years, fit_options)
    if strict and summary["status"] != "estimable":
        raise ValueError("empirical project probabilities not estimable: " + "; ".join(summary["reasons"]))
    if strict:
        raise ValueError(
            "empirical project projection unsupported: annual conditional profile integration "
            "is not implemented; estimable diagnostics cannot authorize an empirical label "
            "on scenario stage priors"
        )
    return {"summary": summary, "probabilities": predictions}

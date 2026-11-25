"""Bounded, interval-censored historical project completion and cancellation estimates.

API
---
``fit_transition_model(snapshots, *, min_projects=20, min_followup_years=1.0,
complete_history=False)`` returns a JSON-compatible dict with ``fit_status``,
``empirically_calibrated``, ``reasons``, ``support``, ``stages``, and
``event_intervals``. Invalid records raise ValueError; inadequate evidence returns
an unfitted result. Callers must attest that the source retains cancelled and
unfinished projects; their absence cannot be diagnosed from the table itself.

``project_probabilities(model, records, years)`` returns one row per project and
elapsed-year horizon, including ``completion_probability``,
``cancellation_probability``, their ``_lower`` / ``_upper`` bounds,
``unresolved_probability``, and ``prediction_status``. Years are durations, NOT
calendar years. Each record needs a unique project_id and status_group.

``temporal_holdout_validation(snapshots, *, cutoff_date, years, ...)`` returns
``model``, ``predictions`` with observed labels, and a ``metrics`` DataFrame.
The validation cohort contains only projects actually observed at the cutoff.

Method and limits
-----------------
Each project's FIRST observation in each transient stage is a landmark. Later
stage changes, holds, and resumptions remain in its follow-up to the first
absorbing outcome. One project contributes at most once per stage. This is a
stage-conditioned competing-risk duration estimator, not an instantaneous
Markov transition matrix; stage age before first observation is unknown.

A Turnbull-style multinomial self-consistency iteration fits completion and
cancellation mass on observation-defined (left, right] intervals, plus a tail
for either event beyond observed support (or never). Censored projects contribute
the sum of compatible later-event and tail masses, NOT a failed-project count.
See Turnbull (1976), https://doi.org/10.1111/j.2517-6161.1976.tb01597.x.
No event is assigned exactly to its first observed terminal date. Point queries
spread fitted mass uniformly within each interval; a nonunique likelihood fit
uses the deterministic solution reached from uniform initial cell mass.

Reported bounds are finite-cohort identification bounds: the minimum/maximum
fraction consistent with event intervals and censoring. They are NOT confidence
intervals or bounds on all population NPMLEs. Point estimates additionally assume
noninformative observation/censoring conditional on stage and representative
landmarks. Optional capacity/operator/region/campus fields do not change identity
or weight the estimate. Caller-resolved, stable project IDs are required; this
module cannot discover cross-source aliases or missing cancelled projects.

The shipped national clean table is one cross-sectional release with cancelled
rows removed. It is NOT longitudinal calibration evidence. Do not assert
complete_history for that table; use explicit scenario assumptions instead.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import pandas as pd

TRANSIENT = ("planned", "under_construction", "on_hold")
ABSORBING = ("operating", "cancelled")
STATUSES = (*TRANSIENT, *ABSORBING)
YEAR = pd.Timedelta(days=365.25)
METHOD = "interval_censored_competing_risks_npmle_uniform_within_interval"
PROBABILITY_COLUMNS = [
    "completion_probability", "completion_probability_lower", "completion_probability_upper",
    "cancellation_probability", "cancellation_probability_lower", "cancellation_probability_upper",
    "unresolved_probability",
]
PREDICTION_COLUMNS = [
    "project_id", "status_group", "years", *PROBABILITY_COLUMNS,
    "prediction_status", "n_projects", "support_horizon_years", "method",
]


def _records(data: pd.DataFrame, *, dated: bool) -> pd.DataFrame:
    required = ["project_id", "status_group"] + (["snapshot_date"] if dated else [])
    if not isinstance(data, pd.DataFrame) or not set(required).issubset(data.columns):
        raise ValueError(f"missing required columns: {required}")
    if not data.columns.is_unique:
        raise ValueError("duplicate column names")
    out = data[required].copy()
    valid_ids = out.project_id.map(lambda x: (
        isinstance(x, str) and bool(x.strip()) and x == x.strip()
    ) or (isinstance(x, Integral) and not isinstance(x, bool)))
    if not valid_ids.all():
        raise ValueError("project_id must be a stable integer or nonempty stripped string")
    if not out.status_group.isin(STATUSES).all():
        raise ValueError(f"status_group must be one of {STATUSES}")
    if not dated:
        if out.project_id.duplicated().any():
            raise ValueError("duplicate project_id in prediction records")
        return out
    if out.snapshot_date.isna().any() or any(
        isinstance(x, (Real, bool)) for x in out.snapshot_date
    ):
        raise ValueError("snapshot_date must contain valid dates, not missing or numeric values")
    try:
        out["snapshot_date"] = pd.to_datetime(out.snapshot_date, utc=True, format="mixed")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid snapshot_date") from exc
    if out.snapshot_date.isna().any():
        raise ValueError("invalid snapshot_date")
    if out.duplicated(["project_id", "snapshot_date"]).any():
        raise ValueError("duplicate or conflicting snapshots for a project_id and snapshot_date")
    out = out.sort_values(["project_id", "snapshot_date"]).reset_index(drop=True)
    for project_id, group in out.groupby("project_id", sort=False):
        terminal = group[group.status_group.isin(ABSORBING)]
        if not terminal.empty:
            first = terminal.iloc[0]
            later = group[group.snapshot_date >= first.snapshot_date]
            if not later.status_group.eq(first.status_group).all():
                raise ValueError(f"absorbing status reversed for project {project_id!r}")
    return out


def _landmarks(data: pd.DataFrame) -> list[dict]:
    observations = []
    for project_id, group in data.groupby("project_id", sort=False):
        if isinstance(project_id, Integral):
            project_id = int(project_id)
        group = group.reset_index(drop=True)
        terminal = group[group.status_group.isin(ABSORBING)]
        event = terminal.iloc[0] if not terminal.empty else None
        end = event.snapshot_date if event is not None else group.snapshot_date.iloc[-1]
        for stage in TRANSIENT:
            stage_rows = group[group.status_group.eq(stage)]
            if stage_rows.empty:
                continue
            origin = stage_rows.snapshot_date.iloc[0]
            lower = group.loc[event.name - 1, "snapshot_date"] if event is not None else end
            observations.append({
                "project_id": project_id, "landmark_status": stage,
                "landmark_date": origin.isoformat(),
                "event_type": str(event.status_group) if event is not None else None,
                "event_lower_date": lower.isoformat(),
                "event_upper_date": end.isoformat() if event is not None else None,
                "event_lower_years": float((lower - origin) / YEAR),
                "event_upper_years": float((end - origin) / YEAR) if event is not None else None,
                "followup_years": float((end - origin) / YEAR),
                "right_censored": event is None,
            })
    return observations


def _support(observations: list[dict], min_followup_years: float) -> dict:
    return {
        "n_projects": len(observations),
        "n_longitudinal_projects": sum(o["followup_years"] > 0 for o in observations),
        "n_min_followup_projects": sum(
            o["followup_years"] >= min_followup_years for o in observations
        ),
        "n_operating": sum(o["event_type"] == "operating" for o in observations),
        "n_cancelled": sum(o["event_type"] == "cancelled" for o in observations),
        "n_right_censored": sum(o["right_censored"] for o in observations),
        "max_followup_years": max((o["followup_years"] for o in observations), default=0.0),
    }


def _estimate(observations: list[dict]) -> dict:
    endpoints = sorted({0.0} | {
        value for o in observations
        for value in (o["event_lower_years"], o["followup_years"])
    })
    left, right = np.array(endpoints[:-1]), np.array(endpoints[1:])
    n_bins = len(left)
    compatible = np.zeros((len(observations), 2 * n_bins + 1), dtype=float)
    for i, obs in enumerate(observations):
        if obs["right_censored"]:
            later = left >= obs["followup_years"]
            compatible[i, :n_bins] = later
            compatible[i, n_bins:2 * n_bins] = later
            compatible[i, -1] = 1
        else:
            inside = (left >= obs["event_lower_years"]) & (right <= obs["event_upper_years"])
            offset = 0 if obs["event_type"] == "operating" else n_bins
            compatible[i, offset:offset + n_bins] = inside
    # Remove impossible cells, then apply the multinomial self-consistency update.
    used = compatible.any(axis=0)
    design = compatible[:, used]
    mass = np.full(design.shape[1], 1.0 / design.shape[1])
    converged = False
    for _iteration in range(1, 10001):
        fitted = design @ mass
        score = design.T @ (1.0 / fitted) / len(observations)
        updated = mass * score
        updated /= updated.sum()
        # The concave likelihood's simplex optimality condition also guards
        # against false convergence of a slowly moving near-zero component.
        if np.max(np.abs(updated - mass)) < 1e-10 and np.max(score) <= 1 + 1e-8:
            mass = updated
            converged = True
            break
        mass = updated
    full_mass = np.zeros(2 * n_bins + 1)
    full_mass[used] = mass
    cells = [{
        "lower_years": float(lo), "upper_years": float(hi),
        "completion_mass": float(full_mass[i]),
        "cancellation_mass": float(full_mass[n_bins + i]),
    } for i, (lo, hi) in enumerate(zip(left, right, strict=True))]
    return {
        "fit_status": "fitted" if converged else "nonconverged",
        "cells": cells, "tail_probability": float(full_mass[-1]),
        "iterations": _iteration, "log_likelihood": float(np.log(design @ mass).sum()),
    }


def fit_transition_model(
    snapshots: pd.DataFrame, *, min_projects: int = 20,
    min_followup_years: float = 1.0, complete_history: bool = False,
) -> dict:
    """Fit each stage only with min_projects having at least min_followup_years.

    Short and singleton histories still contribute censored likelihood terms;
    they cannot satisfy the evidence gate. ``fitted`` means at least one stage
    fitted successfully; inspect each stage and each prediction's status.
    """
    if not isinstance(complete_history, bool):
        raise ValueError("complete_history must be an explicit bool provenance assertion")
    if isinstance(min_projects, bool) or not isinstance(min_projects, Integral) or min_projects < 1:
        raise ValueError("min_projects must be a positive integer")
    if (isinstance(min_followup_years, bool) or not isinstance(min_followup_years, Real)
            or not np.isfinite(min_followup_years) or min_followup_years <= 0):
        raise ValueError("min_followup_years must be finite and positive")
    data = _records(snapshots, dated=True)
    observations = _landmarks(data)
    earliest = {}
    for observation in observations:
        project_id = observation["project_id"]
        if (project_id not in earliest or
                observation["landmark_date"] < earliest[project_id]["landmark_date"]):
            earliest[project_id] = observation
    first_landmarks = list(earliest.values())
    support = _support(first_landmarks, min_followup_years)
    last = data.groupby("project_id", sort=False).tail(1)
    support.update({
        "n_projects": int(data.project_id.nunique()), "n_snapshots": len(data),
        "n_snapshot_dates": int(data.snapshot_date.nunique()),
        "n_at_risk_projects": len(first_landmarks),
        "n_initially_absorbing": int(data.project_id.nunique()) - len(first_landmarks),
        "n_operating": int(last.status_group.eq("operating").sum()),
        "n_cancelled": int(last.status_group.eq("cancelled").sum()),
    })
    stages = {}
    for stage in TRANSIENT:
        stage_obs = [o for o in observations if o["landmark_status"] == stage]
        counts = _support(stage_obs, min_followup_years)
        enough = counts["n_min_followup_projects"] >= min_projects
        result = {"fit_status": "insufficient_history", "cells": [], "tail_probability": None}
        if not complete_history:
            result["fit_status"] = "incomplete_history"
        elif enough:
            result = _estimate(stage_obs)
        # Require min_projects with terminal resolution or follow-up to the
        # horizon, and never extrapolate past the largest observed duration.
        durations = sorted((o["followup_years"] for o in stage_obs), reverse=True)
        resolved = sum(not o["right_censored"] for o in stage_obs)
        censored = sorted(
            (o["followup_years"] for o in stage_obs if o["right_censored"]), reverse=True,
        )
        needed = max(0, min_projects - resolved)
        horizon = (durations[0] if needed == 0 and durations else
                   censored[needed - 1] if 0 < needed <= len(censored) else 0.0)
        result.update({
            "support": counts, "support_horizon_years": float(horizon),
            "observations": stage_obs,
        })
        stages[stage] = result
    fitted = any(s["fit_status"] == "fitted" for s in stages.values())
    status = "fitted" if fitted else (
        "incomplete_history" if not complete_history else
        "nonconverged" if any(s["fit_status"] == "nonconverged" for s in stages.values()) else
        "insufficient_history"
    )
    reasons = [f"{stage}: {s['fit_status']}" for stage, s in stages.items()
               if s["fit_status"] != "fitted"]
    if not complete_history:
        reasons.insert(0, "caller must assert complete_history=True for cancellation-inclusive history")
    return {
        "fit_status": status, "empirically_calibrated": fitted,
        "complete_history": complete_history, "method": METHOD,
        "bounds_method": "finite_cohort_identification_not_confidence_intervals",
        "point_assumption": "one NPMLE; uniform timing within each observation interval",
        "time_origin": "first observation of each project in the specified stage",
        "min_projects": int(min_projects), "min_followup_years": float(min_followup_years),
        "training_start": data.snapshot_date.min().isoformat() if len(data) else None,
        "training_end": data.snapshot_date.max().isoformat() if len(data) else None,
        "support": support, "reasons": reasons, "stages": stages,
        "event_intervals": observations,
    }


def _years(years) -> list[float]:
    try:
        values = list(years) if not isinstance(years, Real) else [years]
    except TypeError as exc:
        raise ValueError("years must contain finite nonnegative elapsed durations") from exc
    if any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0
           for x in values):
        raise ValueError("years must contain finite nonnegative elapsed durations")
    return [float(x) for x in values]


def _bounds(observations: list[dict], cause: str, years: float) -> tuple[float, float]:
    lower = upper = 0
    for obs in observations:
        if obs["event_type"] == cause:
            lower += obs["event_upper_years"] <= years
            upper += obs["event_lower_years"] < years
        elif obs["right_censored"]:
            upper += obs["followup_years"] < years
    return lower / len(observations), upper / len(observations)


def project_probabilities(model: dict, records: pd.DataFrame, years) -> pd.DataFrame:
    """Query elapsed years from a comparable first-observed-stage landmark.

    No finite eventual-success probability or precise service date is inferred.
    Missing stages and horizons beyond support return NaN, never a fallback.
    Absorbing records are deterministic even when the model is unfitted.
    """
    records = _records(records, dated=False)
    horizons = _years(years)
    rows = []
    for record in records.itertuples(index=False):
        stage = model["stages"].get(record.status_group)
        for horizon in horizons:
            row = {
                "project_id": record.project_id, "status_group": record.status_group,
                "years": horizon, **dict.fromkeys(PROBABILITY_COLUMNS, np.nan),
                "prediction_status": "absorbing", "n_projects": 0,
                "support_horizon_years": np.nan, "method": model["method"],
            }
            if record.status_group in ABSORBING:
                for prefix, cause in [("completion", "operating"), ("cancellation", "cancelled")]:
                    value = float(record.status_group == cause)
                    for suffix in ("", "_lower", "_upper"):
                        row[f"{prefix}_probability{suffix}"] = value
                row["unresolved_probability"] = 0.0
            else:
                row.update({
                    "prediction_status": stage["fit_status"],
                    "n_projects": stage["support"]["n_projects"],
                    "support_horizon_years": stage["support_horizon_years"],
                })
                if stage["fit_status"] == "fitted" and horizon > stage["support_horizon_years"]:
                    row["prediction_status"] = "beyond_support"
                if row["prediction_status"] == "fitted":
                    for prefix, cause in [("completion", "operating"), ("cancellation", "cancelled")]:
                        point = sum(
                            cell[f"{prefix}_mass"] * np.clip(
                                (horizon - cell["lower_years"]) /
                                (cell["upper_years"] - cell["lower_years"]), 0, 1,
                            ) for cell in stage["cells"]
                        )
                        lo, hi = _bounds(stage["observations"], cause, horizon)
                        row[f"{prefix}_probability"] = float(np.clip(point, 0, 1))
                        row[f"{prefix}_probability_lower"] = lo
                        row[f"{prefix}_probability_upper"] = hi
                    row["unresolved_probability"] = max(
                        0.0, 1 - row["completion_probability"] - row["cancellation_probability"],
                    )
            rows.append(row)
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def _observed_outcome(group: pd.DataFrame, target: pd.Timestamp, cause: str) -> float:
    terminal = group[group.status_group.isin(ABSORBING)]
    if not terminal.empty:
        event = terminal.iloc[0]
        if event.status_group != cause:
            return 0.0
        if event.snapshot_date <= target:
            return 1.0
    active = group[group.status_group.isin(TRANSIENT)]
    if active.snapshot_date.max() >= target:
        return 0.0
    return np.nan


def temporal_holdout_validation(
    snapshots: pd.DataFrame, *, cutoff_date, years, min_projects: int = 20,
    min_followup_years: float = 1.0, complete_history: bool = False,
) -> dict:
    """Train on dates <= cutoff; score only projects observed at that instant.

    Existing projects can appear in training and validation: this is temporal,
    not project-disjoint, validation. Outcomes are used only for scoring.
    Brier scores are complete-case diagnostics, NOT censoring-adjusted population
    scores. Coverage is reported separately for observations and predictions;
    aggregate bound coverage compares observed incidence with mean cohort bounds
    among scored rows, not whether a binary outcome falls in a probability CI.
    """
    data = _records(snapshots, dated=True)
    try:
        cutoff = pd.to_datetime(cutoff_date, utc=True)
        if not isinstance(cutoff, pd.Timestamp) or pd.isna(cutoff):
            raise ValueError("invalid cutoff")
    except (ValueError, TypeError) as exc:
        raise ValueError("cutoff_date must be a valid date") from exc
    horizons = _years(years)
    train = data[data.snapshot_date <= cutoff]
    model = fit_transition_model(
        train, min_projects=min_projects, min_followup_years=min_followup_years,
        complete_history=complete_history,
    )
    cohort = data[data.snapshot_date == cutoff]
    predictions = project_probabilities(model, cohort, horizons)
    followup = {pid: g for pid, g in data[data.snapshot_date >= cutoff].groupby("project_id")}
    for prefix, cause in [("completion", "operating"), ("cancellation", "cancelled")]:
        predictions[f"observed_{prefix}"] = [
            _observed_outcome(followup[row.project_id], cutoff + row.years * YEAR, cause)
            for row in predictions.itertuples(index=False)
        ]
    metrics = []
    for horizon in dict.fromkeys(horizons):
        group = predictions[predictions.years == horizon]
        n = len(group)
        predicted = group.completion_probability.notna()
        row = {
            "years": horizon, "n_projects": n, "n_predictions": int(predicted.sum()),
            "prediction_coverage": float(predicted.mean()) if n else np.nan,
        }
        for prefix in ("completion", "cancellation"):
            observed = group[f"observed_{prefix}"].notna()
            scored = group[observed & predicted]
            row[f"n_{prefix}_observed"] = int(observed.sum())
            row[f"n_{prefix}_scored"] = len(scored)
            row[f"{prefix}_outcome_coverage"] = float(observed.mean()) if n else np.nan
            row[f"{prefix}_brier"] = float((
                scored[f"{prefix}_probability"] - scored[f"observed_{prefix}"]
            ).pow(2).mean())
            incidence = scored[f"observed_{prefix}"].mean()
            row[f"{prefix}_incidence"] = float(incidence)
            low = scored[f"{prefix}_probability_lower"].mean()
            high = scored[f"{prefix}_probability_upper"].mean()
            row[f"{prefix}_aggregate_bound_coverage"] = (
                bool(low <= incidence <= high) if len(scored) else None
            )
        metrics.append(row)
    return {
        "model": model, "cutoff_date": cutoff.isoformat(),
        "predictions": predictions, "metrics": pd.DataFrame(metrics),
        "n_training_snapshots": len(train), "n_cutoff_projects": len(cohort),
        "n_projects_without_cutoff_observation": int(data.project_id.nunique()) - len(cohort),
        "scoring_method": "observed_outcomes_only_not_censoring_adjusted",
    }

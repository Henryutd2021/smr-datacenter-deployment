"""Historical estimates must distinguish unobserved outcomes from failed projects."""

import importlib
import importlib.util

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def history():
    name = "smr_dc_learning.integrated.project_history"
    assert importlib.util.find_spec(name) is not None, "historical estimator is not implemented"
    return importlib.import_module(name)


def snapshots(paths, start="2018-01-01"):
    """Each path contains (elapsed years, state); no dates are imputed by the estimator."""
    origin = pd.Timestamp(start, tz="UTC")
    rows = []
    for project_id, path in paths.items():
        for years, status in path:
            rows.append((project_id, origin + pd.Timedelta(days=365.25 * years), status))
    return pd.DataFrame(rows, columns=["project_id", "snapshot_date", "status_group"])


def balanced_history():
    paths = {}
    for stage, completions, cancellations in [("planned", 6, 8), ("under_construction", 16, 2)]:
        for i in range(20):
            end = "operating" if i < completions else (
                "cancelled" if i < completions + cancellations else stage
            )
            paths[f"{stage}-{i}"] = [(0, stage), (1, stage), (3, end)]
    return snapshots(paths)


def fit(history, data, **kwargs):
    return history.fit_transition_model(data, complete_history=True, **kwargs)


def query(history, model, stage, years):
    records = pd.DataFrame({"project_id": ["new"], "status_group": [stage]})
    return history.project_probabilities(model, records, years)


def test_rejects_single_snapshots_short_followup_and_small_samples(history):
    data = balanced_history()
    one_date = data[data.snapshot_date == data.snapshot_date.min()]
    for insufficient in [one_date, data[data.project_id == "planned-0"]]:
        model = fit(history, insufficient)
        assert model["fit_status"] == "insufficient_history"
        assert not model["empirically_calibrated"]
        assert model["reasons"]
        assert query(history, model, "planned", [1]).completion_probability.isna().all()
    short = data.copy()
    short.snapshot_date = short.snapshot_date.min() + (
        short.snapshot_date - short.snapshot_date.min()
    ) / 2000
    assert fit(history, short)["fit_status"] == "insufficient_history"


def test_provenance_is_explicit_and_never_inferred_from_observed_cancellations(history):
    data = balanced_history()
    model = history.fit_transition_model(data)
    assert model["fit_status"] == "incomplete_history"
    assert model["support"]["n_cancelled"] == 10
    assert not model["empirically_calibrated"]
    with pytest.raises(ValueError, match="complete_history"):
        history.fit_transition_model(data, complete_history="true")


@pytest.mark.parametrize("replacement", [None, "cancelled"])
def test_duplicate_and_conflicting_project_dates_are_rejected(history, replacement):
    data = balanced_history()
    extra = data.iloc[[0]].copy()
    if replacement is not None:
        extra.status_group = replacement
    with pytest.raises(ValueError, match=r"duplicate|conflict"):
        fit(history, pd.concat([data, extra], ignore_index=True))


@pytest.mark.parametrize("terminal,next_status", [
    ("operating", "planned"), ("operating", "cancelled"), ("cancelled", "operating")
])
def test_absorbing_status_cannot_be_reversed(history, terminal, next_status):
    data = snapshots({"x": [(0, "planned"), (1, terminal), (2, next_status)]})
    with pytest.raises(ValueError, match="absorbing"):
        fit(history, data)


@pytest.mark.parametrize("column,value", [
    ("project_id", ""), ("project_id", None), ("snapshot_date", None),
    ("snapshot_date", "not-a-date"), ("status_group", "unknown"),
])
def test_malformed_identity_dates_and_status_are_rejected(history, column, value):
    data = balanced_history().astype({"snapshot_date": object})
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        fit(history, data)


def test_identity_is_not_merged_on_operator_or_campus_and_order_is_irrelevant(history):
    data = balanced_history()
    data["operator"] = "same operator"
    data["campus"] = "same campus"
    model = fit(history, data.sample(frac=1, random_state=5))
    assert model["support"]["n_projects"] == 40
    assert model["fit_status"] == "fitted"
    pd.testing.assert_frame_equal(
        query(history, model, "planned", [0, 1, 2, 3]),
        query(history, fit(history, data), "planned", [0, 1, 2, 3]),
    )


def test_competing_risks_are_bounded_and_construction_has_higher_observed_success(history):
    model = fit(history, balanced_history())
    planned = query(history, model, "planned", [0, 1, 2, 3])
    construction = query(history, model, "under_construction", [3])
    assert model["empirically_calibrated"]
    assert planned.completion_probability.tolist() == pytest.approx([0, 0, 0.15, 0.3])
    assert planned.iloc[-1].cancellation_probability == pytest.approx(0.4)
    assert construction.iloc[0].completion_probability == pytest.approx(0.8)
    assert (planned.completion_probability.diff().dropna() >= 0).all()
    assert (planned.completion_probability + planned.cancellation_probability <= 1).all()
    middle = planned.iloc[2]
    assert middle.completion_probability_lower == 0
    assert middle.completion_probability_upper == pytest.approx(0.3)
    assert model["stages"]["planned"]["support"]["n_right_censored"] == 6


def test_right_censored_projects_are_not_counted_as_terminal_failures(history):
    data = snapshots({
        "short": [(0, "planned"), (1, "planned")],
        "complete": [(0, "planned"), (2, "planned"), (3, "operating")],
    })
    model = fit(history, data, min_projects=1)
    result = query(history, model, "planned", [3]).iloc[0]
    assert result.completion_probability == pytest.approx(1, abs=1e-6)
    assert result.cancellation_probability == pytest.approx(0, abs=1e-6)
    assert result.completion_probability_lower == 0.5
    assert result.completion_probability_upper == 1
    assert model["support"]["n_right_censored"] == 1


def test_delayed_stage_changes_preserve_terminal_event_interval(history):
    data = snapshots({"x": [
        (0, "planned"), (1, "under_construction"), (3, "under_construction"),
        (4, "on_hold"), (5, "under_construction"), (7, "operating"), (8, "operating"),
    ]})
    model = fit(history, data, min_projects=1)
    interval = next(x for x in model["event_intervals"] if x["landmark_status"] == "planned")
    assert interval["event_lower_years"] == 5
    assert interval["event_upper_years"] == 7
    assert query(history, model, "planned", [4]).completion_probability.iloc[0] == 0
    mid = query(history, model, "planned", [6]).iloc[0]
    assert mid.completion_probability_lower == 0
    assert mid.completion_probability_upper == 1
    assert mid.completion_probability == pytest.approx(0.5)
    assert model["stages"]["under_construction"]["support"]["n_projects"] == 1


def test_all_censored_cohort_cannot_manufacture_completion_or_extrapolate(history):
    data = snapshots({f"x{i}": [(0, "planned"), (3, "planned")] for i in range(20)})
    model = fit(history, data)
    out = query(history, model, "planned", [0, 1, 3, 4])
    assert out.completion_probability.iloc[:3].tolist() == [0, 0, 0]
    assert out.cancellation_probability.iloc[:3].tolist() == [0, 0, 0]
    assert pd.isna(out.completion_probability.iloc[3])
    assert out.prediction_status.iloc[3] == "beyond_support"
    assert model["stages"]["planned"]["tail_probability"] == pytest.approx(1)


def test_absorbing_predictions_are_exact_even_without_fitted_history(history):
    data = balanced_history()
    model = history.fit_transition_model(data)
    assert query(history, model, "operating", [0, 100]).completion_probability.tolist() == [1, 1]
    assert query(history, model, "cancelled", [0, 100]).cancellation_probability.tolist() == [1, 1]
    assert query(history, fit(history, data), "on_hold", [1]).completion_probability.isna().all()


@pytest.mark.parametrize("years", [[-1], [np.nan], [np.inf], ["2030"]])
def test_prediction_requires_finite_nonnegative_elapsed_years(history, years):
    with pytest.raises(ValueError, match="years"):
        query(history, fit(history, balanced_history()), "planned", years)


def holdout_history():
    train = balanced_history()
    future = snapshots({
        "test-complete": [(0, "planned"), (1, "planned"), (2, "operating")],
        "test-cancel": [(0, "planned"), (1, "cancelled")],
        "test-ambiguous": [(0, "planned"), (3, "operating")],
        "test-censored": [(0, "planned"), (1, "planned")],
    }, start="2022-01-01")
    return pd.concat([train, future], ignore_index=True)


def test_temporal_holdout_scores_only_observed_outcomes_and_reports_coverage(history):
    result = history.temporal_holdout_validation(
        holdout_history(), cutoff_date="2022-01-01", years=[2], complete_history=True,
    )
    score = result["metrics"].iloc[0]
    assert score.n_projects == 4
    assert score.n_predictions == 4
    assert score.n_completion_observed == 2
    assert score.n_cancellation_observed == 3
    assert score.completion_outcome_coverage == 0.5
    assert score.prediction_coverage == 1
    p = result["predictions"].completion_probability.iloc[0]
    assert score.completion_brier == pytest.approx(((1 - p) ** 2 + p ** 2) / 2)
    assert result["model"]["training_end"] == "2022-01-01T00:00:00+00:00"


def test_future_outcomes_and_future_projects_do_not_change_training_fit(history):
    data = holdout_history()
    changed = data.copy()
    future = changed.snapshot_date > pd.Timestamp("2022-01-01", tz="UTC")
    changed.loc[future & changed.status_group.eq("operating"), "status_group"] = "cancelled"
    changed = pd.concat([changed, snapshots({
        "future-only": [(0, "planned"), (2, "operating")],
    }, start="2025-01-01")], ignore_index=True)
    first = history.temporal_holdout_validation(
        data, cutoff_date="2022-01-01", years=[2], complete_history=True,
    )
    second = history.temporal_holdout_validation(
        changed, cutoff_date="2022-01-01", years=[2], complete_history=True,
    )
    assert first["model"] == second["model"]
    columns = ["project_id", "years", "completion_probability", "cancellation_probability"]
    pd.testing.assert_frame_equal(first["predictions"][columns], second["predictions"][columns])
    assert first["metrics"].completion_brier.iloc[0] != second["metrics"].completion_brier.iloc[0]


def test_temporal_holdout_without_history_reports_failure_instead_of_scoring_assumptions(history):
    data = snapshots({"new": [(0, "planned"), (2, "operating")]}, start="2022-01-01")
    result = history.temporal_holdout_validation(
        data, cutoff_date="2022-01-01", years=[2], complete_history=True,
    )
    assert result["model"]["fit_status"] == "insufficient_history"
    assert result["metrics"].n_predictions.iloc[0] == 0
    assert pd.isna(result["metrics"].completion_brier.iloc[0])


def test_total_followup_starts_at_earliest_stage_even_when_initially_on_hold(history):
    data = snapshots({"x": [(0, "on_hold"), (3, "planned"), (4, "operating")]})
    model = fit(history, data, min_projects=1, min_followup_years=2)
    assert model["support"]["max_followup_years"] == 4
    assert model["support"]["n_min_followup_projects"] == 1
    assert model["stages"]["planned"]["fit_status"] == "insufficient_history"
    assert model["stages"]["on_hold"]["fit_status"] == "fitted"


def test_raw_absorbing_projects_are_accepted_without_invented_risk_exposure(history):
    data = snapshots({
        "cancelled-before-intake": [(0, "cancelled"), (4, "cancelled")],
        "operating-before-intake": [(0, "operating"), (4, "operating")],
        "observed-cancel": [(0, "planned"), (3, "cancelled")],
    })
    model = fit(history, data, min_projects=1)
    assert model["support"]["n_initially_absorbing"] == 2
    assert model["support"]["n_at_risk_projects"] == 1
    assert model["support"]["n_cancelled"] == 2
    assert query(history, model, "planned", [3]).cancellation_probability.iloc[0] == 1


def test_horizons_need_adequate_support_not_one_long_unfinished_project(history):
    paths = {f"x{i}": [(0, "planned"), (1, "planned")] for i in range(20)}
    paths["outlier"] = [(0, "planned"), (10, "planned")]
    model = fit(history, snapshots(paths))
    out = query(history, model, "planned", [1, 2])
    assert out.prediction_status.tolist() == ["fitted", "beyond_support"]
    assert out.support_horizon_years.tolist() == [1, 1]


def test_empty_history_missing_schema_and_empty_prediction_cohort(history):
    empty = pd.DataFrame(columns=["project_id", "snapshot_date", "status_group"])
    model = fit(history, empty)
    assert model["fit_status"] == "insufficient_history"
    assert model["support"]["n_projects"] == 0
    assert history.project_probabilities(model, empty, [1]).empty
    validation = history.temporal_holdout_validation(
        empty, cutoff_date="2022-01-01", years=[1], complete_history=True,
    )
    assert validation["metrics"].n_projects.iloc[0] == 0
    with pytest.raises(ValueError, match="missing required"):
        fit(history, empty.drop(columns="snapshot_date"))


@pytest.mark.parametrize("parameters", [
    {"min_projects": 0}, {"min_projects": 1.5}, {"min_projects": True},
    {"min_followup_years": 0}, {"min_followup_years": np.inf},
])
def test_invalid_support_thresholds_are_rejected(history, parameters):
    with pytest.raises(ValueError):
        fit(history, balanced_history(), **parameters)


def test_fit_is_json_serializable_and_does_not_mutate_input(history):
    import json

    data = balanced_history()
    original = data.copy(deep=True)
    model = fit(history, data)
    assert json.loads(json.dumps(model, allow_nan=False)) == model
    pd.testing.assert_frame_equal(data, original)


def test_integer_ids_are_preserved_without_colliding_with_string_ids(history):
    import json

    data = snapshots({
        1: [(0, "planned"), (2, "operating")],
        "1": [(0, "planned"), (2, "cancelled")],
    })
    model = fit(history, data, min_projects=1)
    assert model["support"]["n_projects"] == 2
    assert {row["project_id"] for row in model["event_intervals"]} == {1, "1"}
    records = data.groupby("project_id", sort=False).head(1)
    predictions = history.project_probabilities(model, records, [2])
    assert predictions.project_id.tolist() == [1, "1"]
    assert predictions.completion_probability.tolist() == [0.5, 0.5]
    assert json.loads(json.dumps(model, allow_nan=False)) == model

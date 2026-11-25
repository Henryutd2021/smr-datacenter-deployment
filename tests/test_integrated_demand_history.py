"""Evidence intake must not relabel scenario demand as historically calibrated."""

import importlib
import json
from copy import deepcopy

import pandas as pd
import pytest


def audit(root, cfg, pipeline):
    module = importlib.import_module("smr_dc_learning.integrated.demand_history")
    return module.audit_project_history(root, cfg, pipeline)


def config(**history):
    return {
        "release_date": "2024-01-01", "demand": {
            "history": {"snapshots": "history.csv", "complete_history": True,
                        "min_projects": 2, "min_followup_years": 1.0,
                        "prediction_years": [1.0, 3.0], **history},
            "projection": {"probability_evidence": "scenario_prior_not_empirical_fit"},
        },
    }


def pipeline(project_id="active", status="planned"):
    return pd.DataFrame([{"row_id": project_id, "status_group": status,
                          "realization_probability": 0.25, "avg_load_nominal_mw": 100.0}])


def history_rows():
    return pd.DataFrame([
        ("complete", "2020-01-01", "planned"),
        ("complete", "2021-01-01", "planned"),
        ("complete", "2023-01-01", "operating"),
        ("cancel", "2020-01-01", "planned"),
        ("cancel", "2021-01-01", "planned"),
        ("cancel", "2023-01-01", "cancelled"),
        ("active", "2020-01-01", "planned"),
        ("active", "2024-01-01", "planned"),
    ], columns=["project_id", "snapshot_date", "status_group"])


def write_history(root, data=None):
    data = history_rows() if data is None else data
    data.to_csv(root / "history.csv", index=False)


@pytest.mark.parametrize("snapshots", [None, "absent.csv"])
def test_missing_snapshots_are_not_estimable_and_do_not_use_pipeline_as_history(tmp_path, snapshots):
    before = pipeline()
    result = audit(tmp_path, config(snapshots=snapshots), before)
    summary = result["summary"]
    assert summary["status"] == "not_estimable"
    assert not summary["pipeline_empirically_calibrated"]
    assert not summary["probabilities_applied"]
    assert summary["reasons"]
    assert result["probabilities"].empty
    pd.testing.assert_frame_equal(before, pipeline())


@pytest.mark.parametrize("case", ["missing", "snapshot", "provenance", "unsupported_stage"])
def test_empirical_mode_rejects_inadequate_evidence(tmp_path, case):
    cfg = config()
    cfg["demand"]["projection"]["probability_evidence"] = "empirical"
    records = pipeline()
    if case == "snapshot":
        write_history(tmp_path, history_rows().drop_duplicates("project_id"))
    elif case == "provenance":
        write_history(tmp_path)
        cfg["demand"]["history"]["complete_history"] = False
    elif case == "unsupported_stage":
        write_history(tmp_path)
        records = pipeline(status="under_construction")
    with pytest.raises(ValueError, match=r"empirical.*not estimable"):
        audit(tmp_path, cfg, records)


def test_complete_history_flag_and_support_are_forwarded_without_inference(tmp_path):
    write_history(tmp_path)
    result = audit(tmp_path, config(complete_history=False), pipeline())
    assert result["summary"]["fit_status"] == "incomplete_history"
    assert result["summary"]["support"]["n_cancelled"] == 1
    assert result["probabilities"].completion_probability.isna().all()
    assert audit(tmp_path, config(min_projects=20), pipeline())["summary"]["status"] == "not_estimable"
    with pytest.raises(ValueError, match="complete_history"):
        audit(tmp_path, config(complete_history="true"), pipeline())


def test_diagnostic_probabilities_use_first_stage_landmark_and_leave_inputs_unchanged(tmp_path):
    write_history(tmp_path)
    records = pipeline()
    cfg = config()
    old_records, old_cfg = records.copy(deep=True), deepcopy(cfg)
    result = audit(tmp_path, cfg, records)
    summary, probabilities = result["summary"], result["probabilities"]
    assert summary["status"] == "estimable"
    assert summary["history_fit_available"]
    assert summary["support"]["n_cancelled"] == 1
    assert not summary["annual_integration_ready"]
    assert not summary["pipeline_empirically_calibrated"]
    assert probabilities.years.tolist() == [1.0, 3.0]
    assert probabilities.landmark_date.eq("2020-01-01T00:00:00+00:00").all()
    assert probabilities.elapsed_years_at_as_of.eq(4).all()
    assert not probabilities.is_future_endpoint.any()
    # Three 365.25-day years end six hours before the observed terminal date.
    assert probabilities.iloc[-1].completion_probability == pytest.approx(729.75 / 2190)
    assert probabilities.iloc[-1].cancellation_probability == pytest.approx(729.75 / 2190)
    assert probabilities.iloc[-1].target_date == "2022-12-31T18:00:00+00:00"
    assert probabilities.probability_semantics.eq(
        "unconditional_cumulative_incidence_from_first_observed_stage"
    ).all()
    pd.testing.assert_frame_equal(records, old_records)
    assert cfg == old_cfg
    json.dumps(summary, allow_nan=False)


def test_as_of_excludes_future_events_from_fit_and_identity_matching(tmp_path):
    data = history_rows()
    write_history(tmp_path, data)
    cfg = config(as_of_date="2022-01-01", min_projects=1, prediction_years=[1])
    first = audit(tmp_path, cfg, pipeline())
    data.loc[data.snapshot_date.gt("2022-01-01") & data.status_group.eq("operating"),
             "status_group"] = "cancelled"
    write_history(tmp_path, data)
    second = audit(tmp_path, cfg, pipeline())
    assert first["summary"] == second["summary"]
    pd.testing.assert_frame_equal(first["probabilities"], second["probabilities"])
    assert first["summary"]["n_future_snapshots_excluded"] == 3
    assert first["summary"]["training_end"] == "2021-01-01T00:00:00+00:00"
    assert first["probabilities"].latest_history_date.iloc[0] == "2020-01-01T00:00:00+00:00"


def test_as_of_is_required_without_release_date_and_never_inferred_from_latest_snapshot(tmp_path):
    write_history(tmp_path)
    cfg = config()
    del cfg["release_date"]
    summary = audit(tmp_path, cfg, pipeline())["summary"]
    assert summary["status"] == "not_estimable"
    assert "missing_as_of_date" in summary["reasons"]
    assert summary["training_end"] is None


@pytest.mark.parametrize("case,expected_status", [
    ("unmatched", "missing_stage_landmark"),
    ("conflict", "status_conflict"),
    ("future_pipeline", "pipeline_observed_after_as_of"),
])
def test_missing_landmarks_status_conflicts_and_future_pipeline_records_do_not_get_predictions(
    tmp_path, case, expected_status,
):
    write_history(tmp_path)
    records = pipeline("unknown" if case == "unmatched" else "active")
    if case == "conflict":
        records["status_group"] = "under_construction"
    if case == "future_pipeline":
        records["snapshot_date"] = "2025-01-01"
    result = audit(tmp_path, config(), records)
    assert result["summary"]["status"] == "not_estimable"
    assert result["probabilities"].prediction_status.eq(expected_status).all()
    assert result["probabilities"].completion_probability.isna().all()


def test_unsupported_endpoint_is_explicit_and_rejected_in_empirical_mode(tmp_path):
    write_history(tmp_path)
    cfg = config(prediction_years=[1, 20])
    result = audit(tmp_path, cfg, pipeline())
    assert result["summary"]["status"] == "partial"
    assert result["probabilities"].prediction_status.tolist() == ["fitted", "beyond_support"]
    cfg["demand"]["projection"]["probability_evidence"] = "empirical"
    with pytest.raises(ValueError, match=r"empirical.*not estimable"):
        audit(tmp_path, cfg, pipeline())


def test_csv_preserves_lexical_ids_and_explicit_pipeline_project_identity(tmp_path):
    data = history_rows().replace({"project_id": {"active": "001"}})
    write_history(tmp_path, data)
    records = pipeline("display-row")
    records["project_id"] = "001"
    result = audit(tmp_path, config(), records)
    assert result["summary"]["status"] == "estimable"
    assert result["probabilities"].project_id.eq("001").all()
    assert result["probabilities"].row_id.eq("display-row").all()


def test_invalid_or_conflicting_source_is_rejected_instead_of_hidden_by_scenario_fallback(tmp_path):
    data = history_rows()
    write_history(tmp_path, pd.concat([data, data.iloc[[0]]]))
    with pytest.raises(ValueError, match="duplicate"):
        audit(tmp_path, config(), pipeline())
    write_history(tmp_path, data.drop(columns="snapshot_date"))
    with pytest.raises(ValueError, match="snapshot_date"):
        audit(tmp_path, config(), pipeline())


def test_validation_trains_at_cutoff_and_uses_only_outcomes_available_as_of(tmp_path):
    data = pd.concat([history_rows(), pd.DataFrame([
        ("heldout", "2023-01-01", "planned"),
        ("heldout", "2024-01-01", "operating"),
    ], columns=history_rows().columns)], ignore_index=True)
    write_history(tmp_path, data)
    cfg = config(validation_cutoff="2023-01-01", validation_years=[1])
    validation = audit(tmp_path, cfg, pipeline())["summary"]["validation"]
    assert validation["training_end"] == "2023-01-01T00:00:00+00:00"
    assert validation["n_landmark_cohort_projects"] == 1
    assert validation["metrics"][0]["n_projects"] == 1
    assert validation["metrics"][0]["n_completion_observed"] == 1
    cfg["demand"]["history"]["as_of_date"] = "2023-07-01"
    limited = audit(tmp_path, cfg, pipeline())["summary"]["validation"]
    assert limited["metrics"][0]["n_completion_observed"] == 0
    assert limited["metrics"][0]["completion_brier"] is None
    json.dumps(limited, allow_nan=False)


def test_validation_does_not_reset_the_clock_for_preexisting_stages(tmp_path):
    data = pd.concat([history_rows(), pd.DataFrame([
        ("old-stage", "2020-01-01", "planned"),
        ("old-stage", "2023-01-01", "planned"),
        ("old-stage", "2024-01-01", "operating"),
    ], columns=history_rows().columns)], ignore_index=True)
    write_history(tmp_path, data)
    validation = audit(tmp_path, config(validation_cutoff="2023-01-01"), pipeline())["summary"]["validation"]
    assert validation["n_landmark_cohort_projects"] == 0
    assert validation["n_excluded_preexisting_or_absorbing_projects"] == 3
    assert all(row["n_projects"] == 0 for row in validation["metrics"])


def test_validation_cutoff_after_as_of_is_rejected(tmp_path):
    write_history(tmp_path)
    with pytest.raises(ValueError, match=r"cutoff.*as.of"):
        audit(tmp_path, config(validation_cutoff="2025-01-01"), pipeline())


def test_landmark_uses_current_stage_and_does_not_reset_when_a_hold_resumes(tmp_path):
    rows = []
    for pid, final in [("active", "under_construction"), ("other", "operating")]:
        rows.extend([
            (pid, "2020-01-01", "planned"),
            (pid, "2021-01-01", "under_construction"),
            (pid, "2022-01-01", "on_hold"),
            (pid, "2023-01-01", "under_construction"),
            (pid, "2024-01-01", final),
        ])
    write_history(tmp_path, pd.DataFrame(rows, columns=history_rows().columns))
    out = audit(tmp_path, config(prediction_years=[1]), pipeline(status="under_construction"))
    assert out["summary"]["status"] == "estimable"
    assert out["probabilities"].landmark_date.iloc[0] == "2021-01-01T00:00:00+00:00"


def test_pipeline_observation_before_history_landmark_is_not_silently_ignored(tmp_path):
    write_history(tmp_path)
    records = pipeline()
    records["snapshot_date"] = "2019-01-01"
    out = audit(tmp_path, config(), records)
    assert out["summary"]["status"] == "not_estimable"
    assert out["probabilities"].prediction_status.eq("pipeline_precedes_stage_landmark").all()


def test_null_optional_as_of_uses_explicit_release_date(tmp_path):
    write_history(tmp_path)
    summary = audit(tmp_path, config(as_of_date=None), pipeline())["summary"]
    assert summary["as_of_date"] == "2024-01-01T00:00:00+00:00"
    assert summary["as_of_source"] == "release_date"


def test_empty_csv_and_empty_pipeline_return_structured_audits(tmp_path):
    write_history(tmp_path, history_rows().iloc[:0])
    result = audit(tmp_path, config(), pipeline())
    assert result["summary"]["status"] == "not_estimable"
    assert result["summary"]["support"]["n_projects"] == 0
    write_history(tmp_path)
    empty = audit(tmp_path, config(), pd.DataFrame())
    assert empty["summary"]["status"] == "not_estimable"
    assert empty["probabilities"].empty
    json.dumps(empty["summary"], allow_nan=False)


def test_empirical_projection_is_rejected_even_when_history_is_estimable(tmp_path):
    write_history(tmp_path)
    cfg = config()
    records = pipeline()
    diagnostic = audit(tmp_path, cfg, records)
    assert diagnostic["summary"]["status"] == "estimable"
    cfg["demand"]["projection"]["probability_evidence"] = "empirical"
    with pytest.raises(ValueError, match=r"empirical.*annual.*integration"):
        audit(tmp_path, cfg, records)
    assert records.realization_probability.iloc[0] == 0.25


@pytest.mark.parametrize("available", [False, True])
def test_summary_never_authorizes_empirical_projection_from_diagnostics(tmp_path, available):
    if available:
        write_history(tmp_path)
    summary = audit(tmp_path, config(), pipeline())["summary"]
    assert summary["history_fit_available"] == available
    assert summary["empirical_projection_supported"] is False
    assert summary["empirical_projection_blocker"] == "annual_conditional_profile_integration_not_implemented"
    assert summary["pipeline_empirically_calibrated"] is False
    assert summary["annual_integration_ready"] is False
    json.dumps(summary, allow_nan=False)

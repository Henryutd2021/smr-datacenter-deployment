"""Summary tables and suite/MC exports preserve qualified material-audit outcomes."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from smr_dc_learning.integrated import ledgers as lg, monte_carlo as mc, schema, summaries, suite
from smr_dc_learning.integrated.policy import PolicyCase
from tests.test_integrated_ledger_repairs import fixture, add_batch, add_contract


def saved_run(directory, records, data):
    directory.mkdir()
    frames = lg.build_ledgers(records, data, directory.name)
    for name, frame in frames.items():
        if name in schema.RESULT_LEDGERS:
            schema.RESULT_LEDGERS[name].validate(frame)
        frame.to_csv(directory / f"{name}.csv", index=False)
    head = lg.headline(frames, data)
    (directory / "summary.json").write_text(json.dumps(head))
    (directory / "run_meta.json").write_text(json.dumps({"policy": data.params.policy.to_dict()}))
    return summaries.load_run(directory), head


def test_paper_csv_distinguishes_inapplicable_unobserved_and_nonoptimal(tmp_path):
    records, data = fixture(start=2040, years=10, ptc=0.)
    data.params.policy = PolicyCase("extended", itc_schedule={y: .3 for y in range(2030, 2051)}, support_sunset_year=2050)
    data.params.cfg["success_windows"] = {"calendar_years": [[2040, 2044], [2045, 2049]], "min_gwe": 0.}
    records.solves = [dict(year=2040, status="maxTimeLimit", mip_gap=.2)]
    inapplicable, head = saved_run(tmp_path / "inapplicable", records, data)
    records, data = fixture(years=2, ptc=0.)
    unobserved, _ = saved_run(tmp_path / "unobserved", records, data)
    paper = summaries.policy_summary([inapplicable, unobserved])
    path = tmp_path / "policy_summary.csv"
    paper.to_csv(path, index=False)
    restored = pd.read_csv(path).set_index("run_id")
    assert restored.success_no_project_support.isna().all()
    for field in lg.APPLICABILITY_FIELDS | lg.SOLVER_QUALITY_FIELDS:
        assert field in restored, field
    metric = mc.SUCCESS_DEFAULT
    assert not restored.loc["inapplicable", metric + "_applicable"]
    assert restored.loc["inapplicable", metric + "_status"] == "structurally_not_applicable"
    assert restored.loc["unobserved", metric + "_status"] == "unobserved"
    assert restored.loc["inapplicable", "solver_quality"] == "nonoptimal"
    assert restored.loc["inapplicable", "max_mip_gap"] == head["max_mip_gap"] == .2


def test_paper_csv_keeps_cash_alias_and_complete_future_commitment(tmp_path):
    records, data = fixture(years=2)
    add_batch(records, order=2031, cod=2032, delivery=2033, retire=2036, itc=.2, grant=2.)
    add_contract(records, order=2031, delivery=2033, retire=2036, mw=2.)
    run, head = saved_run(tmp_path / "late_support", records, data)
    paper = summaries.policy_summary([run])
    path = tmp_path / "policy_summary.csv"
    paper.to_csv(path, index=False)
    row = pd.read_csv(path).iloc[0]
    assert row.public_support_usd_per_kw == 2.  # existing name and cash meaning
    fields = [key for key in head if key.startswith(("public_support_", "itc_commit", "ptc_commit", "grant_commit"))]
    assert not set(fields) - set(row.index)
    for field in fields:
        if isinstance(head[field], str):
            assert row[field] == head[field]
        else:
            assert row[field] == pytest.approx(head[field])
    assert row.public_support_commitment_usd_per_kw_ordered > 10 * row.public_support_usd_per_kw
    archived = summaries.policy_summary([dict(summary={}, meta={}, run_id="legacy")]).iloc[0]
    for field in [*fields, *lg.APPLICABILITY_FIELDS, *lg.SOLVER_QUALITY_FIELDS]:
        assert pd.isna(archived[field]), field


@pytest.mark.parametrize("transport", ["object", "nullable_boolean", "csv"])
def test_mc_null_success_survives_transports_without_becoming_failure(tmp_path, transport):
    metric = mc.SUCCESS_DEFAULT
    rows = []
    for case, values in (("A", [True, False, None, pd.NA]), ("B", [False, True, None, pd.NA])):
        rows.extend(dict(draw_id=i, policy_case=case, run_status="completed", **{
            metric: value, metric + "_applicable": i != 3,
            metric + "_status": "structurally_not_applicable" if i == 3 else "unobserved" if i == 4 else "observed",
        }) for i, value in enumerate(values, 1))
    frame = pd.DataFrame(rows)
    if transport == "nullable_boolean":
        frame[metric] = frame[metric].astype("boolean")
        frame[metric + "_applicable"] = frame[metric + "_applicable"].astype("boolean")
    elif transport == "csv":
        path = tmp_path / "draw_results.csv"
        frame.to_csv(path, index=False)
        frame = pd.read_csv(path)
    draws = pd.DataFrame({"draw_id": [1, 2, 3, 4], "wacc": [.05, .06, .07, .08]})
    table = SimpleNamespace(priors=pd.DataFrame({"parameter_id": ["wacc"], "correlation_group": ["finance"]}))
    result = mc.summarize(frame, draws, {"stage": "full"}, ["wacc"], table)
    events = result["policy_success_probability"]
    assert events.n_true.tolist() == events.n_false.tolist() == [1, 1]
    assert events.n_not_applicable.tolist() == events.n_unobserved.tolist() == [1, 1]
    assert events.success_probability.tolist() == [.5, .5]
    assert events.success_probability_all_draws.isna().all()
    assert not (lg.APPLICABILITY_FIELDS & set(result["metric_classification"].metric))
    pairs = result["policy_paired_comparison"].iloc[0]
    assert (pairs.n_paired, pairs.n_not_applicable_pairs, pairs.n_unobserved_pairs) == (2, 1, 1)


def test_suite_family_csv_retains_null_success_qualifiers(tmp_path):
    metric = mc.SUCCESS_DEFAULT
    head = {metric: None, metric + "_applicable": False, metric + "_status": "structurally_not_applicable",
            "public_support_commitment_pv_busd": .1, "solver_quality": "nonoptimal"}
    rows = [dict(task_id=family + "/example", family=family, headline=head, policy_case="P0_48e",
                 objective="private_cost", run_status="completed") for family in ("policies", "matrix", "frontier")]
    suite._summarize(tmp_path, rows, aggregate=False)
    for family, filename in (("policies", "policy_summary.csv"), ("matrix", "matrix_summary.csv"), ("frontier", "frontier_summary.csv")):
        row = pd.read_csv(tmp_path / family / filename).iloc[0]
        assert pd.isna(row[metric])
        assert not row[metric + "_applicable"]
        assert row[metric + "_status"] == "structurally_not_applicable"
        assert row.public_support_commitment_pv_busd == .1
        assert row.solver_quality == "nonoptimal"

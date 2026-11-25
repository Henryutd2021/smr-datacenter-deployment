"""Regression coverage for caller-controlled Monte Carlo job dispatch."""

import pandas as pd
import pytest

from smr_dc_learning.integrated import monte_carlo as mc
from smr_dc_learning.integrated import priors as pr
from tests.test_integrated_model import ROOT, tiny_cfg, tiny_tables


@pytest.mark.parametrize("objective", ["private_cost", "resource_net_of_service_value"])
def test_full_mc_callback_dispatches_existing_jobs_and_processes_returned_rows(tmp_path, objective):
    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq("wacc")].copy()
    table.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    tables = dict(tiny_tables(), dir=tmp_path)
    settings = dict(seed=71, n_draws=1, workers=3, stage="full", policy_cases=["P1_no_support"],
                    prior_source="csv", parameter_ids=["wacc"],
                    metric_types={"dispatch_value": "continuous"})
    calls = []

    def execute_jobs(worker, jobs, workers, log):
        calls.append((worker, jobs, workers, log))
        assert worker is mc._full_job
        assert all(job[4]["objective"] == objective for job in jobs)
        return [dict(draw_id=int(job[2]["draw_id"]), policy_case=job[3], run_status="completed",
                     dispatch_value=10.0 + int(job[2]["draw_id"])) for job in reversed(jobs)]

    result = mc.run_monte_carlo(
        tiny_cfg(decision_years=1), settings, tables, tmp_path / objective,
        overrides={"objective": objective}, activity=False, log=None, execute_jobs=execute_jobs,
    )

    assert len(calls) == 1
    worker, jobs, dispatched_workers, dispatched_log = calls[0]
    assert worker is mc._full_job and len(jobs) == 2
    assert dispatched_workers == 3 and dispatched_log is None
    assert result["results"]["draw_id"].tolist() == [0, 1]
    quantiles = result["policy_comparison_quantiles"].set_index("metric")
    assert quantiles.loc["dispatch_value", "mean"] == pytest.approx(11.0)
    pd.testing.assert_frame_equal(result["results"], pd.read_csv(tmp_path / objective / "draw_results.csv"))

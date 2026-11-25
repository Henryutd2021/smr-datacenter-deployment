"""Scientific invariants of the source-constrained national demand path."""
import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import demand_projection as dp


def inputs():
    clusters = pd.DataFrame([
        dict(site_id="A", avg_load_mw=60.0, operator_class="hyperscale", state_abb="VA", future_weight=1.0),
        dict(site_id="B", avg_load_mw=40.0, operator_class="enterprise", state_abb="TX", future_weight=1.0),
        dict(site_id="F", avg_load_mw=0.0, operator_class="unknown", state_abb="OH", future_weight=1.0),
    ])
    records = pd.DataFrame([
        dict(row_id="p1", cluster_id="A", avg_load_nominal_mw=100.0, realization_probability=0.5,
             realization_category="planned", service_year_central=2028, flexible_class=True,
             training_like=False, capacity_known=True, campus_id="campus1"),
    ])
    macro = pd.DataFrame(dict(year=range(2026, 2032), total_avg_mw=[100, 120, 150, 200, 250, 300]))
    cfg = dict(data_vintage_year=2026, realization_probability={"planned": 0.5},
               projection=dict(ramp_years=2, ramp_method="annual_step", stock_retirement_rate=0.0, stock_efficiency_rate=0.0,
                               reconciliation="condition_odds", realization_mode="expected", seed=18))
    return clusters, records, macro, cfg


def test_annual_macro_closes_without_multiplying_total_by_realization():
    cl, rec, macro, cfg = inputs()
    result = dp.project_demand(rec, cl, macro, cfg)
    p = result["panel"]
    actual = p.groupby("year").demand_expected_mw.sum()
    np.testing.assert_allclose(actual, macro.total_avg_mw)
    assert p.loc[p.year.eq(2031), "demand_unannounced_mw"].sum() == pytest.approx(150.0)
    assert p.loc[p.cluster_id.eq("F") & p.year.eq(2031), "demand_unannounced_mw"].iloc[0] > 0


def test_pipeline_ramps_and_stock_survival_is_separate_from_new_growth():
    cl, rec, macro, cfg = inputs()
    cfg["projection"]["stock_retirement_rate"] = 0.1
    p = dp.project_demand(rec, cl, macro, cfg)["panel"]
    assert p.loc[p.year.eq(2028), "demand_pipeline_expected_mw"].sum() == pytest.approx(25)
    assert p.loc[p.year.eq(2029), "demand_pipeline_expected_mw"].sum() == pytest.approx(50)
    assert p.loc[p.year.eq(2027), "demand_existing_mw"].sum() == pytest.approx(90)


def test_continuous_ramp_uses_annual_integral_not_year_end_capacity():
    cl, rec, macro, cfg = inputs()
    cfg["projection"]["ramp_method"] = "annual_integral"
    p = dp.project_demand(rec, cl, macro, cfg)["panel"].groupby("year").demand_pipeline_expected_mw.sum()
    assert p[2028] == pytest.approx(12.5)
    assert p[2029] == pytest.approx(37.5)
    assert p[2030] == pytest.approx(50.)
    cfg["projection"]["ramp_years"] = .5
    p = dp.project_demand(rec, cl, macro, cfg)["panel"].groupby("year").demand_pipeline_expected_mw.sum()
    assert p[2028] == pytest.approx(37.5)
    assert p[2029] == pytest.approx(50.)


def test_excess_announcements_are_rejected_in_strict_mode():
    cl, rec, macro, cfg = inputs()
    rec["avg_load_nominal_mw"] = 3000.0
    cfg["projection"]["reconciliation"] = "strict"
    with pytest.raises(ValueError, match=r"announced.*macro"):
        dp.project_demand(rec, cl, macro, cfg)


@pytest.mark.parametrize("probability", [0., 1.])
def test_hard_record_probability_cannot_be_overridden_by_generic_priors(probability):
    cl, rec, macro, cfg = inputs()
    rec["realization_probability"] = probability
    audit = dp.project_demand(rec, cl, macro, cfg, {"demand_realization_planned": .2})["projects"]
    assert audit.probability_prior.iloc[0] == probability
    assert audit.probability_proposal.iloc[0] == probability


@pytest.mark.parametrize("status", ["cancelled", "operating", "terminated"])
def test_nonpipeline_status_cannot_enter_annual_projection(status):
    cl, rec, macro, cfg = inputs()
    rec["status_group"] = status
    with pytest.raises(ValueError, match="pipeline status"):
        dp.project_demand(rec, cl, macro, cfg)


def test_conditioned_odds_are_audited_and_never_increase_prior_probability():
    cl, rec, macro, cfg = inputs()
    rec["avg_load_nominal_mw"] = 1000.0
    result = dp.project_demand(rec, cl, macro, cfg)
    audit = result["projects"]
    assert 0 < audit.probability_proposal.iloc[0] < audit.probability_prior.iloc[0]
    assert result["reconciliation"].macro_odds_factor.min() < 1
    np.testing.assert_allclose(result["panel"].groupby("year").demand_expected_mw.sum(), macro.total_avg_mw)


def test_event_draws_keep_complete_projects_and_are_reproducible():
    cl, rec, macro, cfg = inputs()
    macro["total_avg_mw"] = [100, 200, 400, 500, 600, 700]
    cfg["projection"]["realization_mode"] = "events"
    cfg["projection"]["ramp_years"] = 1
    a = dp.project_demand(rec, cl, macro, cfg, draw={"_draw_id": 4})
    b = dp.project_demand(rec, cl, macro, cfg, draw={"_draw_id": 4})
    pd.testing.assert_frame_equal(a["panel"], b["panel"])
    c = dp.project_demand(rec, cl, macro, cfg, draw={"_draw_id": 4, "wacc": 0.15})
    pd.testing.assert_frame_equal(a["panel"], c["panel"])
    assert a["projects"].realized_share.isin([0.0, 1.0]).all()
    assert a["panel"].query("year == 2031").demand_pipeline_expected_mw.sum() in (0, 100)


@pytest.mark.parametrize("draw", [None, {}, {"_draw_id": 0}, {"wacc": 0.15}])
def test_events_mode_keeps_reference_demand_expected_without_nonzero_draw_id(draw):
    cl, rec, macro, cfg = inputs()
    cfg["projection"]["realization_mode"] = "events"
    result = dp.project_demand(rec, cl, macro, cfg, draw=draw)
    assert result["projects"].realized_share.iloc[0] == pytest.approx(0.5)
    assert result["reconciliation"].conditional_sampling_attempts.eq(0).all()
    assert result["reconciliation"].realization_mode_used.eq("expected_reference").all()


@pytest.mark.parametrize("method,ramp,full_year", [
    ("annual_integral", 2, 2030),
    ("annual_integral", 0.5, 2029),
    ("annual_integral", 2.5, 2031),
    ("annual_step", 2, 2029),
    ("annual_step", 0.5, 2028),
])
def test_service_summaries_describe_dates_instead_of_unused_uncertainty_bounds(method, ramp, full_year):
    cl, rec, macro, cfg = inputs()
    cfg["projection"].update(ramp_method=method, ramp_years=ramp)
    result = dp.project_demand(rec, cl, macro, cfg)["panel"]
    a = result.loc[result.cluster_id.eq("A")]
    assert a.first_service_year.eq(2028).all()
    assert a.median_service_year.eq(2028).all()
    assert a.last_full_load_year.eq(full_year).all()
    assert not {"service_year_low", "service_year_high"} & set(result)


def test_order_and_radius_do_not_change_national_total():
    cl, rec, macro, cfg = inputs()
    a = dp.project_demand(rec, cl, macro, cfg)["panel"]
    b = dp.project_demand(rec.iloc[::-1], cl.iloc[::-1], macro, cfg)["panel"]
    pd.testing.assert_frame_equal(a, b)


def test_missing_capacity_is_counted_not_reported_as_observed_zero():
    cl, rec, macro, cfg = inputs()
    rec["capacity_known"] = False
    rec["avg_load_nominal_mw"] = 0.0
    result = dp.project_demand(rec, cl, macro, cfg)
    assert result["reconciliation"].unknown_capacity_records.eq(1).all()
    assert result["projects"].capacity_evidence.iloc[0] == "unknown_not_zero"


def test_future_allocation_override_is_shared_by_every_projection_caller():
    cl, rec, macro, cfg = inputs()
    cfg["future_allocation"] = {"method": "existing_share"}
    out = dp.project_demand(rec, cl, macro, cfg)["panel"]
    assert out.loc[out.cluster_id.eq("F"), "demand_unannounced_mw"].eq(0).all()
    a = out.query("year == 2031 and cluster_id == 'A'").demand_unannounced_mw.iloc[0]
    b = out.query("year == 2031 and cluster_id == 'B'").demand_unannounced_mw.iloc[0]
    assert a / b == pytest.approx(1.5)


def test_post_announcement_growth_is_residual_and_2050_flat_tail_stays_flat():
    cl, rec, _, cfg = inputs()
    cl["future_weight"] = [0.0, 0.0, 1.0]
    years = np.arange(2026, 2071)
    macro = pd.DataFrame({"year": years,
        "total_avg_mw": np.interp(years, [2026, 2030, 2040, 2050, 2070], [100, 300, 500, 800, 800])})
    result = dp.project_demand(rec, cl, macro, cfg)
    totals = result["panel"].groupby("year").sum(numeric_only=True)
    assert totals.loc[2040, "demand_existing_mw"] == 100.0
    assert totals.loc[[2040, 2050, 2070], "demand_pipeline_expected_mw"].eq(50.0).all()
    assert totals.loc[2040, "demand_unannounced_mw"] == 350.0
    assert totals.loc[[2050, 2070], "demand_unannounced_mw"].eq(650.0).all()
    assert result["panel"].loc[~result["panel"].cluster_id.eq("F"), "demand_unannounced_mw"].eq(0.0).all()
    assert len(result["projects"]) == 1  # no invented project records beyond the inventory snapshot
    np.testing.assert_allclose(totals.demand_expected_mw, macro.total_avg_mw)


def test_runtime_overrides_cannot_relabel_scenario_priors_as_empirical():
    cl, rec, macro, cfg = inputs()
    cfg["projection"]["probability_evidence"] = "empirical"
    with pytest.raises(ValueError, match="empirical annual"):
        dp.project_demand(rec, cl, macro, cfg)


def test_invalid_duplicate_years_and_unmapped_records_fail_loudly():
    cl, rec, macro, cfg = inputs()
    with pytest.raises(ValueError, match="unique"):
        dp.project_demand(rec, cl, pd.concat([macro, macro.iloc[[0]]]), cfg)
    rec["cluster_id"] = "missing"
    with pytest.raises(ValueError, match="unmapped"):
        dp.project_demand(rec, cl, macro, cfg)


def test_declining_macro_below_surviving_stock_is_not_silently_clipped():
    cl, rec, macro, cfg = inputs()
    macro.loc[macro.year.eq(2031), "total_avg_mw"] = 50
    with pytest.raises(ValueError, match="surviving stock"):
        dp.project_demand(rec, cl, macro, cfg)


def test_scoped_project_and_cluster_draws_reach_the_new_path():
    cl, rec, macro, cfg = inputs()
    cl["region"] = "PJM"
    draw = {"_object_draws": [
        dict(parameter_id="demand_realization_planned", object_type="demand_record", object_id="p1", value=0.2),
        dict(parameter_id="service_year_shift_years", object_type="demand_record", object_id="p1", value=1),
        dict(parameter_id="existing_load_growth_rate", object_type="cluster", object_id="B", value=-0.1),
    ]}
    result = dp.project_demand(rec, cl, macro, cfg, draw)
    assert result["projects"].probability_prior.iloc[0] == .2
    assert result["projects"].service_year_used.iloc[0] == 2029
    p = result["panel"].set_index(["cluster_id", "year"])
    assert p.loc[("B", 2027), "demand_existing_mw"] == pytest.approx(36)

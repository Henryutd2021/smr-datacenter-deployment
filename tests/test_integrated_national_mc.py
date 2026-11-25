import pandas as pd

from smr_dc_learning.integrated import ROOT
from smr_dc_learning.integrated.demand import load_config
from smr_dc_learning.integrated.monte_carlo import convergence_diagnostics, draw_dict
from smr_dc_learning.integrated.priors import build_uncertainty_priors


def test_reference_and_event_stream_ids_are_not_lost():
    assert draw_dict(pd.Series(dict(draw_id=0, draw_kind="reference", x=1))) == {"x": 1., "_draw_id": 0}
    assert draw_dict(pd.Series(dict(draw_id=3, draw_kind="sampled", x=1)))["_draw_id"] == 3


def test_current_priors_include_macro_and_ramp(tmp_path):
    cfg = load_config(ROOT / "config/integrated/national_demand.yaml")
    table = build_uncertainty_priors(ROOT, cfg, out_dir=tmp_path)["priors"]
    assert {"macro_demand_quantile", "demand_ramp_years_multiplier"} <= set(table.priors.parameter_id)


def test_convergence_is_never_claimed_for_small_or_failed_sample():
    result = pd.DataFrame(dict(draw_id=range(1, 9), policy_case=["P"] * 8, run_status=["completed"] * 8, x=[1.] * 8))
    diagnostic = convergence_diagnostics(result, {"metrics": ["x"], "min_draws": 16})
    assert diagnostic.status.iloc[0] == "insufficient_draws"
    result.loc[0, "run_status"] = "failed"
    assert convergence_diagnostics(result, {"metrics": ["x"], "min_draws": 4}).status.iloc[0] == "failed_or_missing_draws"


def test_convergence_compares_nested_quantiles_and_mean():
    result = pd.DataFrame(dict(draw_id=range(1, 33), policy_case=["P"] * 32, run_status=["completed"] * 32, x=[0.] * 16 + [100.] * 16))
    assert convergence_diagnostics(result, {"metrics": ["x"], "min_draws": 16}).status.iloc[0] == "unstable"

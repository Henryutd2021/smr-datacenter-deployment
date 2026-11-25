"""Reach reports follow the evaluator's delivery-tier switch without changing its edges."""
import pandas as pd
import pytest

from smr_dc_learning.integrated import national_inputs, runner
from tests.test_integrated_pool_eligibility import gated_tables


@pytest.mark.parametrize("spatial, reachable", [(True, False), (False, True)])
def test_diagnostics_respect_tiers_only_when_spatial_constraints_are_enabled(monkeypatch, spatial, reachable):
    cfg, tables, panel = gated_tables()
    cfg["model"].update(allowed_tiers=["T1"], spatial_constraints=spatial)
    tables["edges"] = tables["edges"].assign(delivery_tier="T3")
    panel = panel.assign(candidate_tier="priority_candidate", group_kind="territory_proxy",
                         smr_tiers_deterministic="T1|T2|T3", demand_group_id="G1",
                         demand_pipeline_expected_mw=250.0)
    groups = pd.DataFrame(dict(demand_group_id=["G1"], is_smr_candidate=[True]))
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None,
        reconciliation=pd.DataFrame(), projects=pd.DataFrame(), groups=groups,
        group_years=pd.DataFrame(), group_reconciliation=pd.DataFrame(), full_demand_ledger=panel))
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support")
    # The patch affects reporting only: the evaluator retains its original input.
    assert len(data.edges) > 0
    assert set(data.edges.delivery_tier) == {"T3"}
    diagnostics = data.candidate_edge_diagnostics
    assert bool(diagnostics.usable_edges.gt(0).all()) == reachable
    waterfall = data.smr_reach_waterfall.set_index("stage").mw
    assert bool(waterfall.loc["smr_reachable_candidate_load"] > 0) == reachable
    if not reachable:
        assert diagnostics.reason.eq("delivery_tiers_disabled_for_run").all()
        assert diagnostics.reason_class.eq("run_scope").all()

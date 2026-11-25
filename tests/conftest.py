"""Keep hand-authored planner fixtures separate from national projection tests."""
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def synthetic_planner_projection(monkeypatch):
    """Inject only explicitly marked synthetic panels at the projection boundary.

    Optimization unit tests deliberately modify annual loads to isolate solver
    constraints. A fixture supplying national source tables still runs the real
    projection. Production code has no bypass or legacy reconstruction path.
    """
    from smr_dc_learning.integrated import national_inputs
    real_projection = national_inputs.rebuild_projection

    def project(root, cfg, tables, draw=None):
        if tables.get("_synthetic_panel") and "demand_clusters" not in tables:
            return {
                "panel": tables["demand"].copy(),
                "supply_cohorts": tables.get("supply_cohorts"),
                "outside_price_paths": tables.get("outside_price_paths"),
                "reconciliation": pd.DataFrame(), "projects": pd.DataFrame(),
            }
        return real_projection(root, cfg, tables, draw=draw)

    monkeypatch.setattr(national_inputs, "rebuild_projection", project)

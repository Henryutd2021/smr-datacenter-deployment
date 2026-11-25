"""Production speed settings and explicit reference-backend compatibility."""
import pandas as pd

from smr_dc_learning.integrated import demand, model_backend
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import ROOT, build, tiny_cfg, tiny_tables
from smr_dc_learning.integrated.coordination import Coordinator


def test_production_speed_defaults_preserve_solver_numerics():
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    model = cfg["model"]
    assert model["engine"] == "matrix"
    assert model["separable_blocks"] is True
    assert model["same_window_cache"] is True
    assert model["parallel_counterfactual"] is True
    assert model["reformulations"] == {"retire_elimination": True,
        "aggregate_dispatch": True, "drop_redundant_rows": True}
    assert model["solver"]["gurobi_params"] == {}


def test_missing_engine_uses_matrix_and_pyomo_remains_explicit():
    for engine, backend in ((None, model_backend.MatrixBackend), ("pyomo", model_backend.PyomoBackend)):
        data, learning = build(tiny_cfg(), tiny_tables())
        if engine is None:
            data.params.cfg.pop("engine", None)
        else:
            data.params.cfg["engine"] = engine
        window = BatchWindow(Coordinator(data, learning), data.params.start_year,
                             pd.DataFrame(), {}, {}, 1, no_new_orders=True)
        assert isinstance(window.m, backend)

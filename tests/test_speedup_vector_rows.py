"""Vector bridge rows preserve the loop-built planning model."""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import learning_state, model_backend
from smr_dc_learning.integrated.batch_window import BatchWindow
from smr_dc_learning.integrated.supply_paths import BridgeWindow
from tests.test_integrated_model import ROOT
from tests.test_integrated_supply_paths import setup, technology


REFERENCE_MODEL_FLAGS = dict(separable_blocks=False, same_window_cache=False,
                             reformulations={"retire_elimination": False, "aggregate_dispatch": False,
                                             "drop_redundant_rows": False})


def test_bulk_rows_match_scalar_rows_with_three_term_recurrence():
    bulk = model_backend.MatrixBackend("bulk")
    loop = model_backend.MatrixBackend("loop")
    for backend in (bulk, loop):
        backend.var("x", range(6))
    bulk.var("y", range(6))
    loop.var("y", range(6))
    bulk.rows_pairwise([0, 1], [[6, 2], [7, 0]], [[1, -1], [1, -1]], "==", 0)
    bulk.rows_pairwise([3, 4], [8, 9], [-0.6, -0.8], "<=", [0, 0])
    bulk.rows_bounded([5], 2, "<=", 9)
    # Column order is x[0:6], y[0:6]; keep the scalar reference independent of the bulk writer.
    def col(index):
        return model_backend.Lin({index: 1})

    loop.add(col(0) + col(6) - col(2) == 0)
    loop.add(col(1) + col(7) - col(0) == 0)
    loop.add(col(3) - 0.6 * col(8) <= 0)
    loop.add(col(4) - 0.8 * col(9) <= 0)
    loop.add(2 * col(5) <= 9)
    assert model_backend.canonical_equal(bulk, loop)


def test_vector_rows_reject_bad_data_without_partial_storage():
    backend = model_backend.MatrixBackend("bulk")
    backend.var("x", range(4))
    with pytest.raises(ValueError):
        backend.rows_pairwise([0, 1], [2, 3], [1, np.nan], "<=", 0)
    with pytest.raises(ValueError):
        backend.rows_bounded([0, 1], 1, "<=", [0, -np.inf])
    assert backend.nconstraints() == 0
    backend.rows_bounded([0, 1], 1, "<=", 2)
    assert backend.nconstraints() == 2


def test_vector_bridge_window_matches_loop_and_pyomo(monkeypatch):
    sets = learning_state.build_component_sets(ROOT, ["ipwr77"], "none")
    techs = {"grid": technology(firm_capacity_fraction=0.85),
             "onsite": technology("onsite", firm_capacity_fraction=0.65)}

    def window(engine):
        coord = setup(sets, bridge=True, techs=techs, engine=engine, **REFERENCE_MODEL_FLAGS)
        return BatchWindow(coord, coord.data.params.start_year, pd.DataFrame(), {}, {}, 3, no_new_orders=True)

    vector = window("matrix")
    monkeypatch.setattr(BridgeWindow, "vectorized_rows", False)
    scalar = window("matrix")
    pyomo = window("pyomo")
    assert vector.bridge.assets and vector.m.nconstraints() == scalar.m.nconstraints()
    assert model_backend.canonical_equal(vector.m, scalar.m)
    assert model_backend.canonical_equal(vector.m, pyomo.m)


def test_bridge_window_ignores_investments_outside_its_clusters():
    sets = learning_state.build_component_sets(ROOT, ["ipwr77"], "none")
    coord = setup(sets, bridge=True, engine="matrix", **REFERENCE_MODEL_FLAGS)
    coord.records.bridge_investments.append({"asset_id": "foreign", "cluster_id": "other"})
    coord.records.bridge_exits.append({"asset_id": "foreign", "mw": 3.})
    window = BatchWindow(coord, coord.data.params.start_year, pd.DataFrame(), {}, {}, 3, no_new_orders=True)
    assert "foreign" not in window.bridge.assets


def test_bridge_budget_row_order_is_stable_across_hash_seeds():
    script = """
import hashlib
import pandas as pd
from smr_dc_learning.integrated import learning_state
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import ROOT
from tests.test_integrated_supply_paths import setup, technology
sets = learning_state.build_component_sets(ROOT, ['ipwr77'], 'none')
techs = {'grid': technology(), 'onsite': technology('onsite')}
coord = setup(sets, bridge=True, techs=techs, engine='matrix', separable_blocks=False,
              same_window_cache=False, reformulations={'retire_elimination': False,
              'aggregate_dispatch': False, 'drop_redundant_rows': False})
m = BatchWindow(coord, coord.data.params.start_year, pd.DataFrame(), {}, {}, 3, no_new_orders=True).m
h = hashlib.sha256()
for part in (m._row, m._col, m._coef, m._sense, m._rhs):
    h.update(part)
print(h.hexdigest())
"""
    hashes = []
    for seed in ("1", "2", "3", "4"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        hashes.append(subprocess.check_output([sys.executable, "-c", script], env=env, text=True).strip())
    assert len(set(hashes)) == 1

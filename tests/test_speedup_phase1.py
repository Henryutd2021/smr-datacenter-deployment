"""Phase 1 of the speed-up: memoised lookups must leave the window model byte-identical."""
import concurrent.futures
import copy

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import build, tiny_cfg, tiny_tables
from tests.test_integrated_supply_paths import sets as sets
from tests.test_integrated_supply_paths import setup, technology


def _tiny():
    """One cluster, two sites, no bridge assets: (ModelData, LearningState) from tests/test_integrated_model.py."""
    return build(tiny_cfg(), tiny_tables())


# Bridged (supply_paths) coordinators come from tests/test_integrated_supply_paths.py: `setup(sets, bridge=True)`
# returns a Coordinator whose .data is the ModelData and whose .learning is the LearningState.


def test_batch_window_exposes_write_lp():
    assert callable(getattr(BatchWindow, "write_lp", None))


def test_supply_inputs_memo_returns_the_same_objects_and_values():
    data, _state = _tiny()
    inp = data.supply
    c = data.clusters[0]
    first = inp.options(c, 2031)
    assert inp.options(c, 2031) is first                       # memoised list object
    assert inp.reference(c, 2031) is inp.reference(c, 2031)
    a = inp.path_price(c, "grid", 2035, grid_fallback=True)
    assert inp.path_price(c, "grid", 2035, grid_fallback=True) == a
    assert isinstance(inp.attrs[c], dict)
    assert inp.attrs[c]["clean_firm_requirement"] == str(data.cluster_attr.loc[c].clean_firm_requirement)


@pytest.mark.parametrize("bridge", [False, True])
def test_supply_inputs_memo_matches_a_fresh_computation_in_both_branches(sets, bridge):
    """Without bridge assets options() takes the legacy branch, with them the technology branch; an annual price
    path makes path_price return a value in both. Every memoised result equals a fresh computation."""
    paths = pd.DataFrame([dict(region="PJM", option_id="grid", year=y, price_usd_per_mwh=300. if y < 2035 else 20.)
                          for y in range(2030, 2055)])
    inp = setup(sets, bridge=bridge, paths=paths).data.supply
    assert bool(inp.technologies) is bridge
    for year in (2030, 2031, 2035, 2040):
        options = inp.options("c1", year)
        assert inp.options("c1", year) is options and options == inp._options_uncached("c1", year)
        for option_id in (None, "grid"):
            reference = inp.reference("c1", year, option_id)
            assert inp.reference("c1", year, option_id) is reference
            assert reference == inp._reference_uncached("c1", year, option_id)
        price = inp.path_price("c1", "grid", year, grid_fallback=True)
        assert price is not None and inp.path_price("c1", "grid", year, grid_fallback=True) is price
        assert price == inp._path_price_uncached("c1", "grid", year, grid_fallback=True)
    # grid_fallback is part of the key: an option without its own path borrows the grid path only with the fallback
    assert inp.path_price("c1", "grid_cfe_247", 2040, grid_fallback=True) == inp.path_price("c1", "grid", 2040)
    assert inp.path_price("c1", "grid_cfe_247", 2040) is None
    assert ("c1", 2031) in inp._options and ("c1", 2031, "grid") in inp._reference
    assert ("c1", "grid", 2031, True) in inp._path_price and ("c1", "grid_cfe_247", 2040, False) in inp._path_price
    if bridge:
        year = inp.new_connection_year("c1", "grid")
        assert inp._connection_year[("c1", "grid")] == year == inp._new_connection_year_uncached("c1", "grid")


def test_model_data_memoises_service_values_and_outside_options():
    data, _state = _tiny()
    c = data.clusters[0]
    assert data.smr_service_value(c, 2036) == data.smr_service_value(c, 2036)
    assert data.outside_at(c, 2036) is data.outside_at(c, 2036)
    assert data.attrs is data.supply.attrs
    # D dictionaries are unchanged by vectorisation: recompute one entry the slow way
    pm = data.panel.set_index(["cluster_id", "year"])
    y = data.params.start_year + 3
    row = pm.loc[(c, y)]
    assert data.D[(c, y)] == float(row.demand_existing_mw) + float(row.demand_pipeline_expected_mw) + float(row.get("demand_unannounced_mw", 0.0))


@pytest.mark.parametrize("world", ["tiny_open_turnover", "bridged_cohorts_clean_wtp"])
def test_model_data_memo_matches_a_fresh_computation(sets, world):
    """Every memoised method equals its unchanged body (``_<name>_uncached``) in every horizon year and a memo hit
    returns the identical object. The bridged world has cohort conversion, a clean-firm technology (clean reference
    years) and a speed premium (outside supply not yet available); the tiny world has the open turnover case."""
    if world == "tiny_open_turnover":
        data, _state = _tiny()
    else:
        techs = {"grid": technology(lead_years=3), "clean": technology(lead_years=5, clean_firm=True, variable_om_usd_per_mwh=10.)}
        data = setup(sets, bridge=True, price=100., techs=techs,
                     wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 15.}, "speed_premium_usd_per_mwh": 20.}).data
    for c in data.clusters:
        assert data.clean_service_value(c) is data.clean_service_value(c) == data._clean_service_value_uncached(c)
        for y in data.params.horizon:
            for name in ("service_value", "smr_service_value", "buyer_cap", "convertible_existing", "outside_at", "receiving_capacity"):
                value = getattr(data, name)(c, y)
                assert getattr(data, name)(c, y) is value
                assert value == getattr(data, f"_{name}_uncached")(c, y)
    assert (c, y) in data._service and (c, y) in data._outside_at and c in data._clean_service


def _demand_by_row_lookup(data):
    """The five demand dictionaries with one pandas ``.loc`` row per (cluster, year): the construction before the
    one-pass fill, kept as its reference."""
    p = data.params
    pm = data.panel.set_index(["cluster_id", "year"])
    first, last = int(data.panel.year.min()), int(data.panel.year.max())
    expected = p.cfg.get("demand_basis", "expected") == "expected"
    grouped = "demand_group_id" in data.panel
    residual = float((p.cfg.get("smr_eligibility") or {}).get("regional_residual_share", 0.0))
    applies, share = set(p.migration.get("applies_to", [])), float(p.migration.get("flexible_share", 0.0))
    out = {name: {} for name in ("D", "D_new", "D_new_smr", "D_exist", "Dflex")}
    for c in data.clusters:
        for y in p.horizon:
            row = pm.loc[(c, min(max(y, first), last))]
            existing = float(row.demand_existing_mw)
            announced = float(row.demand_pipeline_expected_mw if expected else row.demand_pipeline_nominal_mw)
            new = announced + float(row.get("demand_unannounced_mw", 0.0))
            flex = float(row.demand_flexible_expected_mw if expected else row.demand_flexible_mw)
            training = min(new, float(row.get("demand_training_like_expected_mw" if expected else "demand_training_like_mw", 0.0)))
            if "new_load" in applies:
                migratable = min(new, flex) * share
            elif "training_like" in applies:
                migratable = training * min(share, float(p.draw.get("training_flexible_share", 1.0)))
            else:
                migratable = 0.0
            out["D_exist"][c, y], out["D_new"][c, y], out["D"][c, y] = existing, new, existing + new
            out["D_new_smr"][c, y] = announced + residual * float(row.get("demand_unannounced_mw", 0.0)) if grouped else new
            out["Dflex"][c, y] = max(migratable, 0.0)
    return out


@pytest.mark.parametrize("case", ["grouped_residual_share", "nominal_new_load_migration", "training_like_migration"])
def test_one_pass_demand_dictionaries_equal_row_lookups_bit_for_bit(case):
    data, _state = _tiny()
    rng = np.random.default_rng(20260924)
    panels = []
    for i in range(3):
        panel = data.demand.assign(cluster_id=f"k{i}")
        for column in ("demand_existing_mw", "demand_pipeline_expected_mw", "demand_pipeline_nominal_mw", "demand_unannounced_mw",
                       "demand_flexible_expected_mw", "demand_flexible_mw", "demand_training_like_expected_mw", "demand_training_like_mw"):
            panel[column] = rng.uniform(0., 900., len(panel))
        panels.append(panel)
    panel = pd.concat(panels, ignore_index=True)
    params = copy.deepcopy(data.params)
    if case == "grouped_residual_share":
        panel["demand_group_id"] = panel.cluster_id
        params.cfg["smr_eligibility"]["regional_residual_share"] = 0.37
    elif case == "nominal_new_load_migration":
        params.cfg["demand_basis"] = "nominal"
        params.migration = dict(flexible_share=0.1, applies_to=["new_load", "training_like"])
    else:
        params.migration = dict(flexible_share=0.4, applies_to=["training_like"])
        params.draw = dict(training_flexible_share=0.3)
    fast = co.ModelData(panel, data.sites, data.edges, params, outside_price_paths=data.outside_price_paths)
    for name, reference in _demand_by_row_lookup(fast).items():
        assert repr(list(getattr(fast, name).items())) == repr(list(reference.items()))    # key order; floats bit for bit
    if case == "grouped_residual_share":
        assert any(fast.D_new_smr[k] != fast.D_new[k] for k in fast.D)                     # the residual-share branch ran
    else:
        assert any(v > 0 for v in fast.Dflex.values())                                     # a migration branch ran


def test_level_price_does_not_touch_pandas_per_year(sets, monkeypatch):
    """level_price reads the cluster tier from the per-run dicts: no pandas ``.loc`` read in its year loop. Every
    ``DataFrame.loc[...]``/``Series.loc[...]`` read goes through ``_LocIndexer.__getitem__``, which records it here."""
    coord = setup(sets, bridge=True)                       # bridged coordinator from tests/test_integrated_supply_paths.py
    data = coord.data
    w = BatchWindow(coord, data.params.start_year, pd.DataFrame(), {}, {}, 3, no_new_orders=True)
    calls = []
    original = pd.core.indexing._LocIndexer.__getitem__   # (pd.DataFrame.loc on the class is a property, not the indexer)
    monkeypatch.setattr(pd.core.indexing._LocIndexer, "__getitem__", lambda self, key: (calls.append(key), original(self, key))[1])
    w.level_price(data.clusters[0], range(2031, 2051), 0.07, buyer=True)
    assert calls == []
    data.cluster_attr.loc[data.clusters[0]]                # the recorder sees a .loc read (the assertion above is not vacuous)
    assert calls == [data.clusters[0]]


def test_parallel_counterfactual_gives_identical_records(sets):
    """The no-SMR counterfactual trajectory in a worker process returns the same buyer_counterfactual rows, in the
    same list position, as the sequential path, and every ledger of the run is identical (level A)."""
    from smr_dc_learning.integrated import ledgers

    seq_coord = setup(sets, bridge=True, parallel_counterfactual=False,
                      separable_blocks=False)   # isolate the worker path from independent-block execution
    seq_records = seq_coord.run()
    seq = seq_records.buyer_counterfactual
    par_coord = setup(sets, bridge=True, parallel_counterfactual=True, separable_blocks=False)
    par_records = par_coord.run()
    par = par_records.buyer_counterfactual
    assert seq and par == seq
    assert par_coord.counterfactual_in_worker is True and seq_coord.counterfactual_in_worker is False
    volatile = ["wall_s", "wall_seconds", "backend", "engine", "solution_cache_hit"]          # run metadata, not results
    expected = ledgers.build_ledgers(seq_records, seq_coord.data, "t14")
    actual = ledgers.build_ledgers(par_records, par_coord.data, "t14")
    assert actual.keys() == expected.keys()
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(actual[name].drop(columns=volatile, errors="ignore"),
                                      frame.drop(columns=volatile, errors="ignore"), check_exact=True, obj=name)


@pytest.mark.parametrize("failing", ["counterfactual", "planner"])
def test_parallel_counterfactual_failures_propagate_and_the_pool_is_shut_down(sets, monkeypatch, failing):
    """A counterfactual that raised in the worker fails the run with its own exception after the current planner batch
    (sequentially it would have failed before the planner started); a failing planner still shuts the pool down."""
    shutdowns = []

    class Pool:                                            # stands in for the one-worker process pool
        def __init__(self, workers, mp_context):
            assert workers == 1 and mp_context.get_start_method() == "spawn"

        def submit(self, fn, snapshot):
            assert fn is co._counterfactual_from_snapshot and isinstance(snapshot, bytes)
            future = concurrent.futures.Future()
            if failing == "counterfactual":
                future.set_exception(RuntimeError("counterfactual failed"))
            return future                                  # a planner failure leaves the worker "running"

        def shutdown(self, wait=True, cancel_futures=False):
            shutdowns.append(wait)

    def planner_fails(self, batch, *, window_years):
        raise ValueError("planner failed")

    monkeypatch.setattr(co, "ProcessPoolExecutor", Pool)
    if failing == "planner":
        monkeypatch.setattr(co.Coordinator, "_decision_batch", planner_fails)
    coord = setup(sets, bridge=True, parallel_counterfactual=True, separable_blocks=False)
    with pytest.raises(RuntimeError if failing == "counterfactual" else ValueError, match=f"{failing} failed"):
        coord.run()
    assert shutdowns == [True] and coord.counterfactual_in_worker is False
    assert coord.records.buyer_counterfactual == []
    if failing == "counterfactual":
        assert {r["year"] for r in coord.records.learning} == {coord.years[0]}   # stopped after the first planner batch

"""Phase 2: the same window model built through the Pyomo backend and the matrix backend.

Structural comparisons use ``model_backend.canonical_equal``: structure exact, floats within
rel 1e-11 (the two engines sum in different orders). Solved runs of the two engines are compared
at level B: objectives within 1e-9 relative, decisions exact, every other float within 1e-9
relative.
"""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import ledgers
from smr_dc_learning.integrated import model_backend as mb
from smr_dc_learning.integrated import params as pp
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import ROOT, build, coordinator, tiny_cfg as base_tiny_cfg, tiny_tables
from tests.test_integrated_review_regressions import one_site
from tests.test_integrated_supply_paths import cohort, setup as supply_setup, technology


REFERENCE_REFORMULATIONS = {"retire_elimination": False, "aggregate_dispatch": False,
                            "drop_redundant_rows": False}


def _reference_settings(overrides):
    """Keep Phase 2 backend parity on its original unsplit row structure."""
    overrides.setdefault("separable_blocks", False)
    overrides.setdefault("same_window_cache", False)
    overrides.setdefault("reformulations", dict(REFERENCE_REFORMULATIONS))
    return overrides


def tiny_cfg(**overrides):
    return base_tiny_cfg(**_reference_settings(overrides))


def setup(*args, **overrides):
    return supply_setup(*args, **_reference_settings(overrides))


@pytest.fixture(scope="module")
def sets():
    """The learning sets of tests/test_integrated_supply_paths.py (no learning)."""
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def _candidate_free(coord, window_years=3):
    year = coord.data.params.start_year
    return BatchWindow(coord, year, pd.DataFrame(), {}, {}, window_years, no_new_orders=True)


def _with_candidates(coord, window_years=3):
    year = coord.data.params.start_year
    coord.learning.advance_to(year - 1)
    fac, onsite = coord._costs(year)
    proj = coord._projects(year, fac, onsite, window_years=window_years, demand_basis="window")
    return BatchWindow(coord, year, proj, fac, onsite, window_years)


def _window(sets, engine):
    """The candidate-free window of a bridged coordinator (supply paths and cohorts); `engine`
    lands in cfg["model"]."""
    return _candidate_free(setup(sets, bridge=True, engine=engine))


def _main_window(sets, engine):
    """A window with SMR candidates: new load at a high outside price makes SMR batches worth
    offering."""
    return _with_candidates(setup(sets, bridge=True, new=True, price=400., engine=engine))


def test_engine_is_a_model_setting_with_matrix_as_the_default(sets):
    base = yaml.safe_load((ROOT / "config/integrated/base.yaml").read_text())["model"]
    assert base["engine"] == "matrix"
    pp.validate_override_keys(base, {"engine": "matrix"})   # --set engine=matrix: a known key
    default = _candidate_free(setup(sets, bridge=True))    # no override: the base.yaml value
    assert isinstance(default.m, mb.MatrixBackend) and default.model is None
    with pytest.raises(ValueError, match=r"model\.engine"):
        _window(sets, "gurobipy")


def test_candidate_free_window_is_structurally_identical_across_backends(sets):
    a = _window(sets, "pyomo")
    b = _window(sets, "matrix")
    assert isinstance(b.m, mb.MatrixBackend) and b.model is None
    assert (a.m.nvariables(), a.m.nconstraints()) == (b.m.nvariables(), b.m.nconstraints())
    assert mb.canonical_equal(a.m, b.m)


def test_main_window_is_structurally_identical_across_backends(sets):
    a = _main_window(sets, "pyomo")
    b = _main_window(sets, "matrix")
    assert len(a.batches) == len(b.batches) > 0
    assert mb.canonical_equal(a.m, b.m)


def test_buyer_limits_are_identical_across_backends(sets):
    a = _main_window(sets, "pyomo")
    b = _main_window(sets, "matrix")
    # The candidate-free baseline that BatchWindow.solve() builds before the buyer limits, solved
    # once (pyomo engine) so that both main windows read the same values through baseline.value();
    # the rolling test below compares each engine with its own baseline.
    baseline = _candidate_free(a.co, a.window_years).solve()
    before = a.m.nconstraints()
    a.allocation.add_bridge_buyer_limits(baseline)
    b.allocation.add_bridge_buyer_limits(baseline)
    assert a.m.nconstraints() == b.m.nconstraints() > before
    assert a.allocation.buyer_limits.keys() == b.allocation.buyer_limits.keys()
    assert set(a.allocation.buyer_limits) == set(a.data.clusters)
    caps = [[row.get("lifecycle_cap") for row in w.allocation.rows.values()] for w in (a, b)]
    assert caps[0] == caps[1] and any(cap is not None for cap in caps[0])
    assert mb.canonical_equal(a.m, b.m)


# Branches the two bridged windows above do not reach. Each variant also checks, on the pyomo
# model, that it reaches the branch it names.
def _legacy_with_fuel_and_national_caps(sets, engine):
    """No supply paths: Grid upper bounds, free outage backup B, fuel supply and the national
    manufacturing ceiling."""
    base = yaml.safe_load((ROOT / "config/integrated/base.yaml").read_text())["model"]
    cfg = tiny_cfg(fuel_supply=base["fuel_supply"], engine=engine,
                   national_manufacturing_cap_mwe_per_yr={2030: 1500, 2035: 3000})
    return _with_candidates(coordinator(*build(cfg, tiny_tables())))


def _learning_slots(sets, engine):
    """Order-clock factory and site learning slots (FactorySlot, SiteSlot) and a manufacturer
    minimum batch (Factory_*)."""
    cfg = tiny_cfg(decision_years=1, lookahead_years=0, manufacturing_limits={"ipwr77": 12},
                   manufacturing_growth=0., learning_clock="order",
                   onsite_learning_milestone="order", engine=engine)
    cfg["model"]["participation"]["manufacturer_min_batch"] = {"ipwr77": 2}
    tables = tiny_tables(outside_price=500., demand_mw=1000.)
    tables["sites"]["earliest_order_year"] = 2030
    tables["sites"]["max_modules_by_archetype"] = json.dumps({"ipwr77": 6})
    tables["edges"]["interconnection_lead_years"] = 1.
    return _with_candidates(coordinator(*build(cfg, tables)), window_years=1)


def _staggered_export_migration(sets, engine):
    """One site serving two clusters over edges energised years apart (Active_* scalars),
    exports on a grid-access edge (X not fixed) and workload migration between them (Mig)."""
    tables = one_site(tiny_tables(outside_price=400., demand_mw=600.))
    demand = tables["demand"].assign(demand_pipeline_expected_mw=100.,
                                     demand_pipeline_nominal_mw=100.,
                                     demand_flexible_expected_mw=50., demand_flexible_mw=50.)
    second = demand.assign(cluster_id="c2", grid_node_id="cluster-c2")
    tables["demand"] = pd.concat([demand, second], ignore_index=True)
    edges = tables["edges"].assign(delivery_asset="grid_access", delivery_tier="T2",
                                   existing_tx_cap_mw_proxy=300.)
    late = edges.assign(cluster_id="c2", edge_id="s_good__c2", cluster_node_id="cluster-c2",
                        interconnection_lead_years=9.)
    tables["edges"] = pd.concat([edges, late], ignore_index=True)
    cfg = tiny_cfg(learning_case="none", migration_case="M1", allow_export=True, engine=engine)
    return _with_candidates(coordinator(*build(cfg, tables)))


def _locked_supplies(sets, engine):
    """Two locked cohorts on different current supplies share the unserved energy (bounded
    LockedShed)."""
    techs = {"grid": technology(existing_capacity_mw=40., max_new_capacity_mw=0.),
             "onsite": technology("onsite", max_new_capacity_mw=0., fuel_usd_per_mwh=100.),
             "other": technology("onsite", existing_capacity_mw=100., max_new_capacity_mw=0.,
                                 fuel_usd_per_mwh=100.)}
    cohorts = [cohort(load_mw=100., contract_end_year=2032),
               cohort(cohort_id="onsite_locked", current_supply="onsite", load_mw=100.,
                      contract_end_year=2032)]
    coord = setup(sets, bridge=True, mode="no_smr", techs=techs, cohorts=cohorts, engine=engine)
    return _candidate_free(coord, window_years=1)


def _existing_cohorts(sets, engine):
    """Existing load in a convertible cohort beside an incumbent grid connection: cohort
    contract slices with switching costs."""
    coord = setup(sets, bridge=True, price=400., cohorts=[cohort(conversion_cost_usd_per_kw=50.)],
                  techs={"grid": technology(existing_capacity_mw=200.)}, engine=engine)
    return _with_candidates(coord)


def _financial_t4(sets, engine):
    """A T4 financial edge: contract matches instead of physical deliveries, no outage backup."""
    tables = one_site(tiny_tables(outside_price=500.))
    tables["edges"] = tables["edges"].assign(delivery_tier="T4", delivery_asset="financial",
                                             eligible_main_case=False)
    cfg = tiny_cfg(allowed_tiers=["T4"], objective="private_cost", engine=engine)
    return _with_candidates(coordinator(*build(cfg, tables)))


def _cohorts_without_bridge(sets, engine):
    """Cohort conversion without supply paths: participation price caps on every contract slice."""
    coord = setup(sets, price=400., cohorts=[cohort(conversion_cost_usd_per_kw=50.)], engine=engine)
    return _with_candidates(coord)


def _technical_bridge(sets, engine):
    """The technical planner (no participation) on a bridged model: payments fixed at the cap."""
    coord = setup(sets, bridge=True, new=True, price=400., mode="technical", engine=engine)
    return _with_candidates(coord)


def _names(w):
    return set(w.model.component_map())


VARIANTS = {
    "legacy_fuel_national": (
        _legacy_with_fuel_and_national_caps,
        lambda w: w.bridge is None and w.batches and not all(v.fixed for v in w.model.B.values())),
    "learning_slots": (
        _learning_slots,
        lambda w: {"FactorySlot", "SiteSlot", "Factory_ipwr77_2030"} <= _names(w)),
    "staggered_export_migration": (
        _staggered_export_migration,
        lambda w: any(name.startswith("Active_") for name in _names(w)) and len(w.model.Mig) > 0
        and not all(v.fixed for v in w.model.X.values())),
    "locked_supplies": (
        _locked_supplies,
        lambda w: len(w.model.LockedShed) > 1),
    "existing_cohorts": (
        _existing_cohorts,
        lambda w: w.batches and any(key[4] != "__new__" for key in w.allocation.rows)),
    "financial_t4": (
        _financial_t4,
        lambda w: w.batches and all(w.ea[e].asset == "financial" for b in w.batches.values()
                                    for e in b.edges)),
    "cohorts_without_bridge": (
        _cohorts_without_bridge,
        lambda w: w.bridge is None and w.participation and w.batches and w.allocation.rows),
    "technical_bridge": (
        _technical_bridge,
        lambda w: w.bridge is not None and not w.participation and w.batches),
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_window_variants_are_structurally_identical_across_backends(sets, variant):
    builder, reaches = VARIANTS[variant]
    a, b = builder(sets, "pyomo"), builder(sets, "matrix")
    assert reaches(a)
    assert len(a.batches) == len(b.batches)
    assert (a.m.nvariables(), a.m.nconstraints()) == (b.m.nvariables(), b.m.nconstraints())
    assert _names(a) == b.m._names           # same component names, incl. Active_<n> and Factory_*
    assert mb.canonical_equal(a.m, b.m)


# -------------------------------------------------------------------------------------------------
# Task 2.5: the matrix engine solves in process, reads back and records
# -------------------------------------------------------------------------------------------------
def test_both_engines_solve_a_window_with_the_same_settings(sets, monkeypatch):
    """BatchWindow.solve() hands the matrix engine's backend to solve_matrix with exactly the
    settings the pyomo engine's model gets (solver_io aside) and records the engine."""
    from smr_dc_learning.integrated import solver as sv

    seen = {}

    def spy(engine):
        def solve(model, **settings):
            seen[engine] = (model, settings)
            return sv.SolveResult("gurobi", "infeasible", None, 0, None)
        return solve

    monkeypatch.setattr(sv, "solve_pyomo", spy("pyomo"))
    monkeypatch.setattr(sv, "solve_matrix", spy("matrix"))
    windows = {}
    for engine in ("pyomo", "matrix"):
        coord = setup(sets, bridge=True, engine=engine)
        coord.data.params.cfg["solver"]["gurobi_params"] = {"Method": 2}
        windows[engine] = w = _candidate_free(coord)
        with pytest.raises(RuntimeError, match="no valid solution"):
            w.solve()
        assert w.co.records.solves[-1]["engine"] == engine
        assert w.co.records.solves[-1]["backend"] == "gurobi"
    (pyomo_model, pyomo_settings), (backend, matrix_settings) = seen["pyomo"], seen["matrix"]
    assert pyomo_model is windows["pyomo"].model and backend is windows["matrix"].m
    assert pyomo_settings.pop("solver_io") == "lp"
    assert pyomo_settings == matrix_settings == dict(
        mip_gap=1e-6, time_limit=30.0, threads=1, mip_gap_abs=10.0, name="gurobi",
        gurobi_params={"Method": 2})


def test_matrix_engine_writes_the_window_with_gurobis_lp_writer(sets, tmp_path):
    """write_lp on the matrix engine is Gurobi's own writer (generic names: a debugging aid, not
    byte-comparable with the pyomo engine's file); read back it has the window's size."""
    gp = pytest.importorskip("gurobipy")
    w = _main_window(sets, "matrix")
    assert w.write_lp(tmp_path / "w.lp") == tmp_path / "w.lp"
    with gp.Env(params={"OutputFlag": 0}) as env, gp.read(str(tmp_path / "w.lp"), env) as model:
        assert (model.NumVars, model.NumConstrs) == (w.m.nvariables(), w.m.nconstraints())
        assert model.NumIntVars == len(w.N) + len(w.On) > 0


# Coordinator.run() with each engine. Every run also solves windows after the start year: frozen
# contracts, prior commitments, bridge exits and earlier-order exports enter a window only from
# the second decision year on.
VOLATILE = ["wall_s", "wall_seconds", "backend", "engine"]   # run metadata, not results
FLOAT_RTOL = 1e-9     # level B
FLOAT_ATOL = 1e-3     # the level-A floor: objective residuals and near-zero NPVs are solver noise


def _export_world(sets, engine):
    """Legacy supply (no bridge), exports allowed on a grid-access edge: the 2030 order exports
    part of its output, so the 2031 and 2032 windows carry an earlier order's export."""
    tables = one_site(tiny_tables(outside_price=200., demand_mw=50.))
    tables["edges"] = tables["edges"].assign(delivery_asset="grid_access", delivery_tier="T2",
                                             existing_tx_cap_mw_proxy=300.)
    cfg = tiny_cfg(learning_case="none", allow_export=True, engine=engine)
    return coordinator(*build(cfg, tables))


def _later(records, year):
    return any(s["year"] > year for s in records.solves)


ROLLING = {
    # name: (coordinator of one engine, what the pyomo run must reach)
    "bridged_new_load": (
        lambda sets, engine: setup(sets, bridge=True, new=True, price=400., engine=engine,
                                   parallel_counterfactual=False),
        lambda r: r.contracts and _later(r, r.contracts[0].order_year)),
    "bridged_existing_load": (       # later windows still offer candidates beside frozen contracts
        lambda sets, engine: setup(sets, bridge=True, engine=engine, parallel_counterfactual=False),
        lambda r: r.contracts and any(s["year"] > 2030 and s["n_pairs"] > 0 for s in r.solves)),
    "existing_cohort": (
        lambda sets, engine: setup(sets, bridge=True, price=400.,
                                   cohorts=[cohort(conversion_cost_usd_per_kw=50.)],
                                   techs={"grid": technology(existing_capacity_mw=200.)},
                                   engine=engine, parallel_counterfactual=False),
        lambda r: r.cohort_conversions and _later(r, 2030)),
    "retiring_bridge": (             # the bridge built in 2030 retires in the 2035 window
        lambda sets, engine: setup(sets, bridge=True, new=True, price=400., engine=engine,
                                   techs={"grid": technology(fixed_om_usd_per_kw_yr=40.)},
                                   parallel_counterfactual=False),
        lambda r: any(x["year"] > 2030 for x in r.bridge_exits)),
    "earlier_order_export": (
        _export_world,
        lambda r: any(f["order_year"] == 2030 and f["export_mw"] > 0 for f in r.project_finance)
        and _later(r, 2030)),
}


def _decisions(r):
    """What a run decided, compared exactly: orders, contracts, bridge assets and exits, cohort
    conversions."""
    return ([(c.site_id, c.design, c.order_year, c.packs, c.cod_year, c.national_unit_index,
              c.contract_id, c.batch_id) for c in r.commitments],
            [(k.contract_id, k.edge_id, k.cohort_id, k.load_kind, k.order_year,
              k.delivery_start_year, k.retire_year, k.packs) for k in r.contracts],
            [x["asset_id"] for x in r.bridge_investments],
            [(x["asset_id"], x["year"]) for x in r.bridge_exits],
            [(x["cohort_id"], x["contract_id"], x["year"]) for x in r.cohort_conversions])


def _assert_same_frame(name, expected, actual):
    """Volatile columns aside: the same columns and rows, non-float columns exact (NaN-aware, as
    the harness compares them), float columns within FLOAT_RTOL relative (FLOAT_ATOL floor)."""
    a = expected.drop(columns=VOLATILE, errors="ignore").reset_index(drop=True)
    b = actual.drop(columns=VOLATILE, errors="ignore").reset_index(drop=True)
    assert list(a.columns) == list(b.columns), name
    assert len(a) == len(b), name
    for column in a.columns:
        if pd.api.types.is_float_dtype(a[column]) or pd.api.types.is_float_dtype(b[column]):
            assert np.allclose(a[column].to_numpy(float), b[column].to_numpy(float),
                               rtol=FLOAT_RTOL, atol=FLOAT_ATOL, equal_nan=True), f"{name}.{column}"
        else:
            assert a[column].equals(b[column]), f"{name}.{column}"


@pytest.mark.parametrize("variant", sorted(ROLLING))
def test_matrix_engine_solves_the_tiny_rolling_run_to_the_pyomo_objective(sets, variant):
    """Level B on complete rolling runs: per-window objectives within 1e-9 relative, the same
    decisions, the same buyer counterfactual and every ledger equal (floats within 1e-9)."""
    builder, reaches = ROLLING[variant]
    coords = {engine: builder(sets, engine) for engine in ("pyomo", "matrix")}
    p, m = (coords[engine].run() for engine in ("pyomo", "matrix"))
    assert reaches(p)
    assert [s["engine"] for s in p.solves] == ["pyomo"] * len(p.solves)
    assert [s["engine"] for s in m.solves] == ["matrix"] * len(m.solves)
    assert {s["backend"] for s in p.solves + m.solves} == {"gurobi"}
    assert [(s["year"], s["mode"]) for s in m.solves] == [(s["year"], s["mode"]) for s in p.solves]
    assert [s["objective_usd"] for s in m.solves] == pytest.approx(
        [s["objective_usd"] for s in p.solves], rel=FLOAT_RTOL, abs=0)
    assert _decisions(m) == _decisions(p)
    # the buyer counterfactual (the no-SMR trajectory, solved with the same engine), every ledger
    _assert_same_frame("buyer_counterfactual", pd.DataFrame(p.buyer_counterfactual),
                       pd.DataFrame(m.buyer_counterfactual))
    expected = ledgers.build_ledgers(p, coords["pyomo"].data, "t25")
    actual = ledgers.build_ledgers(m, coords["matrix"].data, "t25")
    assert actual.keys() == expected.keys()
    for name, frame in expected.items():
        _assert_same_frame(name, frame, actual[name])

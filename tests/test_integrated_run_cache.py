"""A persisted no-SMR cache must never replay rows for changed physics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from smr_dc_learning.integrated import run_cache


def _data():
    cfg = {
        "objective": "private_cost", "start_year": 2030, "decision_years": 2,
        "lookahead_years": 3, "discount_rate_social": 0.04,
        "buyer_discount_rate": 0.07, "wacc": 0.08,
        "existing_load_turnover": {"case": "gradual", "turnover_years": 10},
        "adequacy_states": {"seasonal_peak_factor": 1.2},
        "unserved_penalty_usd_per_mwh": 10000.0,
        "supply_paths": {"enabled": True, "technologies": {"grid": {"capex_usd_per_kw": 1.0}}},
        "solver": {"name": "gurobi", "threads": 4, "method": "auto", "run_memory_gb": 20},
        "parallel_counterfactual": True,
    }
    params = SimpleNamespace(
        cfg=cfg, policy=SimpleNamespace(carbon_price_usd_per_t=10.0,
                                         clean_firm_premium_usd_per_mwh=5.0,
                                         case_id="P0", grant_usd_per_kw=0.0),
        draw={"outside_option_price_multiplier": 1.0},
        price_index={2024: 1.0, 2030: 1.2},
        migration={"allowed_pairs": "same_iso"},
        designs={"ipwr77": {"construction_years": 4, "lifetime_years": 40}},
        horizon=range(2030, 2079),
    )
    panel = pd.DataFrame({"cluster_id": ["a", "a"], "year": [2030, 2031],
                          "demand_existing_mw": [5.0, 6.0], "outside_price_usd_per_mwh": [70.0, 75.0]})
    return SimpleNamespace(
        params=params, panel=panel,
        supply_cohorts=pd.DataFrame({"cluster_id": ["a"], "load_mw": [5.0], "contract_end_year": [2032]}),
        outside_price_paths=pd.DataFrame({"option_id": ["grid"], "year": [2030],
                                          "price_usd_per_mwh": [70.0]}),
        D={("a", 2030): 5.0, ("a", 2031): 6.0},
        D_new={("a", 2030): 0.0, ("a", 2031): 0.0},
        D_new_smr={("a", 2030): 0.0, ("a", 2031): 0.0},
        D_exist={("a", 2030): 5.0, ("a", 2031): 6.0},
        Dflex={("a", 2030): 0.0, ("a", 2031): 0.0},
    )


def test_key_reuses_across_smr_only_policy_and_runtime_settings(tmp_path):
    cache = run_cache.RunCache(tmp_path)
    a = _data()
    b = deepcopy(a)
    b.params.policy.case_id = "P1"
    b.params.policy.grant_usd_per_kw = 1000.0
    b.params.cfg["solver"]["threads"] = 32
    b.params.cfg["solver"]["run_memory_gb"] = 100
    b.params.cfg["parallel_counterfactual"] = False
    b.params.cfg["run_cache_dir"] = "/another/suite/.run_cache"
    assert cache.key(a) == cache.key(b)


def test_key_changes_for_counterfactual_inputs(tmp_path):
    cache = run_cache.RunCache(tmp_path)
    original = cache.key(_data())
    changes = [
        lambda d: setattr(d.params.policy, "carbon_price_usd_per_t", 11.0),
        lambda d: setattr(d.params.policy, "clean_firm_premium_usd_per_mwh", 6.0),
        lambda d: d.params.cfg.__setitem__("objective", "resource_cost"),
        lambda d: d.params.cfg.__setitem__("discount_rate_social", 0.05),
        lambda d: d.params.cfg.__setitem__("buyer_discount_rate", 0.08),
        lambda d: d.params.cfg["existing_load_turnover"].__setitem__("turnover_years", 5),
        lambda d: d.params.cfg["adequacy_states"].__setitem__("seasonal_peak_factor", 1.3),
        lambda d: d.params.cfg.__setitem__("unserved_penalty_usd_per_mwh", 12000.0),
        lambda d: d.params.cfg.__setitem__("lookahead_years", 4),
        lambda d: d.params.cfg.__setitem__("engine", "matrix"),
        lambda d: d.params.cfg["solver"].__setitem__("method", "barrier"),
        lambda d: setattr(d.params, "horizon", range(2030, 2080)),
        lambda d: d.panel.loc.__setitem__((0, "demand_existing_mw"), 6.0),
        lambda d: d.supply_cohorts.loc.__setitem__((0, "contract_end_year"), 2033),
        lambda d: d.outside_price_paths.loc.__setitem__((0, "price_usd_per_mwh"), 71.0),
        lambda d: d.params.price_index.__setitem__(2030, 1.3),
        lambda d: d.params.draw.__setitem__("outside_option_price_multiplier", 1.1),
    ]
    for change in changes:
        data = _data()
        change(data)
        assert cache.key(data) != original


def test_key_separates_kind_year_scope_and_build(tmp_path):
    cache = run_cache.RunCache(tmp_path)
    data = _data()
    keys = {
        cache.key(data),
        cache.key(data, kind="separable_block", year=2030, scope="a"),
        cache.key(data, kind="separable_block", year=2031, scope="a"),
        cache.key(data, kind="separable_block", year=2030, scope="b"),
        cache.key(data, build_id="another-build"),
    }
    assert len(keys) == 5


def test_precomputed_fingerprint_derives_the_same_per_year_key(tmp_path):
    cache = run_cache.RunCache(tmp_path)
    data = _data()
    fingerprint = cache.fingerprint(data, build_id="frozen-build")
    assert cache.entry_key(fingerprint, kind="separable_block", year=2030, scope="a") == cache.key(
        data, kind="separable_block", year=2030, scope="a", build_id="frozen-build"
    )
    assert cache.entry_key(fingerprint, kind="separable_block", year=2031, scope="a") != cache.entry_key(
        fingerprint, kind="separable_block", year=2030, scope="a"
    )


def test_source_edit_invalidates_key(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    model = source / "batch_window.py"
    model.write_text("VALUE = 1\n")
    monkeypatch.setattr(run_cache, "PACKAGE_ROOT", source)
    cache = run_cache.RunCache(tmp_path / "cache")
    first = cache.key(_data())
    model.write_text("VALUE = 2\n")
    assert cache.key(_data()) != first


def test_round_trip_preserves_nonfinite_rows_and_rejects_corruption(tmp_path):
    cache = run_cache.RunCache(tmp_path)
    key = cache.key(_data())
    rows = [{"cluster_id": "a", "year": 2030, "mw": float("nan"), "price": float("inf")},
            {"cluster_id": "b", "year": 2031, "mw": 0.0, "price": float("-inf")}]
    assert cache.get(key) is None
    cache.put(key, rows)
    found = cache.get(key)
    assert pd.isna(found[0]["mw"])
    assert found[0]["price"] == float("inf")
    assert found[1]["price"] == float("-inf")
    cache.path(key).write_text('{"rows": [')
    assert cache.get(key) is None
    cache.put(key, rows)
    cache.path(key).write_bytes(cache.path(key).read_bytes().replace(b'2030', b'2032', 1))
    assert cache.get(key) is None


def test_parallel_writers_publish_complete_records(tmp_path):
    cache = run_cache.RunCache(tmp_path)
    key = cache.key(_data())
    rows = [{"cluster_id": "a", "year": i, "mw": float(i)} for i in range(1000)]

    def write_and_read(_):
        cache.put(key, rows)
        return cache.get(key)

    with ThreadPoolExecutor(max_workers=8) as workers:
        found = list(workers.map(write_and_read, range(16)))
    assert all(value == rows for value in found)
    assert cache.get(key) == rows
    assert not list(Path(tmp_path).glob("*.tmp"))


def test_key_accepts_built_model_data(tmp_path):
    from smr_dc_learning.integrated import learning_state as ls
    from tests.test_integrated_supply_paths import ROOT, setup

    sets = ls.build_component_sets(ROOT, ["ipwr77"], "none")
    data = setup(sets, bridge=True).data
    cache = run_cache.RunCache(tmp_path)
    key = cache.key(data)
    cache.put(key, [{"cluster_id": "c1", "year": 2030, "start_year_cost_usd": 1.0}])
    assert cache.get(cache.key(data)) == [
        {"cluster_id": "c1", "year": 2030, "start_year_cost_usd": 1.0}
    ]

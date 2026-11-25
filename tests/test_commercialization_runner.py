import hashlib
import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.commercialization import ROOT, results, runner
from smr_dc_learning.commercialization.colo import POOL_COLUMNS, POOL_SITE_COLUMNS, ColoPools
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.demand import MEMBER_COLUMNS
from smr_dc_learning.commercialization.runner import git_state, model_fingerprint, run, run_metadata
from smr_dc_learning.commercialization.schema import (
    COLO_CELL_COLUMNS,
    COLO_SLOT_COLUMNS,
    PLANT_COLUMNS,
    CriterionSpec,
    ModelData,
    Solution,
)
from smr_dc_learning.integrated.solver import gurobi_available

DATA = ROOT / load_config()["inputs"]["processed_dir"]
national = pytest.mark.skipif(not DATA.exists() or not gurobi_available(), reason="needs the frozen inputs and Gurobi")
needs_git = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="records git provenance: needs a git checkout")

FILES = ["plants.csv", "contracts.csv", "merchant.csv", "learning.csv", "cohorts.csv", "cash_flows.csv", "funnel.csv", "timing.csv",
         "segments.csv", "colo_pools.csv", "colo_sites.csv", "colo_clusters.csv", "colo_cells.csv", "summary.json", "config.yaml",
         "run_meta.json"]
TIMING_COLUMNS = ["year", "green_mw", "recontract_mw", "contractable_mw", "cap_plants", "fillable_plants"]


# ---- provenance (no solver, no data) --------------------------------------------------------------------------------

def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], capture_output=True, text=True, check=True)


def test_git_state_ignores_changes_outside_code_and_config(tmp_path):
    repo = tmp_path / "repo"
    for d in ("src", "docs"):
        (repo / d).mkdir(parents=True)
    (repo / "src/a.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "src/a.py")
    _git(repo, "commit", "-qm", "init")
    (repo / "docs/notes.md").write_text("draft\n")                 # untracked docs do not make a result dirty
    s = git_state(repo)
    assert len(s["git_commit"]) == 40 and not s["git_dirty"] and s["git_dirty_paths"] == []
    assert "git_diff_sha256" not in s
    (repo / "src/a.py").write_text("x = 2\n")
    s = git_state(repo)
    assert s["git_dirty"] and s["git_dirty_paths"] == ["src/a.py"] and len(s["git_diff_sha256"]) == 64
    (repo / "src/a.py").write_text("x = 3\n")
    assert git_state(repo)["git_diff_sha256"] != s["git_diff_sha256"]             # the hash follows the uncommitted change


def test_source_snapshot_rejects_changed_content(tmp_path):
    from smr_dc_learning.commercialization.provenance import execution_identity
    (tmp_path / "src").mkdir()
    source = tmp_path / "src/model.py"
    source.write_text("COEF = 1\n")
    identity = execution_identity(tmp_path, [load_config()])
    record = dict(source_git=dict(git_commit="abc", git_dirty=True), identity=identity,
                  execution_identity_sha256=identity["sha256"])
    (tmp_path / "source_snapshot.json").write_text(json.dumps(record))
    assert git_state(tmp_path)["snapshot_identity_sha256"] == identity["sha256"]
    source.write_text("COEF = 2\n")
    with pytest.raises(ValueError, match="source snapshot changed"):
        git_state(tmp_path)


def test_execution_identity_tracks_working_directory_and_gurobi_env_bytes(monkeypatch, tmp_path):
    from smr_dc_learning.commercialization.provenance import execution_identity
    root, runtime = tmp_path / "source", tmp_path / "runtime"
    first, second = tmp_path / "cwd_first", tmp_path / "cwd_second"
    for folder in (root, runtime, first, second):
        folder.mkdir()
    cfgs = [load_config()]
    monkeypatch.chdir(first)
    missing = execution_identity(root, cfgs)
    env_path = first / "gurobi.env"
    assert missing.get("ambient_solver_config") == {"path": str(env_path), "sha256": None}
    assert execution_identity(runtime, cfgs)["sha256"] == missing["sha256"]  # root relocation does not rename the ambient path
    env_path.write_bytes(b"Seed 1\n")
    present = execution_identity(root, cfgs)
    assert present["ambient_solver_config"] == {"path": str(env_path), "sha256": hashlib.sha256(b"Seed 1\n").hexdigest()}
    assert present["sha256"] != missing["sha256"] and present["files"] == missing["files"]
    env_path.write_bytes(b"Seed 2\n")
    changed = execution_identity(root, cfgs)
    assert changed["sha256"] != present["sha256"] and changed["files"] == missing["files"]
    env_path.unlink()
    assert execution_identity(root, cfgs)["sha256"] == missing["sha256"]
    monkeypatch.chdir(second)
    moved = execution_identity(root, cfgs)
    assert moved["ambient_solver_config"] == {"path": str(second / "gurobi.env"), "sha256": None}
    assert moved["sha256"] != missing["sha256"]


@pytest.mark.parametrize("present", [False, True])
def test_run_metadata_records_ambient_solver_config_without_contents(monkeypatch, tmp_path, present):
    monkeypatch.chdir(tmp_path)
    env_path = tmp_path / "gurobi.env"
    if present:
        env_path.write_bytes(b"Seed 1\n")
    meta = run_metadata(ROOT, load_config(), SimpleNamespace(hashes={}), wall_s=0.0)
    expected = hashlib.sha256(b"Seed 1\n").hexdigest() if present else None
    assert meta.get("ambient_solver_config") == {"path": str(env_path), "sha256": expected}
    assert "Seed 1" not in json.dumps(meta)


# ---- lens dispatch (fake solvers: no Gurobi, no data) ----------------------------------------------------------------

def _sol(lens, status, objective, meta=None, bound=None):
    empty = pd.DataFrame()
    return Solution(lens, status, objective, bound, None, 2.0, empty, empty, empty, empty, empty, dict(meta or {}))


def _gap(value, lower_bound, status):
    return dict(postsunset_gap_usd=value, postsunset_gap_lower_bound_usd=lower_bound, postsunset_gap_status=status)


def _start(status, bound, gap_lb, gap=None):
    return dict(status=status, objective_usd=None, bound_usd=bound, wall_s=1.0, **_gap(gap, gap_lb, status))


def _fake_l3(calls, gap=0.0, gap_status="optimal", gap_lb=None):
    """Stands in for model.solve_public_min_support with the meta keys it reports. The gap solve's starts: 2056 holds
    its plan, 2050 stopped but can still reach a zero gap, 2045 was cut off and 2040 cannot reach a zero gap."""
    def fake(data, *, objective, workers, **kw):
        calls.append((objective, workers, kw))
        if objective == "min_postsunset_gap":
            if gap is None:
                return _sol("public_min_support", gap_status, None, _gap(None, gap_lb, gap_status))
            starts = {2056: _start("optimal", -25.0, 0.0, gap), 2050: _start("time_limit", -20.0, 0.5),
                      2045: _start("cutoff", 100.0, 0.0), 2040: _start("optimal", 50.0, 3e9)}
            return _sol("public_min_support", "time_limit", -30.0,
                        dict(_gap(gap, gap if gap_lb is None else gap_lb, gap_status), postsunset_gap_mip_gap=0.0,
                             postsunset_gap_by_year={2056: gap}, window_start=2056, presunset_support_usd=28.0, ledger_npv_usd=-30.0,
                             idle_plants=3.0, window_starts=starts, unresolved_starts=[2050], decomposed=True), bound=-25.0)
        if objective == "min_presunset_support":
            return _sol("public_min_support", "time_limit", -27.0,
                        dict(min_support_no_recovery_usd=27.0, min_support_lower_bound_usd=6.0, min_support_status="time_limit",
                             min_support_gap=0.78, window_start=2046, presunset_support_usd=27.0, ledger_npv_usd=-27.0, idle_plants=1.0,
                             unresolved_starts=[2047]))
        return _sol("public_min_support", "optimal", -3.0e9,
                    dict(postsunset_gap_no_support_usd=3.0e9, postsunset_gap_no_support_lower_bound_usd=3.0e9,
                         postsunset_gap_no_support_status="optimal", postsunset_gap_no_support_mip_gap=0.0,
                         postsunset_gap_no_support_by_year={2050: 3.0e9}, window_start=2050, presunset_support_usd=0.0, ledger_npv_usd=-3.0e9,
                         idle_plants=0.0, unresolved_starts=[]))
    return fake


def l3_cfg(workers=3):
    return load_config(overrides={"lens": "public_min_support", "policy": {"case": "P1_no_support"}, "solver": {"l3_workers": workers}})


def l3_solve(monkeypatch, calls, sunset=2035, **fake):
    monkeypatch.setattr(runner.model, "solve_public_min_support", _fake_l3(calls, **fake))
    return runner.solve(SimpleNamespace(criterion=SimpleNamespace(sunset_year=sunset)), l3_cfg())


def test_a_zero_post_sunset_gap_is_the_l3_plan_and_the_minimum_support_follows(monkeypatch):
    calls = []
    sol, companions = l3_solve(monkeypatch, calls, gap=0.4)
    assert [c[0] for c in calls] == ["min_postsunset_gap", "min_presunset_support"]           # elastic first: no NPV-only round
    assert all(c[1] == 3 and c[2] == dict(threads=1, mip_gap=1e-3, time_limit=900.0) for c in calls)   # solver.l3_workers
    assert set(companions) == {"min_support"}                  # the gap plan is the main plan, not a companion
    assert sol.status == "time_limit" and sol.objective_usd == -30.0 and sol.meta["window_start"] == 2056
    # the NPV bound over every L3 plan: the starts that can still reach a zero gap (2056 and 2050), not only the chosen one
    assert sol.bound_usd == -20.0 and sol.mip_gap == pytest.approx(10.0 / 30.0) and sol.wall_s == pytest.approx(4.0)
    rec = sol.meta["l3_solves"]
    assert set(rec) == {"postsunset_gap", "min_support"}
    assert rec["min_support"] == dict(value_usd=27.0, lower_bound_usd=6.0, status="time_limit", npv_status="time_limit", window_start=2046,
                                      ledger_npv_usd=-27.0, idle_plants=1.0, unresolved_starts=[2047], wall_s=2.0)
    assert rec["postsunset_gap"]["value_usd"] == 0.4 and rec["postsunset_gap"]["npv_status"] == "time_limit"
    s = _summary_of(sol)
    assert not s["unresolved"] and s["support_at_incumbent_usd"] == pytest.approx(30.0) and s["support_lower_bound_usd"] == pytest.approx(20.0)
    assert s["min_support_no_recovery_usd"] == 27.0 and s["min_support_status"] == "time_limit" and s["min_support_idle_plants"] == 1.0
    assert s["min_support_lower_bound_usd"] == pytest.approx(20.0)     # the solve's own 6 tightened by the NPV bound of every L3 plan
    assert s["postsunset_gap_usd"] == 0.4 and s["postsunset_gap_no_support_usd"] is None and s["postsunset_gap_support_reducible_usd"] is None
    assert s["idle_plants"] == 3.0 and s["time_limit_hit"]
    # without a sunset there is no pre-sunset support to minimise
    calls.clear()
    _, companions = l3_solve(monkeypatch, calls, sunset=None)
    assert [c[0] for c in calls] == ["min_postsunset_gap"] and companions == {}


def test_a_proven_post_sunset_gap_makes_l3_infeasible_and_prices_it_without_support(monkeypatch):
    calls = []
    sol, companions = l3_solve(monkeypatch, calls, gap=2.0e9)
    assert [c[0] for c in calls] == ["min_postsunset_gap", "min_postsunset_gap_unsupported"]
    assert set(companions) == {"postsunset_gap", "postsunset_gap_no_support"} and companions["postsunset_gap"].objective_usd == -30.0
    assert sol.status == "infeasible" and sol.objective_usd is None and sol.bound_usd is None and sol.plants.empty
    assert set(sol.meta) == {"l3_solves"}                     # no plan, so none of the gap plan's keys
    s = _summary_of(sol)
    assert not s["unresolved"] and s["window_start"] is None and s["idle_plants"] is None and s["support_lower_bound_usd"] is None
    assert s["total_modules"] is None and s["criterion_passed"] is None and s["main_window_gwe_2040_2044"] is None   # no plan: not 0
    assert s["postsunset_gap_usd"] == 2.0e9 and s["postsunset_gap_status"] == "optimal" and s["postsunset_gap_window_start"] == 2056
    assert s["postsunset_gap_idle_plants"] == 3.0 and s["postsunset_gap_no_support_idle_plants"] == 0.0     # the gap plans' idle plants
    assert s["postsunset_gap_no_support_usd"] == 3.0e9 and s["postsunset_gap_no_support_window_start"] == 2050
    assert s["postsunset_gap_support_reducible_usd"] == pytest.approx(1.0e9) and s["min_support_no_recovery_usd"] is None
    assert s["postsunset_gap_at_window_usd"] == pytest.approx(2.0e9 * 1.07 ** 26)
    # a stage 1 that stopped: proven infeasible only when its bound exceeds the tolerance, else unresolved
    sol, _ = l3_solve(monkeypatch, calls, gap=2.0e9, gap_status="time_limit", gap_lb=1.5e9)
    assert sol.status == "infeasible"
    sol, _ = l3_solve(monkeypatch, calls, gap=2.0e9, gap_status="time_limit", gap_lb=0.0)
    assert sol.status == "time_limit" and sol.objective_usd is None and sol.bound_usd == -20.0 and _summary_of(sol)["unresolved"]
    # no gap plan at all: nothing to price without support
    calls.clear()
    sol, companions = l3_solve(monkeypatch, calls, gap=None, gap_status="infeasible")
    assert sol.status == "infeasible" and [c[0] for c in calls] == ["min_postsunset_gap"] and set(companions) == {"postsunset_gap"}


def _summary_of(sol):
    """results.summary of a solution without plants, on a synthetic context."""
    crit = dict(passed=True, main_criterion_passed=True, main_window_gwe={"2040_2044": 0.5, "2045_2049": 0.9}, first_window_start=2056,
                longest_run_years=5, sunset_year=2035, takeoff_year=None, first_order_year=2031, total_modules=60.0)
    no_pools = ColoPools(pd.DataFrame(columns=POOL_COLUMNS), pd.DataFrame(columns=["pool_id", "cluster_id", "colo_mw"]),
                         pd.DataFrame(columns=POOL_SITE_COLUMNS), pd.DataFrame(columns=COLO_CELL_COLUMNS),
                         pd.DataFrame(columns=COLO_SLOT_COLUMNS), 0.0)
    anchor = pd.DataFrame(columns=["cluster_id", "year", "demand_expected_mw", "demand_pipeline_expected_mw", "demand_unannounced_mw",
                                   "is_smr_candidate", "candidate_tier"])
    ctx = SimpleNamespace(cfg=load_config(), policy=SimpleNamespace(case_id="P1_no_support", carbon_usd_per_t=0.0,
                                                                     mandated_premium_usd_per_mwh=0.0),
                          inputs=SimpleNamespace(anchor_demand=anchor), segments=pd.DataFrame(columns=["segment_id", "region", "volume_mw"]),
                          colo=no_pools, members=pd.DataFrame(columns=MEMBER_COLUMNS))
    sol.plants, sol.cohorts, sol.learning = (pd.DataFrame(columns=["region", "mode", "year", "n_plants"]),
                                             pd.DataFrame(columns=["year", "npv_pv_usd"]), pd.DataFrame(columns=["year"]))
    sol.contracts = pd.DataFrame(columns=["segment_id", "region", "mode", "year", "mw"])
    return results.summary(sol, SimpleNamespace(plants=pd.DataFrame(columns=PLANT_COLUMNS), modules_per_plant=6), ctx, crit,
                           pd.DataFrame(columns=results.LEDGER_COLUMNS), pd.DataFrame(columns=["stage", "mw"]))


def test_the_single_run_cli_prints_a_headline_of_summary_keys():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_commercialization_cli", ROOT / "scripts/run_commercialization.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    summary = _summary_of(_sol("public_min_support", "optimal", -5.0))
    assert set(cli.HEADLINE) <= set(summary)
    assert (summary["main_window_gwe_2040_2044"], summary["main_window_gwe_2045_2049"]) == (0.5, 0.9)   # the main windows as scalars


def test_market_and_platform_lenses_pass_their_settings(monkeypatch):
    seen = {}

    def fake_market(data, *, entry_rule=None, **kw):
        seen.update(market=dict(entry_rule=entry_rule, **kw))
        return _sol("market", "optimal", 1.0)

    def fake_platform(data, *, lens, **kw):
        seen.update(platform=dict(lens=lens, **kw))
        return _sol(lens, "optimal", 1.0)
    monkeypatch.setattr(runner.market, "solve_market", fake_market)
    monkeypatch.setattr(runner.model, "solve_platform", fake_platform)
    _, companions = runner.solve(SimpleNamespace(), load_config(overrides={"lens": "market", "market": {"entry_rule": "batch"},
                                                                            "solver": {"time_limit_s": 60}}))
    assert seen["market"] == dict(entry_rule="batch", threads=1, mip_gap=1e-3, time_limit=60.0) and companions == {}
    runner.solve(SimpleNamespace(), load_config())
    assert seen["platform"]["lens"] == "platform" and seen["platform"]["threads"] == 1


# ---- fingerprint and metadata (no solver) ------------------------------------------------------------------------------

def tiny_data(coef=10.0):
    years = [2030, 2031]
    plants = pd.DataFrame([dict(region="R", mode="grid", year=y, delivery_year=y + 5, fixed_pv_usd=1.0, merchant_pv_usd_per_mw=0.0,
                                project_supported=False) for y in years])
    contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=y, delivery_year=y + 5, window="green",
                                   coef_pv_usd_per_mw=coef, haircut=1.0) for y in years])
    segments = pd.DataFrame([dict(segment_id="S", region="R", volume_mw=5.0)])
    return ModelData(years=years, base_year=2030, modules_per_plant=6, plant_output_mw=430.0, plants=plants, contracts=contracts,
                     segments=segments, region_slots=pd.DataFrame([dict(region="R", year=y, cum_plants=2.0) for y in years]),
                     manufacturing_cap_modules={2030: 12.0, 2031: 14.0}, capex_pv_factor={2030: 0.9, 2031: 0.8},
                     learning_modules=np.array([0.0, 6.0]), learning_cost_usd=np.array([0.0, 5e9]), criterion=CriterionSpec(12.0, 5, None),
                     meta=dict(policy="P0_48e"))


def test_model_fingerprint_sees_every_coefficient_and_the_solve_settings_but_not_the_labels():
    cfg = load_config()
    fp = model_fingerprint(tiny_data(), cfg)
    assert len(fp) == 16 and fp == model_fingerprint(tiny_data(), cfg)
    assert model_fingerprint(replace(tiny_data(), meta=dict(policy="other")), cfg) == fp            # meta is a label
    assert model_fingerprint(tiny_data(coef=10.0 + 1e-9), cfg) != fp                                   # any coefficient
    assert model_fingerprint(replace(tiny_data(), capex_pv_factor={2030: 0.9, 2031: 0.81}), cfg) != fp
    assert model_fingerprint(replace(tiny_data(), criterion=CriterionSpec(12.0, 5, 2035)), cfg) != fp
    assert model_fingerprint(replace(tiny_data(), learning_cost_usd=np.array([0.0, 4e9])), cfg) != fp
    assert model_fingerprint(tiny_data(), load_config(overrides={"lens": "market"})) != fp          # another solve
    assert model_fingerprint(tiny_data(), load_config(overrides={"solver": {"time_limit_s": 60}})) != fp


@needs_git
def test_run_metadata_records_provenance_and_extras():
    cfg = load_config()
    meta = run_metadata(ROOT, cfg, SimpleNamespace(hashes={"data/x.parquet": "abc"}), wall_s=1.5, frontier={"target": "deploy"})
    assert len(meta["git_commit"]) == 40 and isinstance(meta["git_dirty_paths"], list) and meta["wall_s"] == 1.5
    assert meta["input_hashes"] == {"data/x.parquet": "abc"} and "source_hashes" not in meta and meta["threads"] == 1
    assert ("git_diff_sha256" in meta) == meta["git_dirty"]
    assert meta["policy"] == cfg["policy"]["case"] and meta["lens"] == "platform" and meta["frontier"] == {"target": "deploy"}


# ---- national smoke runs (frozen inputs + Gurobi) ------------------------------------------------------------------

@pytest.mark.slow
@national
@pytest.mark.parametrize("lens", ["platform", "market"])
def test_national_run_writes_outputs(tmp_path, lens):
    cfg = load_config(overrides={"lens": lens})
    summary = run(ROOT, cfg, tmp_path)
    assert summary["status"] in ("optimal", "time_limit") and not summary["unresolved"] and summary["failed_year"] is None
    for name in FILES:
        assert (tmp_path / name).exists(), name
    meta = json.loads((tmp_path / "run_meta.json").read_text())
    assert meta["lens"] == lens and meta["threads"] == 1 and meta["wall_s"] < 900
    assert len(meta["input_hashes"]) >= 5 and isinstance(meta["git_dirty_paths"], list) and ("git_diff_sha256" in meta) == meta["git_dirty"]
    assert summary["solver_meta"]["n_vars"] < 200000 and "raw_status" not in summary and summary["main_criterion_passed"] is not None
    assert set(summary["ordered_gwe_by_year"]) == {2040, 2050, 2060}
    assert summary["inservice_gwe_by_year"][2050] <= summary["ordered_gwe_by_year"][2050] + 1e-9
    assert summary["market_support"] == [] and summary["wtp_policy_uplift_usd_per_mwh"] == 0.0 and summary["ledger_npv_usd"] is not None
    timing = pd.read_csv(tmp_path / "timing.csv")
    assert list(timing.columns) == TIMING_COLUMNS and len(timing) == 31 and timing.cap_plants.iloc[0] == 2
    assert (timing.green_mw <= timing.contractable_mw + 1e-6).all() and (timing.recontract_mw <= timing.contractable_mw + 1e-6).all()
    fun = pd.read_csv(tmp_path / "funnel.csv").set_index("stage").mw
    assert {"dropped_non_conus", "dropped_ineligible", "dropped_unassigned_ba", "dropped_small_segments", "green_window_eligible",
            "recontract_only", "no_supply_region", "price_test_at_final_cost"} <= set(fun.index)
    assert fun["green_window_eligible"] + fun["recontract_only"] + fun["no_supply_region"] == pytest.approx(fun["contractable"])
    drops = sum(v for k, v in fun.items() if k.startswith("dropped_"))
    assert (fun["national_new_2050"] - fun["outside_increment_basis"] - fun["unannounced_not_contractable"]
            + fun["added_existing_turnover"] - drops) == pytest.approx(fun["contractable"], abs=0.1)        # the upper funnel closes
    assert 0.0 < fun["contractable_of_which_25b_smr_candidate"] < fun["contractable"]
    assert sum(summary["contractable_by_25b_tier_mw"].values()) == pytest.approx(fun["contractable"])
    pools = pd.read_csv(tmp_path / "colo_pools.csv")
    assert len(pools) == summary["n_pools"] > 0 and summary["unpooled_colo_mw"] >= 0.0 and "site_regions" in pools
    assert summary["n_pool_sites"] == len(pd.read_csv(tmp_path / "colo_sites.csv")) >= summary["n_pool_sites_across_border"]
    assert summary["colo_cells_mw"] == pytest.approx(pd.read_csv(tmp_path / "colo_cells.csv").cap_mw.sum())
    plants = pd.read_csv(tmp_path / "plants.csv")
    assert set(plants["mode"][plants["mode"].str.startswith("colo")]) <= set(pools["mode"])
    assert {"contracted_mw", "fill"} <= set(plants.columns) and summary["idle_plants"] is not None
    assert len(summary["model_fingerprint"]) == 16 and meta["model_fingerprint"] == summary["model_fingerprint"]
    cash = pd.read_csv(tmp_path / "cash_flows.csv")
    assert {"revenue_contract", "revenue_tail", "revenue_pre"} <= set(cash.columns) and "revenue" not in cash.columns
    for key in ("revenue_contract_pv_usd", "revenue_tail_pv_usd", "revenue_pre_pv_usd", "revenue_merchant_pv_usd"):
        assert summary[key] is not None and summary[key] >= 0.0, key
    assert summary["guarantee_value_pv_usd"] == 0.0                             # P0_48e: no loan guarantee


@pytest.mark.slow
@national
def test_national_public_min_support_run(tmp_path):
    cfg = load_config(overrides={"lens": "public_min_support", "policy": {"case": "P1_no_support"}})
    summary = run(ROOT, cfg, tmp_path)
    assert summary["status"] in ("optimal", "time_limit", "infeasible") and summary["postsunset_gap_status"] is not None
    assert 2036 <= summary["postsunset_gap_window_start"] <= 2056            # a criterion window after the 2035 sunset
    if summary["objective_usd"] is not None:                    # a zero post-sunset gap: its plan is the L3 plan
        assert summary["main_criterion_passed"] is not None                 # both main windows lie after the sunset
        assert summary["postsunset_gap_usd"] <= results.ZERO_GAP_TOL_USD and summary["window_start"] == summary["postsunset_gap_window_start"]
        assert summary["min_support_no_recovery_usd"] is not None and (tmp_path / "min_support_plants.csv").exists()
        if summary["support_lower_bound_usd"] is not None:
            assert summary["support_at_incumbent_usd"] >= summary["support_lower_bound_usd"] - 1.0
            assert summary["min_support_no_recovery_usd"] >= summary["support_lower_bound_usd"] - 1.0
            assert summary["min_support_lower_bound_usd"] >= summary["support_lower_bound_usd"]
    else:                                                       # infeasible or unresolved: the post-sunset gaps are reported instead
        assert summary["postsunset_gap_usd"] > results.ZERO_GAP_TOL_USD and summary["postsunset_gap_idle_plants"] is not None
        assert (tmp_path / "postsunset_gap_plants.csv").exists() and (tmp_path / "postsunset_gap_no_support_plants.csv").exists()
        assert summary["postsunset_gap_at_window_usd"] == pytest.approx(
            summary["postsunset_gap_usd"] * 1.07 ** (summary["postsunset_gap_window_start"] - 2030))
        assert summary["postsunset_gap_no_support_status"] is not None
        assert summary["public_support_pv_usd"] is None and summary["peak_deficit_usd"] is None   # no plan, no cash ledger
        assert summary["main_criterion_passed"] is None and summary["total_modules"] is None     # nor deployment fields
        assert list(pd.read_csv(tmp_path / "cash_flows.csv").columns) == results.LEDGER_COLUMNS  # its header, without rows
        if summary["postsunset_gap_support_reducible_usd"] is not None:
            assert summary["postsunset_gap_support_reducible_usd"] >= -1.0      # support can only shrink the gap

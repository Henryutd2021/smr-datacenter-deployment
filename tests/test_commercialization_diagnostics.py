"""Post-run quantities: clock, unit, incomplete-plan and evidence-boundary regressions."""
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.config import load_config


def write_run(tmp_path, rows, *, overrides=None, summary_changes=None):
    cfg = load_config(overrides=overrides or {})
    run = tmp_path / "run"
    run.mkdir()
    plants = pd.DataFrame(rows, columns=["region", "mode", "year", "n_plants",
                                         "delivery_year", "contracted_mw", "fill"])
    plants.to_csv(run / "plants.csv", index=False)
    years = range(cfg["horizon"]["first_order_year"], cfg["horizon"]["last_order_year"] + 1)
    pd.DataFrame([dict(year=y, revenue_pv_usd=0.0, fixed_pv_usd=0.0,
                       capex_pv_usd=0.0, npv_pv_usd=0.0) for y in years]).to_csv(
        run / "cohorts.csv", index=False)
    summary = dict(status="optimal", lens="platform", objective_usd=1.0,
                   total_modules=float(plants.n_plants.sum()) * cfg["plant"]["modules_per_plant"],
                   failed_year=None, solver_meta={}, peak_deficit_usd=-123456789.25,
                   peak_deficit_year=2033, payback_year=2048, model_fingerprint="fixture")
    summary.update(summary_changes or {})
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    return run


def analyze(tmp_path, run):
    module = importlib.import_module("smr_dc_learning.commercialization.diagnostics")
    out = tmp_path / "diagnostics"
    meta = module.analyze_run(ROOT, run, out)
    assert meta == json.loads((out / "diagnostics.json").read_text())
    annual = pd.read_csv(out / "annual_constraints.csv")
    return meta, annual[annual.scope == "national"].set_index("year"), annual


def test_first_core_reload_and_retirement_follow_physical_cod_not_late_grid_delivery(tmp_path):
    run = write_run(tmp_path, [("CAISO", "grid", 2030, 1, 2038, 200.0, 0.5)],
                    overrides={"plant": {"economic_life_years": 6}})
    meta, national, annual = analyze(tmp_path, run)
    assert meta["status"] == "available"
    assert national.loc[2034, "repo_fuel_total_thm"] == 0.0
    assert national.loc[2035, "repo_first_core_thm"] == pytest.approx(55.44)
    assert national.loc[2035, "repo_reload_thm"] == 0.0
    assert national.loc[2036, "repo_reload_thm"] == pytest.approx(10.164)
    assert national.loc[2035, "larsen_first_core_thm"] == pytest.approx(54.6)
    assert national.loc[2036, "larsen_reload_thm"] == pytest.approx(12.3)
    assert national.loc[2040, "repo_reload_thm"] == pytest.approx(10.164)
    assert national.loc[2041, "repo_fuel_total_thm"] == 0.0
    assert national.loc[2041, "operating_modules"] == 0
    assert national.loc[2035, "new_cod_modules"] == 6
    assert national.loc[2035, "grid_new_delivery_mw"] == 0.0
    regional = annual[annual.scope == "region"].set_index(["region", "year"])
    assert regional.loc[("CAISO", 2038), "grid_new_delivery_mw"] == 462.0
    assert meta["fuel"]["repo"]["peak_demand_year"] == 2035
    assert meta["fuel"]["repo"]["exceedance_years"] == []


def test_construction_delay_changes_fuel_cod_and_whole_plant_manufacturing_cap(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 2, 2037, 1.0, 0.01)],
                    overrides={"plant": {"construction_delay_years": 2},
                               "manufacturing": {"modules_per_year_first": 14, "growth": 0.0,
                                                 "national_cap_mwe_per_yr": {2030: 10000}}})
    meta, national, _ = analyze(tmp_path, run)
    assert national.loc[2030, "ordered_plants"] == 2
    assert national.loc[2030, "ordered_modules"] == 12
    assert national.loc[2030, "manufacturing_cap_modules"] == 14
    assert national.loc[2030, "manufacturing_cap_whole_plants"] == 2
    assert national.loc[2030, "manufacturing_usable_cap_modules"] == 12
    assert national.loc[2030, "manufacturing_utilization"] == 1.0
    assert national.loc[2031, "cumulative_ordered_plants"] == 2
    assert national.loc[2035, "repo_fuel_total_thm"] == 0.0
    assert national.loc[2037, "repo_first_core_thm"] == pytest.approx(110.88)
    assert meta["manufacturing"]["exceedance_years"] == []


def test_national_mwe_limit_and_non_six_module_plants_are_counted_in_correct_units(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 3, 2035, 1.0, 0.1)],
                    overrides={"plant": {"modules_per_plant": 4},
                               "manufacturing": {"modules_per_year_first": 19,
                                                 "national_cap_mwe_per_yr": {2030: 1000}}})
    _, national, _ = analyze(tmp_path, run)
    assert national.loc[2030, "manufacturing_cap_modules"] == 12
    assert national.loc[2030, "manufacturing_cap_whole_plants"] == 3
    assert national.loc[2030, "ordered_modules"] == 12
    assert national.loc[2035, "repo_first_core_thm"] == pytest.approx(110.88)
    assert national.loc[2035, "grid_new_delivery_mw"] == 924.0


def test_large_initial_fleet_reports_assumed_fuel_supply_exceedance(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 10, 2035, 1.0, 0.1)],
                    overrides={"manufacturing": {"modules_per_year_first": 60,
                                                 "national_cap_mwe_per_yr": {2030: 6000}}})
    meta, national, _ = analyze(tmp_path, run)
    assert national.loc[2035, "leu_assumed_supply_thm"] == 400.0
    assert national.loc[2036, "leu_assumed_supply_thm"] == 520.0
    assert national.loc[2051, "leu_assumed_supply_thm"] == 2500.0
    assert national.loc[2035, "repo_fuel_excess_thm"] == pytest.approx(154.4)
    assert national.loc[2035, "larsen_fuel_excess_thm"] == pytest.approx(146.0)
    assert meta["fuel"]["repo"]["exceedance_years"] == [2035]
    assert meta["fuel"]["larsen"]["first_exceedance_year"] == 2035
    assert meta["fuel_supply"]["evidence_status"] == "structural_assumption"


def test_grid_delivery_counts_only_grid_nameplate_without_availability_or_fill_discount(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 1, 2035, 20.0, 0.1),
                              ("CAISO", "grid", 2031, 2, 2039, 30.0, 0.2),
                              ("PJM", "colo:PJM#1", 2030, 1, 2035, 10.0, 0.1)],
                    overrides={"plant": {"availability": 0.5}})
    meta, national, annual = analyze(tmp_path, run)
    regional = annual[annual.scope == "region"].set_index(["region", "year"])
    assert regional.loc[("PJM", 2035), "grid_new_delivery_mw"] == 462.0
    assert regional.loc[("CAISO", 2039), "grid_new_delivery_mw"] == 924.0
    assert national.grid_new_delivery_mw.sum() == 1386.0
    assert national.loc[2035, "repo_first_core_thm"] == pytest.approx(110.88)
    assert meta["grid_delivery"]["capacity_limit_evaluated"] is False


@pytest.mark.parametrize("changes", [
    {"status": "infeasible", "lens": "public_min_support", "total_modules": None},
    {"status": "time_limit", "objective_usd": None, "total_modules": None},
    {"status": "time_limit", "objective_usd": float("nan")},
    {"status": "time_limit", "objective_usd": float("inf")},
    {"status": "time_limit", "objective_usd": float("-inf")},
    {"status": "time_limit", "unresolved": True},
    {"status": "optimal", "failed_year": 2031, "total_modules": None},
    {"status": "optimal", "solver_meta": {"failed_year": 2031}, "total_modules": None},
])
def test_incomplete_plan_is_unavailable_even_when_partial_plants_are_present(tmp_path, changes):
    changes.update(peak_deficit_usd=None, peak_deficit_year=None, payback_year=None)
    run = write_run(tmp_path, [("PJM", "grid", 2030, 1, 2035, 1.0, 0.1)],
                    summary_changes=changes)
    meta, national, annual = analyze(tmp_path, run)
    assert meta["status"] == "unavailable"
    assert annual.empty and national.empty
    assert meta["fuel"]["repo"]["peak_demand_thm"] is None
    assert meta["fuel"]["repo"]["exceedance_years"] is None
    assert meta["manufacturing"]["peak_utilization"] is None
    assert meta["funding"]["peak_deficit_usd"] is None


def test_feasible_zero_deployment_is_available_and_funding_sign_is_preserved(tmp_path):
    run = write_run(tmp_path, [], summary_changes={"peak_deficit_usd": 0.0,
                                                  "peak_deficit_year": None,
                                                  "payback_year": None})
    meta, national, _ = analyze(tmp_path, run)
    assert meta["status"] == "available"
    assert national.ordered_modules.sum() == 0
    assert meta["fuel"]["repo"]["peak_demand_thm"] == 0.0
    assert meta["fuel"]["repo"]["peak_demand_year"] is None
    assert meta["funding"]["peak_deficit_usd"] == 0.0


def test_time_limited_incumbent_keeps_recorded_funding_without_recalculation(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 1, 2035, 1.0, 0.1)],
                    summary_changes={"status": "time_limit"})
    meta, _, _ = analyze(tmp_path, run)
    assert meta["status"] == "available"
    assert meta["funding"]["peak_deficit_usd"] == -123456789.25
    assert meta["funding"]["peak_deficit_year"] == 2033
    assert meta["funding"]["payback_year"] == 2048


@pytest.mark.parametrize("policy, expected_delivery", [("P0_48e", 2038),
                                                       ("P9_accelerated_interconnection", 2035)])
def test_saved_legacy_plants_reconstruct_grid_year_from_frozen_leads(tmp_path, monkeypatch,
                                                                 policy, expected_delivery):
    module = importlib.import_module("smr_dc_learning.commercialization.diagnostics")
    run = write_run(tmp_path, [("CAISO", "grid", 2030, 1, 2038, 1.0, 0.1)],
                    overrides={"policy": {"case": policy}})
    plants = pd.read_csv(run / "plants.csv").drop(columns="delivery_year")
    plants.to_csv(run / "plants.csv", index=False)
    inp = SimpleNamespace(
        usable_sites=pd.DataFrame([dict(site_id="a", region="CAISO", earliest_order_year=2030,
                                         max_modules_by_archetype='{"ipwr77": 24}')]),
        lead_times=pd.DataFrame([dict(site_id="a", delivery_tier="T2",
                                      interconnection_lead_years=7.01)]),
        price_index={2024: 1.0}, hashes={"frozen-test-input": "test"})
    # Only replace the large on-disk input read; actual lead aggregation and policy code run.
    monkeypatch.setattr(module, "load_inputs", lambda root, cfg: inp)
    meta, national, _ = analyze(tmp_path, run)
    assert national.loc[expected_delivery, "grid_new_delivery_mw"] == 462.0
    assert meta["grid_delivery"]["year_source"] == "reconstructed_frozen_inputs"


def test_cli_writes_the_same_artifact_contract(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 1, 2035, 1.0, 0.1)])
    out = tmp_path / "cli"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_commercialization_constraints.py"),
                           "--run-dir", str(run), "--out-dir", str(out)],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    meta = json.loads((out / "diagnostics.json").read_text())
    assert meta["fuel"]["repo"]["peak_demand_thm"] == pytest.approx(55.44)
    assert Path(out / "annual_constraints.csv").is_file()


def test_fuel_tail_extends_past_last_order_until_physical_retirement(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2060, 1, 2065, 1.0, 0.1)])
    meta, national, _ = analyze(tmp_path, run)
    assert meta["report_years"]["last"] == 2095
    assert national.loc[2065, "repo_first_core_thm"] == pytest.approx(55.44)
    assert national.loc[2094, "repo_reload_thm"] == pytest.approx(10.164)
    assert national.loc[2095, "repo_reload_thm"] == 0.0
    assert pd.isna(national.loc[2061, "manufacturing_cap_modules"])
    assert national.loc[2094, "leu_assumed_supply_thm"] == 2500.0


def test_excess_manufacturing_does_not_get_hidden_by_utilization_clipping(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 3, 2035, 1.0, 0.1)])
    meta, national, _ = analyze(tmp_path, run)
    assert national.loc[2030, "manufacturing_utilization"] == 1.5
    assert national.loc[2030, "manufacturing_excess_modules"] == 6
    assert meta["manufacturing"]["exceedance_years"] == [2030]


@pytest.mark.parametrize("corruption", ["fractional_plants", "missing_cohort", "wrong_total"])
def test_corrupt_complete_plan_inputs_raise_instead_of_reporting_zero(tmp_path, corruption):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 1, 2035, 1.0, 0.1)])
    if corruption == "fractional_plants":
        plants = pd.read_csv(run / "plants.csv")
        plants["n_plants"] = 1.25
        plants.to_csv(run / "plants.csv", index=False)
    elif corruption == "missing_cohort":
        pd.read_csv(run / "cohorts.csv").iloc[:-1].to_csv(run / "cohorts.csv", index=False)
    else:
        summary = json.loads((run / "summary.json").read_text())
        summary["total_modules"] = 77
        (run / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        analyze(tmp_path, run)


def test_impossible_saved_grid_delivery_at_or_after_retirement_is_rejected(tmp_path):
    run = write_run(tmp_path, [("PJM", "grid", 2030, 1, 2041, 1.0, 0.1)],
                    overrides={"plant": {"economic_life_years": 6}})
    with pytest.raises(ValueError, match="retirement"):
        analyze(tmp_path, run)

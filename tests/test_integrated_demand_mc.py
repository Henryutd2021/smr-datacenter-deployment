"""National demand-only propagation, without optimization or silent failed-draw removal."""

import importlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_integrated_macro_demand import fixture_project as fixture_project

from smr_dc_learning.integrated.priors import PriorTable
from smr_dc_learning.integrated.schema import BuildMeta
from smr_dc_learning.integrated.input_provenance import stage_contract

PARAMETERS = (
    "macro_demand_quantile", "demand_realization_under_construction",
    "demand_realization_planned", "demand_realization_gw_scale",
    "service_year_shift_years", "existing_load_growth_rate", "demand_ramp_years_multiplier",
)
ROOT = Path(__file__).resolve().parents[1]


def module():
    return importlib.import_module("smr_dc_learning.integrated.demand_monte_carlo")


def write_fixture_metadata(root, cfg, stages=("demand", "priors")):
    """Record the exact synthetic table build, using the production contract."""
    names = {"demand": ["demand_clusters.csv", "anchor_demand_pipeline_records.csv"],
             "priors": ["uncertainty_priors.csv"]}
    metadata = {"demand": "anchor_demand", "priors": "uncertainty_priors"}
    for stage in stages:
        BuildMeta(stage, source_files=[str(Path(__file__).resolve())],
                  outputs={name: f"built/{name}" for name in names[stage]},
                  parameters={"demand": cfg["demand"]}, config_contract=stage_contract(stage, cfg)
                  ).write(root / "built" / f"build_meta_{metadata[stage]}.json", root)


@pytest.fixture
def mc_project(fixture_project):
    root, cfg, points, _manifest, forecast, save = fixture_project
    reference = points[points.source_id.eq("facility")].copy()
    for case, scale in [("low", 0.8), ("high", 1.2)]:
        for row in reference.to_dict("records"):
            row.update(source_case=case, value_twh=row["value_twh"] * scale)
            points.loc[len(points)] = row
        forecast["scenarios"][case] = deepcopy(forecast["scenarios"]["reference"])
        forecast["scenarios"][case]["near_term"]["source_case"] = case
    save()
    cfg.update(release_date="2026-09-16", output={"processed_dir": "built"})
    cfg["demand"].update(
        years=[2026, 2030], data_vintage_year=2026,
        inventory=dict(source="national", radius_km=50),
        realization_probability={"planned": 0.5, "under_construction": 0.9, "gw_scale_announcement": 0.25},
        projection=dict(reconciliation="condition_odds", realization_mode="events", ramp_years=2,
                        probability_evidence="scenario_prior_not_empirical_fit", seed=123),
    )
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    built = root / "built"
    built.mkdir()
    pd.DataFrame([
        dict(site_id="A", avg_load_mw=60.0, future_weight=1.0),
        dict(site_id="B", avg_load_mw=40.0, future_weight=1.0),
    ]).to_csv(built / "demand_clusters.csv", index=False)
    pd.DataFrame([
        dict(row_id="p", cluster_id="A", status_group="planned", avg_load_nominal_mw=100.0,
             realization_category="planned", realization_probability=0.5, service_year_central=2028,
             flexible_class=True, capacity_known=True, campus_id="campus"),
        dict(row_id="unknown", cluster_id="B", status_group="planned", avg_load_nominal_mw=0.0,
             realization_category="planned", realization_probability=0.5, service_year_central=2028,
             flexible_class=False, capacity_known=False, campus_id="unknown"),
    ]).to_csv(built / "anchor_demand_pipeline_records.csv", index=False)
    rows = []
    supports = [(0.0, 1.0), (.7, .99), (.15, .85), (.02, .65), (-1., 2.), (-.01, .01), (.5, 2.)]
    for parameter, (low, high) in zip(PARAMETERS, supports, strict=True):
        rows.append(dict(parameter_id=parameter, object_type="demand", distribution="uniform",
                         low=low, high=high, bounds=[low, high], correlation_group="demand",
                         factor_loading=-1 if parameter == "demand_ramp_years_multiplier" else 1,
                         apply="absolute", source="synthetic test prior", notes="test"))
    rows.append(dict(parameter_id="wacc", object_type="finance", distribution="constant", value=.07,
                     bounds=[.07, .07], correlation_group="finance", apply="absolute",
                     source="unused synthetic prior", notes="must not be propagated"))
    table = PriorTable.from_mapping({"priors": rows, "correlation_groups": {"demand": {"rho": .6}}})
    table.to_frame().to_csv(built / "uncertainty_priors.csv", index=False)
    write_fixture_metadata(root, cfg)
    return root, cfg


def test_prior_selection_is_explicit_correlated_reproducible_and_keeps_reference(mc_project):
    root, _ = mc_project
    m = module()
    table = m.demand_prior_table(root / "built/uncertainty_priors.csv")
    assert set(table.priors.parameter_id) == set(PARAMETERS)
    a = table.sample(1024, seed=7)
    b = table.sample(1024, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a.draw_id.tolist() == list(range(1025))
    assert a.iloc[0].draw_kind == "prior_median_reference"
    sampled = a[a.draw_id > 0]
    assert sampled.macro_demand_quantile.corr(sampled.demand_ramp_years_multiplier) < -.2
    assert sampled.demand_realization_planned.corr(sampled.demand_realization_under_construction) > .2


def test_missing_implemented_prior_is_not_silently_ignored(mc_project):
    root, _ = mc_project
    path = root / "built/uncertainty_priors.csv"
    prior = pd.read_csv(path)
    prior[prior.parameter_id.ne("macro_demand_quantile")].to_csv(path, index=False)
    with pytest.raises(ValueError, match="macro_demand_quantile"):
        module().demand_prior_table(path)


@pytest.mark.parametrize("changes", [
    {"inventory": dict(source="other", radius_km=50)},
    {"inventory": dict(source="national", radius_km=100)},
    {"data_vintage_year": 2027},
    {"pipeline_calibration_factor": 1.5},
    {"unknown_capacity_imputation": {"enabled": True}},
    {"service_year_lag_years": {"planned": 5}},
    {"future_allocation": {"method": "existing_share"}},
    {"pipeline_statuses": ["planned"]},
    {"gw_scale_threshold_mw": 2000},
    {"latency_class_by_operator_class": {"hyperscale": "flexible"}},
])
def test_inventory_or_record_changes_require_rebuild_before_sampling(mc_project, changes):
    root, cfg = mc_project
    cfg["demand"].update(changes)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    # Removing the priors makes it observable that validation precedes sampling intake.
    (root / "built/uncertainty_priors.csv").unlink()
    out = root / "stale-inventory"
    with pytest.raises(ValueError, match="rebuild"):
        module().run_demand_monte_carlo(root, "config.yaml", n_draws=1, workers=1, out_dir=out, log=None)
    assert not out.exists()


@pytest.mark.parametrize("metadata", [None, "not json", "{}", '{"parameters": {"demand": null}}'])
def test_missing_or_invalid_inventory_provenance_fails_before_sampling(mc_project, metadata):
    root, _ = mc_project
    path = root / "built/build_meta_anchor_demand.json"
    if metadata is None:
        path.unlink()
    else:
        path.write_text(metadata)
    (root / "built/uncertainty_priors.csv").unlink()
    with pytest.raises(ValueError, match="provenance"):
        module().run_demand_monte_carlo(root, "config.yaml", n_draws=1, workers=1,
                                        out_dir=root / "missing-provenance", log=None)


def test_runtime_projection_settings_do_not_require_inventory_rebuild(mc_project):
    root, cfg = mc_project
    cfg["demand"]["years"] = [2026, 2029]
    cfg["demand"]["macro"]["scenario"] = "high"
    cfg["demand"]["projection"].update(ramp_years=1.5, ramp_method="annual_integral")
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    result = module().run_demand_monte_carlo(root, "config.yaml", n_draws=1, workers=1,
                                            out_dir=root / "runtime-overrides", log=None)
    assert result["draw_status"].run_status.eq("completed").all()
    assert result["annual"].year.max() == 2029
    meta = result["metadata"]
    assert str(root / "built/build_meta_anchor_demand.json") in meta["input_hashes"]
    assert meta["input_build_metadata"]["build_meta_anchor_demand.json"]["parameters"]["demand"]["years"] == [2026, 2030]


def test_draw_propagation_closes_macro_and_preserves_zero_unknown_counts(mc_project):
    root, cfg = mc_project
    cl = pd.read_csv(root / "built/demand_clusters.csv")
    rec = pd.read_csv(root / "built/anchor_demand_pipeline_records.csv")
    result = module().propagate_draw(root, cfg, cl, rec, {
        "draw_id": 3, "draw_kind": "sampled", "macro_demand_quantile": .5,
        "demand_realization_planned": 0.,
    }, record_sample_ids=["p"])
    annual = result["annual"]
    assert result["status"]["run_status"] == "completed"
    assert annual.total_avg_mw.iloc[-1] == pytest.approx(40000)
    assert annual.announced_modelled_mw.eq(0).all()
    assert annual.n_probability_zero.eq(2).all()
    assert annual.unknown_capacity_records.eq(1).all()
    assert annual.conditional_sampling_attempts.ge(1).all()
    np.testing.assert_allclose(annual.total_avg_mw,
                               annual.stock_mw + annual.announced_modelled_mw + annual.unannounced_unresolved_mw)
    assert result["project_sample"].row_id.tolist() == ["p"]
    assert "probability_proposal" in result["project_sample"]
    assert result["project_sample"].columns.is_unique
    assert annual.columns.is_unique
    assert "probability_conditioned" not in result["project_sample"]
    assert "announced_conditioned_expected_mw" not in annual


def test_failed_draw_retains_macro_rows_errors_and_missing_components(mc_project):
    root, cfg = mc_project
    result = module().propagate_draw(
        root, cfg, pd.read_csv(root / "built/demand_clusters.csv"),
        pd.read_csv(root / "built/anchor_demand_pipeline_records.csv"),
        {"draw_id": 5, "draw_kind": "sampled", "existing_load_growth_rate": 1.0},
    )
    assert result["status"]["run_status"] == "failed"
    assert "surviving stock" in result["status"]["error_message"]
    assert result["annual"].year.tolist() == list(range(2026, 2031))
    assert result["annual"].run_status.eq("failed").all()
    assert result["annual"].total_avg_mw.notna().all()
    assert result["annual"].announced_modelled_mw.isna().all()


def test_quantiles_exclude_reference_and_disclose_failures_and_convergence():
    m = module()
    annual = pd.DataFrame([
        dict(draw_id=i, year=2030, run_status=status, total_avg_mw=value, announced_modelled_mw=value)
        for i, status, value in [(0, "completed", 999.), (1, "completed", 10.),
                                  (2, "completed", 20.), (3, "failed", 500.)]
    ])
    out = m.scenario_quantiles(annual)
    row = out[out.metric.eq("total_avg_mw")].iloc[0]
    assert [row.p10, row.p50, row.p90] == pytest.approx([11, 15, 19])
    assert row.n_attempted == 3 and row.n_completed == 2 and row.n_failed == 1
    assert row.interpretation == "scenario_quantiles_of_successful_draws_not_confidence_intervals"
    status = annual.assign(total_avg_mw_last=annual.total_avg_mw,
                           announced_mw_last=annual.announced_modelled_mw)
    convergence = m.demand_convergence(status)
    assert convergence.status.eq("failed_or_missing_draws").all()
    assert convergence.n_attempted.eq(3).all()


def test_process_counts_are_positive_and_capped_to_physical_cores(monkeypatch):
    m = module()
    monkeypatch.setattr(m, "physical_core_count", lambda: 3)
    assert m.worker_count(100, 129) == 3
    assert m.worker_count(None, 2) == 2
    with pytest.raises(ValueError, match="workers"):
        m.worker_count(0, 129)


def test_shared_function_hash_ignores_unrelated_solver_edits_but_detects_helper_changes(tmp_path):
    path = tmp_path / "shared.py"
    path.write_text("def validate(value):\n    return value > 0\n\ndef solver():\n    return 1\n")
    original = module()._function_hashes({path: "validate"})
    path.write_text("def solver():\n    return 2\n\ndef validate(value):\n    return value > 0\n")
    assert module()._function_hashes({path: "validate"}) == original
    path.write_text("def solver():\n    return 2\n\ndef validate(value):\n    return value >= 0\n")
    assert module()._function_hashes({path: "validate"}) != original


def test_convergence_checks_both_requested_years_not_only_stable_last_year():
    status = pd.DataFrame({
        "draw_id": range(129), "run_status": "completed",
        "total_avg_mw_last": 100., "announced_mw_last": 10.,
    })
    annual = pd.DataFrame([
        dict(draw_id=i, year=year, total_avg_mw=99999. if i == 0 else
             (50. if i <= 64 else 150.) if year == 2050 else 100.,
             announced_modelled_mw=99999. if i == 0 else 10.)
        for i in range(129) for year in (2050, 2070)
    ])
    result = module().demand_convergence(status, annual).set_index("metric")
    assert result.loc["total_avg_mw_2050", "status"] == "unstable"
    assert result.loc["total_avg_mw_2050", "max_relative_statistic_change"] == pytest.approx(2 / 3)
    for metric in ("total_avg_mw_2070", "announced_mw_2050", "announced_mw_2070"):
        assert result.loc[metric, "status"] == "stable_nested_sample_only"
        assert result.loc[metric, "n_complete"] == 128
    missing = annual[~(annual.draw_id.eq(128) & annual.year.eq(2050))]
    result = module().demand_convergence(status, missing).set_index("metric")
    assert result.loc["total_avg_mw_2050", "status"] == "failed_or_missing_draws"
    assert result.loc["total_avg_mw_2050", "n_attempted"] == 128
    assert result.loc["total_avg_mw_2050", "n_complete"] == 127


def test_spawned_runner_is_worker_invariant_and_exports_provenance(mc_project):
    root, _ = mc_project
    m = module()
    old_env = os.environ.get("OPENBLAS_NUM_THREADS")
    a = m.run_demand_monte_carlo(root, "config.yaml", n_draws=4, workers=1,
                                out_dir=root / "mc-one", record_sample_size=1, log=None)
    b = m.run_demand_monte_carlo(root, "config.yaml", n_draws=4, workers=2,
                                out_dir=root / "mc-two", record_sample_size=1, log=None)
    pd.testing.assert_frame_equal(a["annual"], b["annual"])
    pd.testing.assert_frame_equal(a["draws"], b["draws"])
    assert a["annual"].shape[0] == 25
    assert a["draw_status"].run_status.eq("completed").all()
    assert a["draw_status"].blas_thread_limit.eq(1).all()
    assert a["draw_status"].set_index("draw_id").loc[0, "conditional_sampling_attempts"] == 0
    assert os.environ.get("OPENBLAS_NUM_THREADS") == old_env
    meta = json.loads((root / "mc-one/metadata.json").read_text())
    assert meta["scope"] == "full_national_demand_uncertainty_not_smr_adoption"
    assert meta["optimization_executed"] is False
    assert meta["n_sampled_draws"] == 4 and meta["n_total_draws"] == 5
    assert meta["inputs_unchanged"] is True
    assert meta["input_hashes"] and meta["source_hashes"]
    assert meta["shared_helper_hashes"] and meta["shared_helpers_unchanged"]
    assert all(Path(path).name not in {"runner.py", "monte_carlo.py", "edges.py"} for path in meta["source_hashes"])
    resolved = json.loads((root / "mc-one/resolved_config.json").read_text())
    assert resolved["demand"]["projection"]["seed"] == meta["seed"]
    assert all(len(value["sha256"]) == 64 for value in meta["input_hashes"].values())
    assert (root / "mc-one/source_configs/config.yaml").is_file()
    assert len(pd.read_csv(root / "mc-one/project_audit_sample.csv")) == 5
    assert not (root / "mc-one/anchor_demand.csv").exists()


def test_cli_runs_actual_pipeline_and_accepts_requested_flags(mc_project):
    root, _ = mc_project
    out = root / "cli-out"
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts/run_integrated_demand_mc.py"),
        "--root", str(root), "--config", "config.yaml", "--n-draws", "2", "--workers", "1",
        "--out-dir", str(out),
    ], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert len(pd.read_csv(out / "draw_status.csv")) == 3
    assert "SMR adoption" in result.stdout


def test_all_failed_ensemble_still_exports_rows_and_never_zero_fills_outcomes(mc_project):
    root, cfg = mc_project
    path = root / "built/uncertainty_priors.csv"
    priors = pd.read_csv(path)
    selected = priors.parameter_id.eq("existing_load_growth_rate")
    priors.loc[selected, ["low", "high", "bounds_low", "bounds_high", "p05", "p50", "p95"]] = [1, 2, 1, 2, 1.05, 1.5, 1.95]
    priors.loc[selected, "bounds"] = "[1, 2]"
    priors.to_csv(path, index=False)
    write_fixture_metadata(root, cfg, stages=("priors",))
    result = module().run_demand_monte_carlo(root, "config.yaml", n_draws=2, workers=1,
                                            out_dir=root / "failures", log=None)
    assert len(result["annual"]) == 15
    assert result["draw_status"].run_status.eq("failed").all()
    assert result["annual"].announced_modelled_mw.isna().all()
    assert result["quantiles"].p50.isna().all()
    assert result["quantiles"].n_failed.eq(2).all()
    assert result["convergence"].status.eq("failed_or_missing_draws").all()
    assert result["metadata"]["run_status"] == "failed"
    assert (root / "failures/README.md").exists()

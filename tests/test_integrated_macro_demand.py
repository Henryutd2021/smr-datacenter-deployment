"""Contracts for national demand, source scope and explicit horizon assumptions."""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/inputs/datacenter_forecasts"
CONFIG = "config/integrated/demand_forecasts.yaml"
needs_snapshots = pytest.mark.skipif(not (DATA / "snapshots").is_dir(),
                                     reason="needs the source snapshots in data/inputs/datacenter_forecasts/snapshots (not shipped)")


def load(root, cfg, years, draw=None):
    name = "smr_dc_learning.integrated.macro_demand"
    assert importlib.util.find_spec(name) is not None, "macro demand implementation is missing"
    return importlib.import_module(name).load_forecast(root, cfg, years, draw)


def base(scenario="reference"):
    return {"demand": {"macro": {"scenario": scenario, "forecasts_config": CONFIG}}}


def make_forecast_project(tmp_path):
    """Small independent values make conversion and index arithmetic checkable."""
    data = tmp_path / "data"
    data.mkdir()
    points = pd.DataFrame(
        [
            ("facility", "reference", 2024, 87.6, "historical_estimate"),
            ("facility", "reference", 2026, 175.2, "prediction"),
            ("facility", "reference", 2030, 350.4, "prediction"),
            ("servers", "baseline", 2030, 100.0, "prediction"),
            ("servers", "baseline", 2040, 150.0, "prediction"),
            ("servers", "baseline", 2050, 200.0, "prediction"),
        ],
        columns=["source_id", "source_case", "year", "value_twh", "prediction_or_observation"],
    )
    points["provenance_status"] = "source_reported"
    points["source_locator"] = "synthetic test fixture, not research input"
    points["snapshot_id"] = points.source_id
    sources = {}
    snapshots = {}
    for sid, scope, equipment in [
        (
            "facility",
            "facility_total_excluding_cryptocurrency",
            "servers;storage;network;infrastructure",
        ),
        ("servers", "server_only", "servers"),
    ]:
        path = data / f"{sid}.txt"
        path.write_text("synthetic test evidence")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sources[sid] = {
            "geography": "US",
            "scope": scope,
            "unit": "TWh",
            "equipment": equipment,
            "publication_date": "2026-06-18",
            "publication_date_precision": "day",
            "url": "https://example.test/source",
        }
        snapshots[sid] = {
            "path": f"data/{sid}.txt",
            "sha256": digest,
            "url": "https://example.test/source",
            "retrieved_at": "2026-09-16T00:00:00Z",
        }
    manifest = {
        "sources": sources,
        "snapshots": snapshots,
        "normalized": {"path": "data/points.csv"},
        "cutoff_date": "2026-09-16",
    }
    config = {
        "schema_version": 1,
        "manifest": "data/manifest.json",
        "target_scope": "facility_total_excluding_cryptocurrency",
        "allow_scope_mismatch_sensitivity": False,
        "hours_per_year": 8760,
        "stock_reference_year": 2026,
        "scenarios": {
            "reference": {
                "near_term": {
                    "source_id": "facility",
                    "source_case": "reference",
                    "interpolation": "linear",
                },
                "indexed_growth": {
                    "source_id": "servers",
                    "source_case": "baseline",
                    "anchor_year": 2030,
                    "end_year": 2050,
                    "interpolation": "linear",
                    "pue": {2030: 1.2, 2050: 1.2},
                    "non_server_it_share": {2030: 0.2, 2050: 0.2},
                },
                "terminal": {
                    "end_year": 2130,
                    "activity_growth": {2050: 0.02, 2130: 0.02},
                    "server_efficiency_improvement": {2050: 0.01, 2130: 0.01},
                    "pue": {2050: 1.2, 2130: 1.2},
                    "non_server_it_share": {2050: 0.2, 2130: 0.2},
                },
            }
        },
    }

    def save():
        points.to_csv(data / "points.csv", index=False)
        manifest["normalized"]["sha256"] = hashlib.sha256(
            (data / "points.csv").read_bytes()
        ).hexdigest()
        (data / "manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "forecasts.yaml").write_text(yaml.safe_dump(config))

    save()
    return (
        tmp_path,
        {"demand": {"macro": {"scenario": "reference", "forecasts_config": "forecasts.yaml"}}},
        points,
        manifest,
        config,
        save,
    )


@pytest.fixture
def fixture_project(tmp_path):
    return make_forecast_project(tmp_path)


def test_twh_to_average_mw_and_2026_stock_is_not_2024(fixture_project):
    root, cfg, *_ = fixture_project
    out = load(root, cfg, [2024, 2026, 2030])
    assert out.total_avg_mw.tolist() == pytest.approx([10000, 20000, 40000])
    assert out.stock_reference_total_twh.tolist() == pytest.approx([175.2] * 3)
    assert out.stock_reference_year.eq(2026).all()
    assert out.iloc[0].prediction_or_observation == "historical_estimate"
    assert out.iloc[1].prediction_or_observation == "prediction"


def test_full_cfg_and_macro_dict_agree_and_ignore_inventory_draw(fixture_project):
    root, cfg, *_ = fixture_project
    a = load(root, cfg, range(2026, 2071))
    b = load(
        root,
        cfg["demand"]["macro"],
        range(2026, 2071),
        {"demand_realization_planned": 0.01, "demand_existing_growth": 0.5},
    )
    pd.testing.assert_frame_equal(a, b)


def test_bracket_interpolation_and_index_are_distinct(fixture_project):
    root, cfg, *_ = fixture_project
    out = load(root, cfg, [2028, 2030, 2035, 2040, 2050]).set_index("year")
    assert out.loc[2028, "total_twh"] == pytest.approx(262.8)
    assert out.loc[2028, "provenance_status"] == "bracket_interpolation"
    assert out.loc[2030, "provenance_status"] == "source_reported"
    assert out.loc[2035, "total_twh"] == pytest.approx(438)
    assert out.loc[2035, "growth_provenance_status"] == "bracket_interpolation"
    assert out.loc[2040, "total_twh"] == pytest.approx(525.6)
    assert out.loc[2040, "provenance_status"] == "indexed_growth_extrapolation"
    assert out.loc[2040, "growth_provenance_status"] == "source_reported"
    assert out.loc[2050, "total_twh"] == pytest.approx(700.8)
    assert out.loc[2035, "source_year_left"] == 2030
    assert out.loc[2035, "source_year_right"] == 2040


def test_terminal_rates_and_horizon_tags(fixture_project):
    root, cfg, *_ = fixture_project
    out = load(root, cfg, [2050, 2051, 2060, 2070, 2100, 2130]).set_index("year")
    assert out.loc[2051, "total_twh"] == pytest.approx(707.66784)
    assert out.loc[2051, "provenance_status"] == "terminal_scenario"
    assert out.loc[2060, "horizon"] == "terminal_2051_2060"
    assert out.loc[2070, "horizon"] == "terminal_2061_2100"
    assert out.loc[2130, "horizon"] == "terminal_2101_2130"
    assert out.loc[2070, "prediction_or_observation"] == "scenario"
    assert out.loc[2070, "source_id"].endswith("+terminal_assumptions")


def test_pue_and_nonserver_share_evolve_without_recalibrating_anchor(fixture_project):
    root, cfg, _, _, config, save = fixture_project
    g = config["scenarios"]["reference"]["indexed_growth"]
    g["pue"][2050] = 1.08
    g["non_server_it_share"][2050] = 0.1
    config["scenarios"]["reference"]["terminal"]["pue"][2050] = 1.08
    config["scenarios"]["reference"]["terminal"]["non_server_it_share"][2050] = 0.1
    save()
    out = load(root, cfg, [2030, 2050])
    assert out.total_twh.tolist() == pytest.approx([350.4, 560.64])


@pytest.mark.parametrize(
    "field,bad", [("scope", "server_only"), ("geography", "global"), ("unit", "GW")]
)
def test_near_term_rejects_wrong_scope_geography_unit(fixture_project, field, bad):
    root, cfg, _, manifest, _, save = fixture_project
    manifest["sources"]["facility"][field] = bad
    save()
    with pytest.raises(ValueError, match=field):
        load(root, cfg, [2026])


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf])
def test_invalid_source_values_rejected(fixture_project, bad):
    root, cfg, points, _, _, save = fixture_project
    points.loc[0, "value_twh"] = bad
    save()
    with pytest.raises(ValueError, match=r"positive|finite"):
        load(root, cfg, [2026])


def test_duplicate_source_year_rejected(fixture_project):
    root, cfg, points, _, _, save = fixture_project
    points.loc[len(points)] = points.iloc[0]
    save()
    with pytest.raises(ValueError, match="duplicate"):
        load(root, cfg, [2026])


@pytest.mark.parametrize("years", [[2023], [2131], [2026, 2026], [2026.5], [], [True]])
def test_bad_requested_years_or_uncovered_horizon_raise(fixture_project, years):
    root, cfg, *_ = fixture_project
    with pytest.raises(ValueError):
        load(root, cfg, years)


def test_missing_index_points_do_not_extrapolate(fixture_project):
    root, cfg, points, _, _, save = fixture_project
    points.drop(points[points.year.eq(2050)].index, inplace=True)
    save()
    with pytest.raises(ValueError, match=r"bracket|horizon|coverage"):
        load(root, cfg, [2070])


def test_missing_terminal_setting_is_not_defaulted(fixture_project):
    root, cfg, _, _, config, save = fixture_project
    del config["scenarios"]["reference"]["terminal"]["server_efficiency_improvement"]
    save()
    with pytest.raises(ValueError, match="server_efficiency_improvement"):
        load(root, cfg, [2070])


def test_tampered_points_fail_integrity(fixture_project):
    root, cfg, *_ = fixture_project
    with (root / "data/points.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match=r"hash|SHA"):
        load(root, cfg, [2026])


def test_post_cutoff_publication_rejected(fixture_project):
    root, cfg, _, manifest, _, save = fixture_project
    manifest["sources"]["facility"]["publication_date"] = "2026-09-17"
    save()
    with pytest.raises(ValueError, match="cutoff"):
        load(root, cfg, [2026])


@needs_snapshots
def test_real_paths_cover_2026_2070_and_terminal_to_2130():
    for scenario, anchor in [("low", 521), ("reference", 649), ("high", 843)]:
        out = load(ROOT, base(scenario), range(2026, 2131))
        assert len(out) == 105
        assert out.year.tolist() == list(range(2026, 2131))
        assert out.total_twh.gt(0).all()
        assert out.loc[out.year.eq(2030), "total_twh"].item() == anchor
        assert out.loc[out.year.eq(2026), "prediction_or_observation"].item() == "prediction"
        assert out.stock_reference_total_twh.iloc[0] == out.total_twh.iloc[0]
        assert out.total_twh.iloc[0] != 192
        assert (
            out.loc[out.year.between(2031, 2050), "growth_provenance_status"]
            .eq("source_reported")
            .all()
        )


@needs_snapshots
def test_inventory_source_and_radius_do_not_change_national_totals():
    a = base()
    b = copy.deepcopy(a)
    a["demand"].update({"source": "pnnl", "radius_km": 50})
    b["demand"].update({"source": "aterio", "radius_km": 100})
    pd.testing.assert_frame_equal(
        load(ROOT, a, range(2026, 2071)), load(ROOT, b, range(2026, 2071))
    )


@needs_snapshots
def test_draw_selects_structural_scenario_only():
    out = load(ROOT, base(), [2030], {"macro_scenario": "high", "demand_realization_planned": 0.01})
    assert out.total_twh.item() == 843
    assert out.scenario.item() == "high"
    with pytest.raises(ValueError, match="scenario"):
        load(ROOT, base(), [2030], {"macro_scenario": "unknown"})


@needs_snapshots
def test_real_normalization_preserves_annual_eia_and_lbnl_anchors():
    script = ROOT / "scripts/fetch_datacenter_forecasts.py"
    assert script.exists(), "source normalization implementation is missing"
    functions = runpy.run_path(str(script))
    catalog = yaml.safe_load((DATA / "catalog.yaml").read_text())
    points = functions["normalize_sources"](DATA, catalog)
    eia = points[points.source_id.eq("EIAAEO2026")]
    assert len(eia) == 52
    assert eia.groupby("source_case").year.apply(list).tolist() == [list(range(2025, 2051))] * 2
    end = eia[eia.year.eq(2050)].set_index("source_case").value_twh
    assert end["counterfactual_baseline"] == pytest.approx(445.603025731)
    assert end["high_electricity_demand"] == pytest.approx(818.666582897)
    annual = eia[eia.source_case.eq("counterfactual_baseline")].set_index("year")
    assert annual.loc[2031, "value_twh"] == pytest.approx(193.450598751)
    lbnl = points[points.source_id.eq("LBNL2025Update")]
    assert lbnl[lbnl.year.eq(2024)].value_twh.eq(192).all()
    assert set(lbnl[lbnl.year.eq(2030)].value_twh) == {521, 649, 843}


@pytest.mark.parametrize("scenario,anchor", [("epri_low", 380), ("epri_high", 790)])
@needs_snapshots
def test_epri_requires_explicit_scope_mismatch_opt_in(scenario, anchor):
    with pytest.raises(ValueError, match="scope"):
        load(ROOT, base(scenario), [2026, 2030, 2070])
    cfg = base(scenario)
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = True
    out = load(ROOT, cfg, [2026, 2030, 2070])
    assert out.iloc[1].total_twh == anchor
    assert out.iloc[1].source_id == "EPRI2026"
    assert out.iloc[0].path_provenance_status == "bracket_interpolation"
    assert out.iloc[1].path_provenance_status == "source_reported_approximate"
    assert out.provenance_status.eq("scope_mismatch_sensitivity").all()
    assert out.comparison_status.eq("not_comparable").all()
    assert not out.model_ready.any()
    assert out.scope.ne("facility_total_excluding_cryptocurrency").all()
    assert out.scope_mismatch_source_ids.eq("EPRI2026").all()
    assert out.stock_reference_provenance_status.eq("scope_mismatch_sensitivity").all()
    assert out.attrs["model_ready"] is False


@needs_snapshots
def test_epri_categorical_draw_cannot_bypass_scope_check():
    with pytest.raises(ValueError, match="scope"):
        load(ROOT, base(), [2030], {"macro_scenario": "epri_low"})


@pytest.mark.parametrize("bad", ["true", "false", 1, None])
def test_scope_mismatch_permission_requires_boolean(bad):
    cfg = base("epri_low")
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = bad
    with pytest.raises(ValueError, match="boolean"):
        load(ROOT, cfg, [2030])


@needs_snapshots
def test_scope_opt_in_does_not_relabel_matching_reference():
    cfg = base()
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = True
    a = load(ROOT, base(), [2026, 2030, 2050, 2070])
    b = load(ROOT, cfg, [2026, 2030, 2050, 2070])
    pd.testing.assert_frame_equal(a, b)
    assert a.scope.eq("facility_total_excluding_cryptocurrency").all()
    assert a.comparison_status.eq("same_scope").all()
    assert a.model_ready.all()


@needs_snapshots
def test_epri_normalized_evidence_explicitly_includes_crypto_without_changing_values():
    catalog = yaml.safe_load((DATA / "catalog.yaml").read_text())
    normalize = runpy.run_path(str(ROOT / "scripts/fetch_datacenter_forecasts.py"))[
        "normalize_sources"
    ]
    points = normalize(DATA, catalog)
    epri = points.loc[points.source_id.eq("EPRI2026")].set_index("source_case")
    assert epri.scope.eq("facility_total_including_cryptocurrency").all()
    assert epri.loc["low", "value_twh"] == 380
    assert epri.loc["high", "value_twh"] == 790


@needs_snapshots
def test_unverified_harmonization_claim_cannot_bypass_epri_scope():
    cfg = base("epri_low")
    cfg["demand"]["macro"]["harmonization"] = {"cryptocurrency_twh": 0}
    with pytest.raises(ValueError, match="scope"):
        load(ROOT, cfg, [2030])


@pytest.mark.parametrize("wrong_scope", ["server_only", "facility_total", "unknown"])
def test_scope_mismatch_opt_in_does_not_accept_unrelated_or_unspecified_scope(
    fixture_project, wrong_scope
):
    root, cfg, _, manifest, _, save = fixture_project
    manifest["sources"]["facility"]["scope"] = wrong_scope
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = True
    save()
    with pytest.raises(ValueError, match="scope"):
        load(root, cfg, [2030])


def test_scope_guard_checks_sampling_components(fixture_project):
    root, cfg, _, manifest, config, save = fixture_project
    manifest["sources"]["facility"]["scope"] = "facility_total_including_cryptocurrency"
    for name in ("low", "high"):
        config["scenarios"][name] = copy.deepcopy(config["scenarios"]["reference"])
    save()
    with pytest.raises(ValueError, match="scope"):
        load(root, cfg, [2030], {"macro_demand_quantile": 0.5})
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = True
    with pytest.raises(ValueError, match="comparable"):
        load(root, cfg, [2030], {"macro_demand_quantile": 0.5})


def test_scope_guard_checks_history_anchor(fixture_project):
    root, cfg, points, manifest, config, save = fixture_project
    manifest["sources"]["history"] = {
        **manifest["sources"]["facility"],
        "scope": "facility_total_including_cryptocurrency",
    }
    manifest["snapshots"]["history"] = dict(manifest["snapshots"]["facility"])
    points.loc[0, ["source_id", "snapshot_id"]] = "history"
    config["scenarios"]["reference"]["near_term"]["history_anchor"] = {
        "source_id": "history",
        "source_case": "reference",
        "year": 2024,
    }
    save()
    with pytest.raises(ValueError, match="scope"):
        load(root, cfg, [2026])
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = True
    out = load(root, cfg, [2026])
    assert not out.model_ready.any()
    assert out.scope_mismatch_source_ids.eq("history").all()


def test_explicit_false_overrides_forecast_config_scope_opt_in(fixture_project):
    root, cfg, _, manifest, config, save = fixture_project
    manifest["sources"]["facility"]["scope"] = "facility_total_including_cryptocurrency"
    config["allow_scope_mismatch_sensitivity"] = True
    save()
    assert not load(root, cfg, [2030]).model_ready.any()
    cfg["demand"]["macro"]["allow_scope_mismatch_sensitivity"] = False
    with pytest.raises(ValueError, match="scope"):
        load(root, cfg, [2030])


def test_missing_macro_config_never_falls_back_to_invented_data():
    with pytest.raises(ValueError, match=r"macro|forecasts_config"):
        load(ROOT, {}, [2026])


@needs_snapshots
def test_reference_preserves_eia_growth_and_flat_finance_tail():
    out = load(ROOT, base(), [2030, 2031, 2050, 2051, 2070, 2130]).set_index("year")
    assert out.loc[2031, "total_twh"] == pytest.approx(704.7460451940224)
    assert out.loc[2050, "total_twh"] == pytest.approx(1623.3445238110905)
    assert out.loc[[2051, 2070, 2130], "total_twh"].tolist() == pytest.approx(
        [1623.3445238110905] * 3
    )
    assert out.loc[2070, "provenance_status"] == "terminal_scenario"


@pytest.mark.parametrize(
    "quantile,expected", [(0, 521), (0.25, 585), (0.5, 649), (0.75, 746), (1, 843)]
)
@needs_snapshots
def test_numeric_scenario_sampling(quantile, expected):
    out = load(ROOT, base(), [2026, 2030, 2050, 2070], {"macro_demand_quantile": quantile})
    assert out.loc[out.year.eq(2030), "total_twh"].item() == expected
    assert out.provenance_status.eq("scenario_sampling").all()
    assert out.path_provenance_status.eq("scenario_sampling").all()
    assert out.stock_reference_path_provenance_status.eq("scenario_sampling").all()
    assert out.scenario_quantile.eq(quantile).all()
    assert out.stock_reference_total_twh.iloc[0] == out.total_twh.iloc[0]
    assert out.loc[out.year.eq(2070), "horizon"].item() == "terminal_2061_2100"
    assert (
        out.attrs["scenario_interpretation"]
        == "scenario sampling, not a statistical confidence quantile"
    )


@needs_snapshots
def test_numeric_sampling_blends_complete_paths_not_raw_source_values():
    years = range(2026, 2071)
    low, ref = load(ROOT, base("low"), years), load(ROOT, base(), years)
    sampled = load(ROOT, base(), years, {"macro_demand_quantile": 0.125})
    np.testing.assert_allclose(sampled.total_twh, 0.75 * low.total_twh + 0.25 * ref.total_twh)
    np.testing.assert_allclose(
        sampled.total_avg_mw, 0.75 * low.total_avg_mw + 0.25 * ref.total_avg_mw
    )


@pytest.mark.parametrize("quantile", [-0.1, 1.1, np.nan, np.inf, True, "0.5"])
def test_numeric_sampling_rejects_bad_quantiles(quantile):
    with pytest.raises(ValueError, match="macro_demand_quantile"):
        load(ROOT, base(), [2030], {"macro_demand_quantile": quantile})


def test_ambiguous_scenario_draw_raises():
    with pytest.raises(ValueError, match=r"both|conflict"):
        load(ROOT, base(), [2030], {"macro_demand_quantile": 0.5, "macro_scenario": "low"})


@needs_snapshots
def test_numeric_terminal_net_growth_override_is_explicit():
    original = load(ROOT, base(), [2030, 2050, 2051, 2070]).set_index("year")
    changed = load(
        ROOT, base(), [2030, 2050, 2051, 2070], {"long_run_growth_rate": 0.01}
    ).set_index("year")
    assert changed.loc[2030, "total_twh"] == original.loc[2030, "total_twh"]
    assert changed.loc[2050, "total_twh"] == original.loc[2050, "total_twh"]
    assert changed.loc[2051, "total_twh"] == pytest.approx(1639.5779690492016)
    assert changed.loc[2070, "total_twh"] == pytest.approx(1980.788819358368)
    assert changed.loc[2070, "terminal_method"] == "net_growth_rate_override"
    assert changed.loc[2070, "long_run_growth_rate"] == 0.01


@pytest.mark.parametrize("rate", [-1, np.inf, np.nan, True, "0.01"])
def test_bad_terminal_growth_override_rejected(rate):
    with pytest.raises(ValueError, match="long_run_growth_rate"):
        load(ROOT, base(), [2070], {"long_run_growth_rate": rate})


def test_growth_override_requires_explicit_opt_in(fixture_project):
    root, cfg, *_ = fixture_project
    with pytest.raises(ValueError, match="allow_growth_rate_override"):
        load(root, cfg, [2070], {"long_run_growth_rate": 0.01})


def test_missing_or_modified_snapshot_is_rejected(fixture_project):
    root, cfg, *_ = fixture_project
    (root / "data/facility.txt").write_text("modified evidence")
    with pytest.raises(ValueError, match="hash"):
        load(root, cfg, [2026])


@needs_snapshots
def test_loader_is_invariant_to_requested_year_slice():
    full = load(ROOT, base(), range(2026, 2131)).set_index("year")
    sparse = load(ROOT, base(), [2070, 2026, 2050]).set_index("year")
    np.testing.assert_allclose(sparse.total_twh, full.loc[sparse.index, "total_twh"])


@needs_snapshots
def test_offline_source_verification_cli():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/fetch_datacenter_forecasts.py"),
            "--offline",
            "--verify-only",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "61 source points" in result.stdout   # 60 + the printed LBNL 2028 Reference Case value


@needs_snapshots
def test_price_index_uses_real_annual_sector_prices():
    functions = runpy.run_path(str(ROOT / "scripts/fetch_datacenter_forecasts.py"))
    assert "normalize_price_index" in functions, "annual price normalization is missing"
    catalog = yaml.safe_load((DATA / "catalog.yaml").read_text())
    prices = functions["normalize_price_index"](DATA, catalog)
    assert len(prices) == 104
    assert (
        prices.groupby(["source_case", "sector"]).year.apply(list).tolist()
        == [list(range(2025, 2051))] * 4
    )
    assert prices.loc[prices.year.eq(2025), "index"].eq(1).all()
    assert prices.dollar_basis.eq("real_2025_USD").all()
    assert prices.base_year.eq(2025).all()
    end = prices[prices.year.eq(2050)].set_index(["source_case", "sector"])
    assert end.loc[("counterfactual_baseline", "commercial"), "index"] == pytest.approx(
        40.1132698059082 / 39.50616073608398
    )
    assert end.loc[("high_electricity_demand", "industrial"), "index"] == pytest.approx(
        27.04436111450195 / 26.59555053710938
    )
    assert end.loc[
        ("high_electricity_demand", "commercial"), "source_price_2025usd_per_mmbtu"
    ] == pytest.approx(40.7220573425293)
    pd.testing.assert_frame_equal(pd.read_csv(DATA / "price_index.csv"), prices, check_dtype=False)


@needs_snapshots
def test_quantile_and_growth_override_work_together():
    out = load(
        ROOT,
        base(),
        [2050, 2051, 2070],
        {"macro_demand_quantile": 0.25, "long_run_growth_rate": 0.0},
    )
    assert out.total_twh.tolist() == pytest.approx([out.total_twh.iloc[0]] * 3)
    assert out.provenance_status.eq("scenario_sampling").all()
    assert out.iloc[-1].terminal_method == "net_growth_rate_override"


def select_prices(cfg):
    module = importlib.import_module("smr_dc_learning.integrated.macro_demand")
    assert hasattr(module, "select_price_index"), "price selection helper is missing"
    return module.select_price_index(ROOT, cfg)


@needs_snapshots
def test_price_selection_retains_source_years_and_explicit_regional_bridge():
    prices = select_prices(base())
    assert prices.year.tolist() == list(range(2025, 2051))
    assert prices.price_index.iloc[0] == 1.0
    assert prices.source_case.eq("counterfactual_baseline").all()
    assert prices.sector.eq("industrial").all()
    assert prices.source_id.eq("EIAAEO2026Prices").all()
    assert prices.base_year.eq(2025).all()
    assert prices.regional_base_year.eq(2024).all()
    assert prices.regional_dollar_basis.eq("real_2024_USD").all()
    assert prices.dollar_basis.eq("real_2025_USD").all()
    assert prices.base_year_bridge.eq("constant_real_level_assumption").all()
    assert prices.attrs["base_year_bridge"] == {
        "from_year": 2024,
        "to_year": 2025,
        "real_price_ratio": 1.0,
        "provenance_status": "constant_real_level_assumption",
        "observed": False,
    }


@needs_snapshots
def test_price_selection_uses_explicit_case_and_sector_overrides():
    cfg = base()
    cfg["inputs"] = {
        "electricity_price_case": "high_electricity_demand",
        "electricity_price_sector": "commercial",
    }
    prices = select_prices(cfg)
    assert len(prices) == 26
    assert prices.price_index.iloc[-1] == pytest.approx(40.7220573425293 / 39.50832366943359)
    assert prices.source_case.eq("high_electricity_demand").all()
    assert prices.sector.eq("commercial").all()


@pytest.mark.parametrize(
    "key,value", [("electricity_price_case", "reference"), ("electricity_price_sector", "all")]
)
def test_price_selection_rejects_unknown_case_or_sector(key, value):
    cfg = base()
    cfg["inputs"] = {key: value}
    with pytest.raises(ValueError, match=r"case|sector"):
        select_prices(cfg)


def test_price_selection_fails_on_unverified_input_path(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("year,index\n2024,1\n2025,2\n")
    cfg = base()
    cfg["inputs"] = {"electricity_price_index": str(path)}
    with pytest.raises(ValueError, match=r"hash|SHA"):
        select_prices(cfg)

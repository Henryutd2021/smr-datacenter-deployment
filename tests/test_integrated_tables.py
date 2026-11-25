"""Integrated derived tables: schemas, demand envelope, candidate sites, delivery edges, priors."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from smr_dc_learning.integrated import candidates, demand, demand_groups, demand_projection, edges, geo, priors, schema

ROOT = Path(__file__).resolve().parents[1]
BUILT = ROOT / demand.load_config(ROOT / "config/integrated/national_demand.yaml")["output"]["processed_dir"]
real = pytest.mark.skipif(not (BUILT / "anchor_demand.parquet").exists(), reason="integrated tables not built")


# ---------------------------------------------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------------------------------------------
def test_schema_catches_missing_required_fields_and_duplicate_keys():
    df = pd.DataFrame(dict(cluster_id=["a", "a"], year=[2030, 2030], demand_nominal_mw=[1.0, 2.0]))
    with pytest.raises(schema.SchemaError, match="missing required"):
        schema.ANCHOR_DEMAND.validate(df)
    small = schema.TableSchema("t", required=("cluster_id", "year"), key=("cluster_id", "year"))
    with pytest.raises(schema.SchemaError, match="duplicated"):
        small.validate(df)
    assert small.validate(df.drop_duplicates(["cluster_id", "year"])) is not None


def test_proxy_fields_are_documented_for_every_edge_capacity_column():
    for col in ("existing_tx_cap_mw_proxy", "edge_capacity_mw", "upgrade_cap_mw_max", "grid_access_score", "interconnection_lead_years"):
        assert col in schema.PROXY_FIELDS and "NOT" in schema.PROXY_FIELDS[col]
    assert set(schema.DELIVERY_EDGES.proxy_fields) <= set(schema.PROXY_FIELDS)


# ---------------------------------------------------------------------------------------------------------------
# demand envelope
# ---------------------------------------------------------------------------------------------------------------
def _dcfg():
    return dict(years=[2026, 2035], data_vintage_year=2026, pipeline_statuses=["under_construction", "planned"],
                service_year_lag_years={"under_construction": {"minimum": 1, "central": 2}, "planned": {"minimum": 2, "central": 4}},
                realization_probability={"operating": 1.0, "under_construction": 0.9, "planned": 0.5, "gw_scale_announcement": 0.25},
                gw_scale_threshold_mw=2000, pipeline_calibration_factor=1.0, unknown_capacity_imputation="none",
                latency_class_by_operator_class={"ai_campus": "ai_training", "hyperscale": "mixed", "retail_colo": "latency_sensitive", "unknown": "unknown"})


def test_pipeline_assignment_counts_unknown_capacity_and_keeps_nominal_and_expected_apart():
    from smr_dc_learning.data import dc_load
    tier = dc_load.TierParams.from_dict(yaml.safe_load(open(ROOT / "config/data_layer.yaml"))["load_tiers"])
    clusters = pd.DataFrame(dict(site_id=["c1"], lat_load_weighted=[39.0], lon_load_weighted=[-77.4]))
    national = pd.DataFrame([
        dict(row_id="r1", row_role="facility_row", status_group="planned", lat=39.05, lon=-77.45, operator_class="hyperscale", operator_canon="X", name="p1",
             state="VA", capacity_mw=300.0, it_mw_harmonised=250.0, campus_capacity_mw=300.0, year_expected=2029, in_pnnl=False),
        dict(row_id="r2", row_role="facility_row", status_group="under_construction", lat=39.1, lon=-77.5, operator_class="ai_campus", operator_canon="Y", name="p2",
             state="VA", capacity_mw=np.nan, it_mw_harmonised=np.nan, campus_capacity_mw=np.nan, year_expected=np.nan, in_pnnl=False),   # unknown capacity
        dict(row_id="r3", row_role="facility_row", status_group="planned", lat=np.nan, lon=np.nan, operator_class="hyperscale", operator_canon="Z", name="unlocated",
             state="OR", capacity_mw=100.0, it_mw_harmonised=80.0, campus_capacity_mw=100.0, year_expected=np.nan, in_pnnl=False),
        dict(row_id="r4", row_role="facility_row", status_group="planned", lat=39.0, lon=-77.4, operator_class="hyperscale", operator_canon="W", name="gw",
             state="VA", capacity_mw=2500.0, it_mw_harmonised=2000.0, campus_capacity_mw=2500.0, year_expected=np.nan, in_pnnl=False),     # GW-scale
    ])
    national["cluster_id"] = ["c1", "c1", None, "c1"]
    pipe, counts, audit = demand.assign_pipeline(national, clusters, _dcfg(), tier)
    assert counts["n_pipeline_rows"] == 4 and counts["n_assigned"] == 3 and counts["n_assigned_unknown_capacity"] == 1
    assert counts["n_with_coordinates"] == 3
    r1 = pipe.set_index("row_id").loc["r1"]
    assert r1.service_year_central == 2029 and r1.service_year_source == "year_expected"
    assert r1.realization_probability == 0.5 and r1.avg_load_expected_mw == pytest.approx(0.5 * r1.avg_load_nominal_mw)
    r2 = pipe.set_index("row_id").loc["r2"]
    assert r2.avg_load_nominal_mw == 0.0 and not r2.capacity_known and r2.service_year_central == 2028   # unknown != zero, status lag
    r4 = pipe.set_index("row_id").loc["r4"]
    assert r4.gw_scale_announcement and r4.realization_probability == 0.25


def test_project_ramp_and_residual_close_every_year_to_macro():
    clusters = pd.DataFrame(dict(site_id=["c1", "future"], avg_load_mw=[100.0, 0.0], future_weight=[0.0, 1.0]))
    pipe = pd.DataFrame([dict(row_id="p1", cluster_id="c1", service_year_central=2030, avg_load_nominal_mw=60.0,
                              avg_load_uncalibrated_mw=50.0, calibration_factor=1.0, realization_category="planned", realization_probability=0.5,
                              avg_load_expected_mw=25.0, latency_class="mixed", flexible_class=True, training_like=False, status_group="planned", capacity_known=True)])
    macro = pd.DataFrame(dict(year=range(2026, 2036), total_avg_mw=[100.0] + [200.0] * 9))
    cfg = _dcfg()
    cfg["projection"] = dict(ramp_years=3, ramp_method="annual_integral", reconciliation="strict", realization_mode="expected")
    panel = demand_projection.project_demand(pipe, clusters, macro, cfg)["panel"]
    assert not panel.duplicated(["cluster_id", "year"]).any() and len(panel) == 20
    p = panel[panel.cluster_id.eq("c1")].set_index("year")
    assert p.loc[[2029, 2030, 2031, 2032, 2033], "demand_pipeline_expected_mw"].tolist() == pytest.approx([0, 5, 15, 25, 30])
    assert panel.groupby("year").demand_expected_mw.sum().tolist() == pytest.approx([100] + [200] * 9)
    assert panel.query("cluster_id == 'future' and year == 2033").demand_unannounced_mw.iloc[0] == pytest.approx(70)


@real
@pytest.mark.skipif(not (BUILT / "demand_clusters.parquet").exists(),
                    reason="needs the full input build (only the four runtime tables are shipped)")
def test_built_anchor_demand_table_validates_and_closes():
    panel = pd.read_parquet(BUILT / "anchor_demand.parquet")
    schema.ANCHOR_DEMAND.validate(panel)
    clusters = pd.read_parquet(BUILT / "demand_clusters.parquet")
    macro = pd.read_parquet(BUILT / "demand_macro_path.parquet").set_index("year")
    if "demand_group_id" in panel:
        mapping = pd.read_parquet(BUILT / "demand_group_mapping.parquet")
        ledger = pd.read_parquet(BUILT / "full_demand_ledger.parquet")
        assert mapping.source_cluster_id.is_unique
        assert set(mapping.source_cluster_id) == set(clusters.site_id) == set(ledger.cluster_id)
        assert set(mapping.cluster_id) == set(panel.cluster_id)
        amounts = [c for c in ledger if c.startswith("demand_") and c.endswith("_mw")]
        np.testing.assert_allclose(panel.groupby("year")[amounts].sum(),
                                   ledger.groupby("year")[amounts].sum(), atol=1e-6, rtol=0)
    else:
        assert panel.cluster_id.nunique() == len(clusters)
    y = panel[panel.year == 2030]
    assert y.demand_existing_mw.sum() == pytest.approx(macro.loc[2026, "total_avg_mw"])
    assert panel.groupby("year").demand_expected_mw.sum().to_numpy() == pytest.approx(macro.total_avg_mw.to_numpy())
    assert (panel.pipeline_calibration_factor == 1.0).all()                                 # new load not scaled by lambda
    assert (y.demand_nominal_mw >= y.demand_expected_mw).all() and (y.demand_expected_mw >= y.demand_existing_mw).all()
    assert (panel.demand_fixed_mw + panel.demand_flexible_mw - panel.demand_nominal_mw).abs().max() < 1e-6
    assert set(panel.clean_firm_requirement) <= {"required", "preferred", "none"}
    assert (panel.clean_firm_requirement != "required").all()          # proxies never impose a requirement


# ---------------------------------------------------------------------------------------------------------------
# candidate sites
# ---------------------------------------------------------------------------------------------------------------
def test_footprint_kernel_and_modules_from_core():
    assert candidates.footprint_kernel(12.0) == 4 and candidates.footprint_kernel(26.0) == 6 and candidates.footprint_kernel(2.0) == 2
    assert candidates.modules_from_core(50.0, 12.0) == 4 and candidates.modules_from_core(5.0, 12.0) == 0


@real
def test_built_candidate_sites_are_screened_not_licensed():
    sites = candidates.normalize_module_capacities(pd.read_parquet(BUILT / "smr_candidate_sites.parquet"))
    schema.CANDIDATE_SITES.validate(sites)
    patches = sites[sites.site_type == "siting_patch"]
    # the candidate universe is a union over scenarios: looser scenarios add patches the strict one excludes
    assert patches.siting_scenario_availability.str.contains("S0_baseline_open").any()
    assert (patches.dist_tx_ge230kv_m <= 25_000).all()
    assert set(sites.site_class) <= {"main", "micro"} and sites.grid_node_id.notna().all()
    assert (sites.earliest_order_year >= sites.earliest_licensing_start_year + 2).all()
    gated = sites[sites.state_gate_class == 1]
    assert (gated.earliest_licensing_start_year >= 2028 + 6).all()
    mods = sites.max_modules_by_archetype.map(json.loads)
    assert all("ipwr77" in m and m["ipwr77"] >= 0 for m in mods)
    assert sites.capacity_count_basis.eq(candidates.MODULE_CAPACITY_BASIS).all()


# ---------------------------------------------------------------------------------------------------------------
# delivery edges
# ---------------------------------------------------------------------------------------------------------------
def _tiny_cfg():
    return yaml.safe_load(open(ROOT / "config/integrated/base.yaml"))


def test_edge_builder_marks_tiers_and_proxy_capacity(tmp_path):
    cfg = _tiny_cfg()
    sites = pd.DataFrame([
        dict(site_id="s_near", grid_node_id="plant-s_near", x_albers=0.0, y_albers=0.0, utility="UTIL A", balancing_authority="PJM", iso="PJM", state="VA", dist_tx_ge230kv_m=500.0,
             dist_substation_ge230kv_m=800.0, plant_mw_intertie=1000.0, substation_max_kv=345.0, substation_lines=4.0, evidence_level="A", state_gate_blocked=False, site_type="existing_nuclear"),
        dict(site_id="s_far", grid_node_id="sub-9", x_albers=350_000.0, y_albers=0.0, utility="UTIL B", balancing_authority="PJM", iso="PJM", state="PA", dist_tx_ge230kv_m=20_000.0,
             dist_substation_ge230kv_m=np.nan, plant_mw_intertie=0.0, substation_max_kv=np.nan, substation_lines=np.nan, evidence_level="C", state_gate_blocked=False, site_type="siting_patch"),
        dict(site_id="s_other", grid_node_id="sub-8", x_albers=0.0, y_albers=1_200_000.0, utility="UTIL C", balancing_authority="MISO", iso="MISO", state="MN", dist_tx_ge230kv_m=100.0,
             dist_substation_ge230kv_m=100.0, plant_mw_intertie=0.0, substation_max_kv=230.0, substation_lines=2.0, evidence_level="C", state_gate_blocked=False, site_type="siting_patch"),
    ])
    clusters = pd.DataFrame([dict(cluster_id="c1", x_albers=5_000.0, y_albers=0.0, utility="UTIL A", balancing_authority="PJM", iso="PJM", state="VA", fibre_access_score=0.9)])
    lead = pd.DataFrame(dict(region=["PJM"], n=[10], p25=[3.0], p50=[4.0], p75=[5.0], active_queue_mw=[1e5], queue_congestion_score=[0.3]))
    res = edges.build_delivery_edges(sites, clusters, cfg, lead, ROOT, tmp_path)
    e = res["edges"].set_index("site_id")
    assert e.loc["s_near", "delivery_tier"] == "T1" and e.loc["s_far", "delivery_tier"] == "T3" and e.loc["s_other", "delivery_tier"] == "T4"
    assert e.loc["s_near", "eligible_main_case"] and not e.loc["s_other", "eligible_main_case"]
    # a T1 private wire has no existing capacity (it must be built); the T3 grid-access proxy floors at the minimum
    assert e.loc["s_near", "delivery_asset"] == "new_private_wire" and e.loc["s_near", "existing_tx_cap_mw_proxy"] == 0.0
    assert e.loc["s_near", "edge_capacity_mw"] == pytest.approx(2000.0)
    assert e.loc["s_far", "delivery_asset"] == "grid_access" and e.loc["s_far", "existing_tx_cap_mw_proxy"] == pytest.approx(50.0)
    assert e.loc["s_other", "delivery_asset"] == "financial"
    assert e.loc["s_near", "interconnection_lead_years"] == pytest.approx(4.0 * 0.5) and e.loc["s_far", "interconnection_lead_years"] == pytest.approx(4.0)
    assert e.loc["s_near", "mode"] == "behind_the_meter_private_wire"
    meta = json.load(open(tmp_path / "build_meta_delivery_edges.json"))
    assert "existing_tx_cap_mw_proxy" in meta["proxy_fields"]


def test_kv_class_capacity_uses_the_class_at_or_below_the_voltage():
    table = {230: 300.0, 345: 600.0, 500: 1200.0}
    out = edges.kv_class_capacity(pd.Series([230.0, 400.0, 765.0, np.nan]), pd.Series([2.0, 1.0, 3.0, 2.0]), table)
    assert list(out) == [600.0, 600.0, 3600.0, 0.0]


@real
def test_built_edges_are_unique_and_t4_never_eligible():
    columns = ["edge_id", "site_id", "cluster_id", "delivery_tier", "eligible_main_case", "distance_km", "same_utility",
               "same_balancing_authority", "same_iso", "same_state", "edge_capacity_mw", "existing_tx_cap_mw_proxy", "delivery_asset",
               "evidence_basis", "identity_scenario", "identity_support_ba", "identity_support_iso", "regional_state_match"]
    e = pd.read_parquet(BUILT / "delivery_edges.parquet", columns=columns)
    assert e.edge_id.is_unique
    assert not e[e.delivery_tier == "T4"].eligible_main_case.any()
    assert e[e.delivery_tier == "T1"].distance_km.max() <= 15.0
    # deterministic edges satisfy their identity requirement under every candidate identity of the unit
    det = e[~e.identity_scenario.astype(bool)]
    assert (det[det.delivery_tier == "T2"].same_utility | det[det.delivery_tier == "T2"].same_balancing_authority).all()
    assert det[det.delivery_tier == "T3"].same_iso.all()
    # identity-scenario edges hold only under one recorded candidate identity and never enter the main case
    scen = e[e.identity_scenario.astype(bool)]
    assert not scen.eligible_main_case.any() and not scen.regional_state_match.any()
    assert (scen[scen.delivery_tier == "T2"].identity_support_ba.notna()).all()
    assert (scen[scen.delivery_tier == "T3"].identity_support_iso.notna()).all()
    assert scen.evidence_basis.isin(["location_only", "iso_proxy", "iso_area", "area_scenario"]).all()
    # regional residual units pair by state membership and never by private wire
    regional = e[e.regional_state_match.astype(bool)]
    assert regional.same_state.all() and not regional.delivery_tier.eq("T1").any()
    assert regional.evidence_basis.eq("regional_residual").all()
    assert (e.edge_capacity_mw >= e.existing_tx_cap_mw_proxy).all()
    assert (e[e.delivery_tier == "T1"].existing_tx_cap_mw_proxy == 0).all() and (e[e.delivery_tier == "T1"].delivery_asset == "new_private_wire").all()
    assert set(e.evidence_basis) <= set(demand_groups.EVIDENCE_CLASSES)


# ---------------------------------------------------------------------------------------------------------------
# priors
# ---------------------------------------------------------------------------------------------------------------
def test_priors_are_bounded_quantiles_derived_and_sampler_reproducible():
    table = priors.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    a = table.sample(16, seed=7); b = table.sample(16, seed=7); c = table.sample(16, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a.drop(columns=["draw_id", "draw_kind"]).equals(c.drop(columns=["draw_id", "draw_kind"]))
    assert a.draw_id.iloc[0] == 0 and a.iloc[0].wacc == pytest.approx(table.central()["wacc"])   # draw 0 = prior medians
    big = table.sample(2000, seed=1)
    for r in table.priors.itertuples(index=False):
        v = big.loc[big.draw_id > 0, r.parameter_id]
        assert v.min() >= r.bounds_low - 1e-9 and v.max() <= r.bounds_high + 1e-9, r.parameter_id
        if r.distribution == "triangular" and r.high > r.low:
            assert v.min() >= r.low - 1e-9 and v.max() <= r.high + 1e-9
            assert abs(v.median() - r.p50) < 0.05 * max(abs(r.high - r.low), 1e-9)   # the table's p50 is the true median
    delay = big.loc[big.draw_id > 0, "construction_delay_years"]
    assert delay.min() >= 0.0
    prob = big.loc[big.draw_id > 0, "demand_realization_under_construction"]
    assert prob.max() <= 1.0 and prob.min() >= 0.0
    # factor structure: same-group parameters are positively but not perfectly rank-correlated in the moderate case
    g = table.priors[table.priors.correlation_group == "demand_realization"].parameter_id.tolist()
    rho = big.loc[big.draw_id > 0, g].corr(method="spearman").values[0, 1]
    assert 0.1 < rho < 0.9
    ind = table.sample(2000, seed=1, correlation_case="independent")
    assert abs(ind.loc[ind.draw_id > 0, g].corr(method="spearman").values[0, 1]) < 0.1
    assert np.linalg.eigvalsh(table.implied_correlation().values).min() >= -1e-9


def test_scenario_overrides_replace_sampled_values():
    table = priors.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    d = table.sample(4, seed=1)
    o = table.apply_overrides(d, ["constrained"])
    assert (o.grid_headroom_factor == 0.15).all() and not (d.grid_headroom_factor == 0.15).all()


def test_geo_helpers_round_trip():
    x, y = geo.to_albers([-77.4], [39.0])
    lon, lat = geo.to_wgs84(x, y)
    assert lon[0] == pytest.approx(-77.4, abs=1e-6) and lat[0] == pytest.approx(39.0, abs=1e-6)
    d, i = geo.nearest(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0], [10.0, 0.0]]))
    assert d[0, 0] == pytest.approx(5.0) and i[0, 0] == 0

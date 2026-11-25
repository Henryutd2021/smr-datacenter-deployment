"""Per-path SMR eligibility by evidence class, identity scenarios, regional residual units."""
from copy import deepcopy

import pandas as pd
import pytest
from test_integrated_national_integration import ROOT, edge_fixture

from smr_dc_learning.integrated import edges, runner
from smr_dc_learning.integrated.demand_groups import DEFAULT_EVIDENCE_CLASSES, EVIDENCE_CLASSES


def unit(kind, **overrides):
    """One receiving unit with the attributes demand_groups writes for its evidence class."""
    spec = EVIDENCE_CLASSES[kind]
    row = dict(cluster_id="c", x_albers=35_000., y_albers=0., utility=None, balancing_authority=None, iso="PJM", state="VA",
               fibre_access_score=.9, member_radius_km=0., geographic_evidence="ambiguous_facility_polygons", model_eligible=True,
               group_kind=kind, smr_tiers_deterministic=spec["deterministic"], smr_tiers_scenario=spec["scenario"],
               location_precision="precise", identity_level="none", identity_candidates=None,
               candidate_balancing_authorities=None, candidate_isos=None)
    row.update(overrides)
    return row


def build(sites, clusters, tmp_path):
    _, _, cfg = edge_fixture()
    cfg["edges"]["retained_tiers"] = ["T1", "T2", "T3"]   # the national build keeps physical tiers only
    return edges.build_delivery_edges(sites, pd.DataFrame(clusters), cfg, None, ROOT, tmp_path)["edges"]


def test_shared_ba_without_a_utility_opens_a_same_ba_edge_and_records_its_basis(tmp_path):
    sites, _, _ = edge_fixture()
    e = build(sites, [unit("ba_proxy", balancing_authority="PJM", identity_level="ba")], tmp_path)
    assert len(e) == 1 and e.delivery_tier.item() == "T2"
    assert e.existing_tx_cap_mw_proxy.item() == e.existing_tx_cap_mw_proxy_same_ba.item() == pytest.approx(720.)
    assert not e.same_utility.item() and e.same_balancing_authority.item()
    assert e.evidence_basis.item() == "ba_proxy" and not e.identity_scenario.item() and e.eligible_main_case.item()
    # the same unit at a different BA gets nothing but a T3 through the shared ISO
    e = build(sites, [unit("ba_proxy", balancing_authority="DUK", identity_level="ba")], tmp_path / "other")
    assert e.delivery_tier.item() == "T3"


def test_shared_iso_opens_t3_but_never_t2_and_a_precise_point_opens_t1(tmp_path):
    sites, _, _ = edge_fixture()
    near = unit("iso_proxy", identity_level="iso", candidate_balancing_authorities="DUK|PJM", candidate_isos="PJM", x_albers=10_000.)
    e = build(sites, [near], tmp_path)
    assert e.delivery_tier.item() == "T1" and e.evidence_basis.item() == "iso_proxy"
    far = dict(near, x_albers=35_000.)
    e = build(sites, [far], tmp_path / "far")
    assert e.delivery_tier.item() == "T3" and not e.identity_scenario.item()  # deterministic T3 wins over a scenario T2


def test_ambiguous_precise_point_keeps_t1_and_only_scenario_grid_edges(tmp_path):
    sites, _, _ = edge_fixture()
    only = unit("location_only", candidate_balancing_authorities="DUK|PJM", candidate_isos="NONISO_SE|PJM",
                identity_candidates="Duke::DUK::NONISO_SE|Dominion::PJM::PJM")
    e = build(sites, [dict(only, x_albers=10_000.)], tmp_path)
    assert e.delivery_tier.item() == "T1" and not e.identity_scenario.item()
    e = build(sites, [only], tmp_path / "t2")
    assert e.delivery_tier.item() == "T2" and e.identity_scenario.item() and not e.eligible_main_case.item()
    assert e.identity_support_ba.item() == "PJM" and e.identity_support_iso.isna().item()
    # no single unit BA at build time: cross-BA proxy (720 x 0.5), same-BA value kept for the runner
    assert e.existing_tx_cap_mw_proxy.item() == pytest.approx(360.) and e.existing_tx_cap_mw_proxy_same_ba.item() == pytest.approx(720.)
    e = build(sites, [dict(only, x_albers=150_000.)], tmp_path / "t3")
    assert e.delivery_tier.item() == "T3" and e.identity_scenario.item() and e.identity_support_iso.item() == "PJM"
    # a site outside every candidate identity gets no grid edge at all
    sites2 = sites.assign(balancing_authority="XYZ", iso="MISO")
    assert build(sites2, [only], tmp_path / "none").empty


def test_city_centroid_units_never_get_a_private_wire_and_carry_the_area_radius(tmp_path):
    sites, _, _ = edge_fixture()
    area = unit("ba_area", balancing_authority="PJM", identity_level="ba", location_precision="centroid",
                geographic_evidence="centroid_only", member_radius_km=25., x_albers=5_000.)
    e = build(sites, [area], tmp_path)
    assert e.delivery_tier.item() == "T2" and e.distance_km.item() == pytest.approx(30.)
    e = build(sites, [dict(area, group_kind="iso_area", balancing_authority=None, identity_level="iso",
                            smr_tiers_deterministic="T3", smr_tiers_scenario="T2")], tmp_path / "iso")
    assert e.delivery_tier.item() == "T3"
    scen = dict(area, group_kind="area_scenario", balancing_authority=None, identity_level="none",
                smr_tiers_deterministic="", smr_tiers_scenario="T2|T3", candidate_balancing_authorities="PJM|DUK")
    e = build(sites, [scen], tmp_path / "scen")
    assert e.delivery_tier.item() == "T2" and e.identity_scenario.item()
    assert build(sites, [unit("unresolved", model_eligible=False)], tmp_path / "pool").empty


def test_regional_residual_units_match_by_state_and_identity_not_by_distance(tmp_path):
    sites, _, _ = edge_fixture()
    regional = unit("regional_residual", balancing_authority="PJM", identity_level="ba", location_precision="regional",
                    geographic_evidence="regional_proxy", x_albers=600_000., cluster_id="REGIONAL:VA:PJM")
    e = build(sites, [regional], tmp_path)
    assert e.delivery_tier.item() == "T2" and e.regional_state_match.item() and e.distance_km.item() == pytest.approx(600.)
    assert e.evidence_basis.item() == "regional_residual" and e.eligible_main_case.item()
    e = build(sites, [dict(regional, balancing_authority="DUK")], tmp_path / "iso")
    assert e.delivery_tier.item() == "T3"           # same ISO, same state, different BA
    assert build(sites, [dict(regional, state="MD")], tmp_path / "md").empty
    assert build(sites, [dict(regional, x_albers=5_000.)], tmp_path / "near").delivery_tier.item() == "T2"  # never T1


def test_legacy_clusters_without_evidence_columns_keep_the_old_gate(tmp_path):
    sites, clusters, cfg = edge_fixture()
    e = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"]
    assert e.delivery_tier.item() == "T2" and e.evidence_basis.item() == "unclassified" and not e.identity_scenario.item()


def gated_tables():
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    cfg, tables = tiny_cfg(), tiny_tables()
    cfg["demand"]["grouping"] = {"enabled": True}
    cfg["demand"]["projection"] = {"seed": 7}
    base = tables["edges"].iloc[[0]]
    rows = []
    for name, basis, scenario, ba, iso in [("e_dg", "territory_proxy", False, None, None), ("e_ba", "ba_proxy", False, None, None),
                                          ("e_scen_ba", "location_only", True, "PJM", None), ("e_scen_iso", "location_only", True, None, "MISO")]:
        # Like the build: identity-scenario edges are never main-case edges until a draw admits them.
        rows.append(base.assign(edge_id=name, site_id=name, evidence_basis=basis, identity_scenario=scenario,
                                identity_support_ba=ba, identity_support_iso=iso, eligible_main_case=not scenario))
    tables["edges"] = pd.concat(rows, ignore_index=True)
    sites = pd.concat([tables["sites"].iloc[[0]].assign(site_id=name) for name in tables["edges"].site_id], ignore_index=True)
    tables["sites"] = sites
    panel = tables["demand"].assign(is_smr_candidate=True, identity_candidates="Duke::DUK::NONISO_SE|Dominion::PJM::PJM|Ameren::AMIL::MISO")
    tables["full_demand_ledger"] = tables["demand"].copy()
    tables["demand_subloads"] = panel.drop_duplicates("cluster_id")
    return cfg, tables, panel


def test_runtime_gate_keeps_only_admitted_evidence_classes(monkeypatch):
    from smr_dc_learning.integrated import national_inputs

    cfg, tables, panel = gated_tables()
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame()))
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support")
    assert set(data.edges.edge_id) == {"e_dg", "e_ba"} and data.identity_draws is None
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides={"smr_eligibility": {"evidence_classes": ["territory_proxy"]}})
    assert set(data.edges.edge_id) == {"e_dg"}
    with pytest.raises(ValueError, match="smr_eligibility"):
        runner.build_run(cfg, tables, policy_id="P1_no_support", overrides={"smr_eligibility": {"evidence_classes": ["unresolved"]}})


def test_identity_scenario_edges_follow_one_sampled_identity_per_run(monkeypatch):
    from smr_dc_learning.integrated import national_inputs

    cfg, tables, panel = gated_tables()
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame()))
    sample = {"smr_eligibility": {"identity_scenarios": "sample"}}
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides=sample)
    assert set(data.edges.edge_id) == {"e_dg", "e_ba"}          # the deterministic reference never samples
    seen = {}
    for draw_id in range(1, 40):
        data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides=sample, draw={"_draw_id": draw_id})
        draws = data.identity_draws.set_index("cluster_id")
        assert draws.loc["c1", "n_candidates"] == 3 and draws.loc["c1", "draw_id"] == draw_id
        kept = set(data.edges.edge_id) - {"e_dg", "e_ba"}
        identity = (draws.loc["c1", "sampled_ba"], draws.loc["c1", "sampled_iso"])
        expected = {"e_scen_ba"} if identity[0] == "PJM" else ({"e_scen_iso"} if identity[1] == "MISO" else set())
        assert kept == expected
        seen[draw_id] = identity
        again, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides=sample, draw={"_draw_id": draw_id})
        assert set(again.edges.edge_id) == set(data.edges.edge_id)   # reproducible within a draw
        assert data.edges.eligible_main_case.astype(bool).all()        # an admitted scenario edge is a main-case edge of its draw
    assert len(set(seen.values())) == 3                              # every candidate identity is reachable across draws


def test_regional_residual_share_opens_the_same_fraction_in_screening_and_in_the_planner():
    from smr_dc_learning.integrated import coordination, learning_state
    from tests.test_integrated_model import ROOT as MODEL_ROOT
    from tests.test_integrated_supply_paths import setup

    learning = learning_state.build_component_sets(MODEL_ROOT, ["ipwr77"], "none")
    original = setup(learning, new=True, price=400.)
    data = original.data
    panel = data.demand.assign(demand_pipeline_expected_mw=120., demand_pipeline_nominal_mw=120., demand_unannounced_mw=80.,
                               demand_group_id="regional-unit")
    params = deepcopy(data.params)
    params.cfg["smr_eligibility"] = {"evidence_classes": [*DEFAULT_EVIDENCE_CLASSES, "regional_residual"], "regional_residual_share": 0.5}
    rebuilt = coordination.ModelData(panel, data.sites, data.edges, params, supply_cohorts=data.supply_cohorts)
    assert rebuilt.D_new["c1", 2035] == 200. and rebuilt.D_new_smr["c1", 2035] == pytest.approx(160.)
    params.cfg["smr_eligibility"] = {"regional_residual_share": 0.0}
    rebuilt = coordination.ModelData(panel, data.sites, data.edges, params, supply_cohorts=data.supply_cohorts)
    assert rebuilt.D_new_smr["c1", 2035] == pytest.approx(120.)


def _admitting_draw(cfg, tables, sample):
    for draw_id in range(1, 40):
        data, state = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides=sample, draw={"_draw_id": draw_id})
        if "e_scen_ba" in set(data.edges.edge_id):
            return data, state
    raise AssertionError("no draw sampled the PJM identity")


def test_admitted_identity_scenario_edges_reach_the_evaluator_as_eligible(monkeypatch):
    from smr_dc_learning.integrated import coordination, evaluator, national_inputs

    cfg, tables, panel = gated_tables()
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame()))
    data, state = _admitting_draw(cfg, tables, {"smr_eligibility": {"identity_scenarios": "sample"}})
    edge = data.edges.set_index("edge_id").loc["e_scen_ba"]
    assert bool(edge.identity_scenario) and bool(edge.identity_scenario_admitted) and bool(edge.eligible_main_case)
    coord = coordination.Coordinator(data, state)
    fac, onsite = coord._costs(data.params.start_year)
    projects = coord._projects(data.params.start_year, fac, onsite, window_years=1, demand_basis="window")
    reasons = projects[projects.edge_id.eq("e_scen_ba")].reason_codes
    assert len(reasons) and not reasons.str.contains("edge_not_eligible").any()
    assert "edge_not_eligible" in evaluator.REASONS


def test_admitted_identity_scenario_edge_keeps_the_state_gate(monkeypatch):
    from smr_dc_learning.integrated import national_inputs

    cfg, tables, panel = gated_tables()
    tables["sites"].loc[tables["sites"].site_id.eq("e_scen_ba"), "state_gate_blocked"] = True
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame()))
    data, _ = _admitting_draw(cfg, tables, {"smr_eligibility": {"identity_scenarios": "sample"}})
    edges = data.edges.set_index("edge_id")
    assert not bool(edges.loc["e_scen_ba", "eligible_main_case"])   # a blocked site stays out of the main case
    assert bool(edges.loc["e_dg", "eligible_main_case"])


def test_sampled_same_ba_scenario_edge_uses_the_same_ba_capacity(monkeypatch):
    from smr_dc_learning.integrated import national_inputs

    cfg, tables, panel = gated_tables()
    edges = tables["edges"].set_index("edge_id")
    grid = dict(delivery_asset="grid_access", same_balancing_authority=False, existing_tx_cap_mw_proxy=360.,
                existing_tx_cap_mw_proxy_same_ba=720., upgrade_cap_mw_max=1500., edge_capacity_mw=1860., grid_access_score=0.5)
    for name, tier in (("e_scen_ba", "T2"), ("e_scen_iso", "T3")):
        for k, v in dict(grid, delivery_tier=tier).items():
            edges.loc[name, k] = v
    tables["edges"] = edges.reset_index()
    tables["sites"].loc[tables["sites"].site_id.eq("e_scen_iso"), "balancing_authority"] = "MISO"
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame()))
    sample = {"smr_eligibility": {"identity_scenarios": "sample"}}
    seen = set()
    for draw_id in range(1, 40):
        data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides=sample, draw={"_draw_id": draw_id})
        kept = data.edges.set_index("edge_id")
        if "e_scen_ba" in kept.index:      # sampled BA PJM equals the site BA PJM: a same-BA connection of this draw
            r = kept.loc["e_scen_ba"]
            assert r.existing_tx_cap_mw_proxy == pytest.approx(720.) and r.edge_capacity_mw == pytest.approx(2220.)
            assert bool(r.same_balancing_authority) and r.grid_access_score == pytest.approx(0.7)
            seen.add("ba")
        if "e_scen_iso" in kept.index:     # sampled BA AMIL differs from the site BA MISO: stays cross-BA
            r = kept.loc["e_scen_iso"]
            assert r.existing_tx_cap_mw_proxy == pytest.approx(360.) and not bool(r.same_balancing_authority)
            seen.add("iso")
    assert seen == {"ba", "iso"}
    assert tables["edges"].set_index("edge_id").loc["e_scen_ba", "existing_tx_cap_mw_proxy"] == 360.   # the input table is not mutated

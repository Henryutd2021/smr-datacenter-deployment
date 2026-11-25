"""Inventory regressions using small on-disk source tables and real spatial algorithms."""
from copy import deepcopy
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from smr_dc_learning.data.dc_load import TierParams
from smr_dc_learning.datacenters.geo import haversine_km


def build(root, cfg):
    module = "smr_dc_learning.integrated.demand_inventory"
    assert find_spec(module) is not None, "the geographic inventory builder is missing"
    return import_module(module).build_inventory(root, cfg, TierParams.default())


@pytest.fixture
def inventory(tmp_path):
    national = pd.DataFrame([
        dict(row_id="n1", name="Alpha VA1", operator_canon="Alpha", lat=38.8, lon=-77.1,
             it_mw_harmonised=10, facility_mw_harmonised=15, pnnl_keys="building:1"),
        dict(row_id="n2", name="Beta VA2", operator_canon="Beta", lat=38.8, lon=-77.2,
             it_mw_harmonised=20, facility_mw_harmonised=30, pnnl_keys="building:2"),
        dict(row_id="n3", name="Remote future", operator_canon="Future", lat=36.0, lon=-80.0,
             it_mw_harmonised=100, facility_mw_harmonised=150, status_group="planned"),
        dict(row_id="n4", name="Undisclosed", lat=38.8, lon=-77.3),
        dict(row_id="n5", name="No coordinates", it_mw_harmonised=7, facility_mw_harmonised=10),
        dict(row_id="n6", name="Another Alpha VA9", operator_canon="Alpha", lat=38.8,
             lon=-77.1001, it_mw_harmonised=30, facility_mw_harmonised=45),
        dict(row_id="n7", name="Distant same grid", operator_canon="Delta", lat=38.8,
             lon=-78.0, it_mw_harmonised=40, facility_mw_harmonised=60),
        dict(row_id="campus", name="Duplicate campus", lat=38.8, lon=-77.1,
             row_role="campus_record_duplicating_backbone_buildings",
             it_mw_harmonised=999, facility_mw_harmonised=1498.5),
    ])
    defaults = dict(row_role="facility_row", status_group="operating", state="VA",
                    operator_class="retail_colo", coordinate_precision="source_point",
                    county="Example County", capacity_mw=np.nan, campus_capacity_mw=np.nan,
                    year_expected=np.nan, in_pnnl=False)
    for col, value in defaults.items():
        national[col] = national[col].fillna(value) if col in national else value
    pnnl = pd.DataFrame([
        dict(key="building:1", name="Alpha VA1", operator_canon="Alpha", lon=-77.1,
             it_mw_harmonised=200, facility_mw_harmonised=300),
        dict(key="building:2", name="Beta VA2", operator_canon="Beta", lon=-77.2,
             it_mw_harmonised=20, facility_mw_harmonised=30),
        dict(key="building:3", name="Alpha VA8", operator_canon="Alpha", lon=-77.1002,
             it_mw_harmonised=5, facility_mw_harmonised=7.5),
        dict(key="building:4", name="Delta VA4", operator_canon="Delta", lon=-78.0,
             it_mw_harmonised=4, facility_mw_harmonised=6),
    ])
    for col, value in dict(lat=38.8, layer="building", operator_class="retail_colo",
                           state_abb="VA", county="Example County", iso="PJM",
                           status="existing_mapped_status_unverified", capacity_tier="A_code",
                           group_role="standalone", exclude_from_analysis=False).items():
        pnnl[col] = value
    pnnl["group_id"] = ["g1", "g2", "g3", "g4"]
    production = pd.DataFrame([
        dict(site_id="b-1", lon=-77.1, utility_name="UTILITY A", cntrl_area="PJM",
             retail_industrial_usd_per_mwh=70),
        dict(site_id="b-2", lon=-77.2, utility_name="UTILITY B", cntrl_area="MISO",
             retail_industrial_usd_per_mwh=90),
        dict(site_id="b-3", lon=-77.1002, utility_name="UTILITY A", cntrl_area="PJM",
             retail_industrial_usd_per_mwh=70),
        dict(site_id="b-4", lon=-78.0, utility_name="UTILITY A", cntrl_area="PJM",
             retail_industrial_usd_per_mwh=70),
    ])
    for col, value in dict(lat=38.8, state_abb="VA", region="PJM", iso="PJM", tier="R",
                           series_id="PJM:WESTERN HUB", is_proxy=False).items():
        production[col] = value
    production.loc[production.site_id.eq("b-2"), ["iso", "region"]] = "MISO"
    cfg = dict(inputs=dict(national_dir="national", capacity_dir="capacity",
                           production_sites="production.parquet", geo_dir="geo"),
               demand=dict(inventory=dict(source="national", radius_km=50, geography="conus",
                                          include_pnnl_supplement=True)))
    for folder in ("national", "capacity", "geo"):
        (tmp_path / folder).mkdir()
    national.to_csv(tmp_path / "national/us_datacenters_clean.csv", index=False)
    pnnl.to_csv(tmp_path / "capacity/pnnl_capacity.csv", index=False)
    production.to_parquet(tmp_path / "production.parquet", index=False)
    return tmp_path, cfg


def test_master_uniqueness_supplement_and_capacity_precedence(inventory):
    result = build(*inventory)
    members = result["members"].set_index("row_id")
    assert members.index.is_unique
    assert members.facility_id.is_unique
    assert "campus" not in members.index
    assert len(members) == 9  # Seven master facilities, two distinct unmatched PNNL units.
    assert members.loc["n1", "it_mw"] == 10
    assert members.loc["n1", "source_lineage"] == "national|pnnl"
    assert set(members.pnnl_key.dropna()) == {"building:1", "building:2", "building:3", "building:4"}
    assert members.loc["n6", "it_mw"] == 30  # Nearness and operator alone are not identity.
    assert members.it_mw.sum() == 216
    assert result["national"].row_id.is_unique


def test_conservation_across_radii_and_no_operating_threshold(inventory):
    root, cfg = inventory
    a = build(root, cfg)
    cfg["demand"]["inventory"]["radius_km"] = 100
    b = build(root, cfg)
    pd.testing.assert_series_equal(a["members"].set_index("row_id").avg_mw_raw.sort_index(),
                                   b["members"].set_index("row_id").avg_mw_raw.sort_index())
    assert a["clusters"].avg_load_mw.sum() == pytest.approx(65.4)
    assert b["clusters"].avg_load_mw.sum() == pytest.approx(65.4)
    assert a["spatial_summary"].spatial_cluster_id.nunique() > b["spatial_summary"].spatial_cluster_id.nunique()
    for result in (a, b):
        m = result["members"]
        located = m[m.cluster_id.notna()]
        assert len(located) == 8
        assert located.cluster_id.isin(result["clusters"].site_id).all()
        for node in result["clusters"].itertuples():
            part = located[located.cluster_id.eq(node.site_id)]
            distances = haversine_km(node.lat_load_weighted, node.lon_load_weighted, part.lat, part.lon)
            assert max(distances) <= node.member_radius_km + 1e-8


def test_pure_pipeline_and_unknown_capacity_are_retained(inventory):
    result = build(*inventory)
    n = result["national"].set_index("row_id")
    nodes = result["clusters"].set_index("site_id")
    future = nodes.loc[n.loc["n3", "cluster_id"]]
    assert future.avg_load_mw == 0
    assert future.n_pipeline == 1
    assert future.capacity_mw_pipeline == 150
    m = result["members"].set_index("row_id")
    assert not m.loc["n4", "capacity_known"]
    assert np.isnan(m.loc["n4", "avg_mw_raw"])
    assert not m.loc["n4", "excluded"]
    assert pd.notna(m.loc["n4", "cluster_id"])
    assert pd.isna(m.loc["n5", "cluster_id"])
    audit = result["coverage"]
    missing = audit[(audit.source == "national") & (audit.source_record_id == "n5")]
    assert missing.coverage_status.item() == "missing_coordinates"
    assert missing.it_mw.item() == 7


def test_grid_identity_partitions_and_no_centroid_attribute_transfer(inventory):
    result = build(*inventory)
    m = result["members"].set_index("row_id")
    c = result["clusters"].set_index("site_id")
    assert m.loc["n1", "spatial_cluster_id"] == m.loc["n2", "spatial_cluster_id"]
    assert m.loc["n1", "cluster_id"] != m.loc["n2", "cluster_id"]
    assert c.loc[m.loc["n1", "cluster_id"], "utility_name"] == "UTILITY A"
    assert c.loc[m.loc["n2", "cluster_id"], "balancing_authority"] == "MISO"
    assert pd.isna(m.loc["n6", "utility_name"])
    assert m.loc["n6", "is_proxy"]
    assert pd.isna(m.loc["n3", "balancing_authority"])
    assert m.loc["n6", "receiving_node_id"] != m.loc["n1", "receiving_node_id"]
    assert c.series_id.notna().all()


def test_source_radius_comparison_and_explicit_supplement_toggle(inventory):
    root, cfg = inventory
    cfg["demand"]["inventory"]["include_pnnl_supplement"] = False
    national = build(root, cfg)
    assert len(national["members"]) == 7
    cfg["demand"]["inventory"]["source"] = "pnnl"
    small = build(root, cfg)
    cfg["demand"]["inventory"]["radius_km"] = 100
    large = build(root, cfg)
    assert len(small["members"]) == len(large["members"]) == 4
    assert small["clusters"].avg_load_mw.sum() == pytest.approx(137.4)
    assert large["clusters"].avg_load_mw.sum() == pytest.approx(137.4)
    assert small["national"].set_index("row_id").loc["n1", "cluster_id"] in set(small["clusters"].site_id)
    assert pd.isna(small["national"].set_index("row_id").loc["n3", "cluster_id"])


def test_facility_polygon_identity_and_nearest_proxy_are_distinguished(inventory):
    root, cfg = inventory
    territories = gpd.GeoDataFrame(
        dict(NAME=["UTILITY C"], STATE=["VA"], TYPE=["COOP"], CNTRL_AREA=["PJM"],
             HOLDING_CO=["UTILITY C"]),
        geometry=[box(-77.35, 38.75, -77.25, 38.85)], crs=4326)
    territories.to_file(root / "geo/hifld_electric_retail_service_territories.gpkg", driver="GPKG")
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n6"), "lon"] = -77.24  # About 0.9 km outside the territory.
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    m = build(root, cfg)["members"].set_index("row_id")
    assert m.loc["n4", "utility_name"] == "UTILITY C"
    assert "facility_polygon" in m.loc["n4", "geographic_evidence"]
    assert "nearest_territory_proxy" in m.loc["n6", "geographic_evidence"]
    assert m.loc["n6", "is_proxy"]
    assert pd.isna(m.loc["n6", "balancing_authority"])


def test_verified_identity_and_ambiguous_identity_are_not_nearest_dedup(inventory):
    root, cfg = inventory
    p = pd.read_csv(root / "capacity/pnnl_capacity.csv")
    p.loc[p.key.eq("building:3"), "name"] = "Another Alpha VA9"
    p.to_csv(root / "capacity/pnnl_capacity.csv", index=False)
    result = build(root, cfg)
    assert len(result["members"]) == 8
    assert result["members"].set_index("row_id").loc["n6", "source_lineage"] == "national|pnnl"
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    other = n[n.row_id.eq("n6")].assign(row_id="n8")
    pd.concat([n, other], ignore_index=True).to_csv(root / "national/us_datacenters_clean.csv", index=False)
    result = build(root, cfg)
    audit = result["coverage"]
    ambiguous = audit[(audit.source == "pnnl") & (audit.source_record_id == "building:3")]
    assert "ambiguous" in ambiguous.match_evidence.item()


def test_conus_scope_and_duplicate_input_ids(inventory):
    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n3"), ["state", "lat", "lon"]] = ["AK", 61.0, -150.0]
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    result = build(root, cfg)
    assert "n3" not in set(result["members"].row_id)
    assert "outside_conus" in set(result["coverage"].coverage_status)
    excluded = result["excluded_geography"]
    assert excluded[excluded.source_record_id.eq("n3")].it_mw.item() == 100
    assert excluded[excluded.source_record_id.eq("n3")].avg_mw_raw.item() == pytest.approx(60)
    pd.concat([n, n.iloc[:1]], ignore_index=True).to_csv(root / "national/us_datacenters_clean.csv", index=False)
    with pytest.raises(ValueError, match="row_id"):
        build(root, cfg)


def test_us_nodes_keep_nonconus_load_and_local_price_evidence(inventory):
    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n3"), ["state", "lat", "lon"]] = ["HI", 21.3, -157.8]
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    prod = pd.read_parquet(root / "production.parquet")
    hawaii = prod.iloc[:1].assign(site_id="hi-reference", state_abb="HI", lat=21.3, lon=-157.8,
                                  iso="NONISO_HI", region="HAWAII", cntrl_area="HECO",
                                  utility_name="HAWAII UTILITY", retail_industrial_usd_per_mwh=250,
                                  retail_match="state")
    pd.concat([prod, hawaii], ignore_index=True).to_parquet(root / "production.parquet", index=False)
    cfg["demand"]["inventory"]["geography"] = "us"
    result = build(root, cfg)
    m = result["members"].set_index("row_id").loc["n3"]
    node = result["clusters"].set_index("site_id").loc[m.cluster_id]
    assert not node.model_eligible
    assert not m.model_eligible
    assert node.capacity_mw_pipeline == 150
    assert node.iso.startswith("NONISO")
    assert node.retail_industrial_usd_per_mwh == 250
    assert node.retail_match == "production_state_reference"
    assert pd.isna(node.utility_name)  # A state price reference does not identify this facility's utility.
    assert result["excluded_geography"].empty


@pytest.mark.parametrize("field,value", [("source", "other"), ("radius_km", 0), ("geography", "world")])
def test_invalid_inventory_configuration(inventory, field, value):
    root, cfg = inventory
    cfg = deepcopy(cfg)
    cfg["demand"]["inventory"][field] = value
    with pytest.raises(ValueError, match=field):
        build(root, cfg)


def test_unmatched_pnnl_pipeline_has_fixed_pipeline_membership(inventory):
    root, cfg = inventory
    p = pd.read_csv(root / "capacity/pnnl_capacity.csv")
    p.loc[p.key.eq("building:4"), "status"] = "planned"
    p.to_csv(root / "capacity/pnnl_capacity.csv", index=False)
    result = build(root, cfg)
    pipeline = result["national"].query("status_group == 'planned'")
    assert set(pipeline.row_id) == {"n3", "PNNL:building:4"}
    assert pipeline.cluster_id.notna().all()
    assert set(pipeline.row_role) == {"facility_row"}
    assert pipeline.set_index("row_id").loc["PNNL:building:4", "it_mw_harmonised"] == 4


@pytest.mark.parametrize("source", ["national", "pnnl"])
@pytest.mark.parametrize("radius", [50, 100])
def test_conflicting_status_uses_one_inventory_for_stock_and_pipeline(inventory, source, radius):
    from smr_dc_learning.integrated import demand

    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n1"), "status_group"] = "planned"
    n.loc[n.row_id.eq("n4"), "status_group"] = "unknown"
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    p = pd.read_csv(root / "capacity/pnnl_capacity.csv")
    p.loc[p.key.eq("building:2"), "status"] = "planned"
    p.to_csv(root / "capacity/pnnl_capacity.csv", index=False)
    cfg["demand"]["inventory"].update(source=source, radius_km=radius, enabled=True)
    result = build(root, cfg)
    dcfg = demand.load_config(Path(__file__).resolve().parents[1] / "config/integrated/base.yaml")["demand"]
    dcfg["inventory"] = cfg["demand"]["inventory"]
    pipeline, _, _ = demand.assign_pipeline(result["national"], result["clusters"], dcfg, TierParams.default())
    expected_rows = {"n1", "n3"} if source == "national" else {"PNNL:building:2"}
    assert set(pipeline.row_id) == expected_rows
    assert pipeline.avg_load_nominal_mw.sum() == pytest.approx(66 if source == "national" else 12)
    assert result["clusters"].avg_load_mw.sum() == pytest.approx(59.4 if source == "national" else 125.4)
    master = result["national"].set_index("row_id")
    assert master.loc["n1", "status_group"] == "planned"
    assert master.loc["n2", "status_group"] == "operating"
    assert master.loc["n1", "original_row_role"] == "facility_row"
    assert master.loc["n1", "pipeline_record_basis"] == ("national_master" if source == "national" else "national_evidence_only")
    audit = result["coverage"].set_index(["source", "source_record_id"])
    assert audit.loc[("national", "n4"), "national_status_group"] == "unknown"
    for national_id, pnnl_id, ns, ps in [("n1", "building:1", "planned", "operating"),
                                        ("n2", "building:2", "operating", "planned")]:
        for key in [("national", national_id), ("pnnl", pnnl_id)]:
            row = audit.loc[key]
            assert row.status_conflict
            assert row.national_status_group == ns
            assert row.pnnl_status_group == ps
            assert row.status_precedence == source
    assert result["members"].status_conflict.sum() == 2


def test_pnnl_mixed_status_campus_keeps_only_independent_pipeline_units(inventory):
    from smr_dc_learning.integrated import demand

    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n1"), ["pnnl_keys", "status_group"]] = ["building:1|building:3", "planned"]
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    p = pd.read_csv(root / "capacity/pnnl_capacity.csv")
    p.loc[p.key.eq("building:3"), "status"] = "planned"
    p.to_csv(root / "capacity/pnnl_capacity.csv", index=False)
    cfg["demand"]["inventory"].update(source="pnnl", enabled=True)
    result = build(root, cfg)
    dcfg = demand.load_config(Path(__file__).resolve().parents[1] / "config/integrated/base.yaml")["demand"]
    dcfg["inventory"] = cfg["demand"]["inventory"]
    pipeline, _, _ = demand.assign_pipeline(result["national"], result["clusters"], dcfg, TierParams.default())
    assert list(pipeline.row_id) == ["PNNL:building:3"]
    assert pipeline.avg_load_nominal_mw.sum() == pytest.approx(3)
    assert result["clusters"].avg_load_mw.sum() == pytest.approx(134.4)
    assert result["national"].row_id.is_unique
    audit = result["coverage"].set_index(["source", "source_record_id"]).loc[("national", "n1")]
    assert audit.status_conflict
    assert audit.pnnl_status_group == "operating|planned"
    assert result["national"].set_index("row_id").loc["PNNL:building:3", "linked_row_ids"] == "n1"


def test_linked_campus_suppresses_child_supplements(inventory):
    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n1"), "pnnl_keys"] = "campus:parent"
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    p = pd.read_csv(root / "capacity/pnnl_capacity.csv")
    p.loc[p.key.isin(["building:1", "building:3"]), ["group_id", "group_role"]] = ["g1", "member_building"]
    campus = p.iloc[:1].assign(key="campus:parent", layer="campus", group_role="campus")
    pd.concat([p, campus], ignore_index=True).to_csv(root / "capacity/pnnl_capacity.csv", index=False)
    result = build(root, cfg)
    assert len(result["members"]) == 8
    assert result["members"].it_mw.sum() == 211
    assert "linked_parent_campus" in result["members"].set_index("row_id").loc["n1", "match_evidence"]


def test_empty_located_inventory_is_auditable(inventory):
    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n = n[n.row_id.eq("n5")]
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    p = pd.read_csv(root / "capacity/pnnl_capacity.csv")
    p.iloc[:0].to_csv(root / "capacity/pnnl_capacity.csv", index=False)
    result = build(root, cfg)
    assert result["clusters"].empty
    assert result["members"].avg_mw_base.sum() == pytest.approx(4.2)
    assert result["coverage"].missing_coordinates.sum() == 1


def test_precise_source_link_cannot_overwrite_known_state(inventory):
    root, cfg = inventory
    p = pd.read_parquet(root / "production.parquet")
    p.loc[p.site_id.eq("b-1"), "state_abb"] = "MD"
    p.to_parquet(root / "production.parquet", index=False)
    member = build(root, cfg)["members"].set_index("row_id").loc["n1"]
    assert member.state_abb == "VA"
    assert "conflict" in member.geographic_evidence


def test_synthetic_future_nodes_cover_empty_states_without_inventing_stock(inventory):
    root, cfg = inventory
    directory = root / "data/raw/geo"
    directory.mkdir(parents=True)
    states = ["AL", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"]
    polygons = gpd.GeoDataFrame(dict(STUSPS=states), geometry=[box(-100 + i * .1, 35, -99.95 + i * .1, 35.05) for i in range(49)], crs=4326)
    shapes = directory / "states"
    shapes.mkdir()
    polygons.to_file(shapes / "states.shp")
    with ZipFile(directory / "cb_2023_us_state_5m.zip", "w") as archive:
        for path in shapes.iterdir():
            archive.write(path, path.name)
    cfg["inputs"]["siting_dir"] = "siting"
    (root / "siting/layers").mkdir(parents=True)
    records = []
    for state, count in [("VA", 10), ("VA", 30), ("MD", 20)]:
        i = states.index(state)
        records.append(dict(lat=35.025, lon=-99.975 + i * .1, net_count=count, ix_count=1, name=state + str(count)))
    pd.DataFrame(records).to_csv(root / "siting/layers/peeringdb_facilities_us.csv", index=False)
    baseline = build(root, cfg)
    module = import_module("smr_dc_learning.integrated.demand_inventory")
    assert hasattr(module, "build_regional_nodes"), "regional-node helper is missing"
    future = module.build_regional_nodes(root, cfg, TierParams.default())
    actual = baseline["clusters"]
    assert set(future.state_abb) == set(states)
    assert len(future) == 49
    assert future.set_index("state_abb").loc["VA", "future_weight"] == 30
    assert future.set_index("state_abb").loc["MD", "future_weight"] == 20
    assert future.set_index("state_abb").loc["AL", "future_weight"] == 1
    assert (future.future_weight > 0).all()
    assert set(future.future_weight_method) == {"peeringdb_max_net_count", "missing_state_floor"}
    assert actual.future_weight.sum() == 0
    assert future.avg_load_mw.sum() == 0
    assert future.n_members.sum() == 0
    assert future.utility_name.isna().all()
    assert future.balancing_authority.isna().all()
    assert set(future.geographic_evidence) == {"regional_proxy"}
    cfg["demand"]["inventory"].update(source="pnnl", radius_km=100)
    other = module.build_regional_nodes(root, cfg, TierParams.default())
    pd.testing.assert_frame_equal(future, other)


def test_centroid_coordinates_are_explicitly_marked_for_edge_screening(inventory):
    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n1"), "coordinate_precision"] = "centroid_only"
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    result = build(root, cfg)
    member = result["members"].set_index("row_id").loc["n1"]
    node = result["clusters"].set_index("site_id").loc[member.cluster_id]
    assert node.geographic_evidence == "centroid_only"
    assert pd.isna(node.utility_name)
    territories = gpd.GeoDataFrame(
        dict(NAME=["UTILITY A", "UTILITY B"], STATE=["VA", "VA"], TYPE=["COOP", "COOP"],
             CNTRL_AREA=["PJM", "PJM"], HOLDING_CO=["A", "B"]),
        geometry=[box(-77.4, 38.7, -77, 38.9), box(-77.3, 38.75, -77, 38.85)], crs=4326)
    territories.to_file(root / "geo/hifld_electric_retail_service_territories.gpkg", driver="GPKG")
    result = build(root, cfg)
    member = result["members"].set_index("row_id").loc["n1"]
    node = result["clusters"].set_index("site_id").loc[member.cluster_id]
    assert node.geographic_evidence == "centroid_only"


def _territories(root, records):
    frame = gpd.GeoDataFrame(pd.DataFrame(records), geometry=[box(*r.pop("bbox")) for r in records], crs=4326)
    frame.to_file(root / "geo/hifld_electric_retail_service_territories.gpkg", driver="GPKG")


def test_overlapping_territories_record_candidates_and_adopt_only_a_shared_ba(inventory):
    root, cfg = inventory
    _territories(root, [
        dict(NAME="UTILITY A", STATE="VA", TYPE="INVESTOR OWNED", CNTRL_AREA="PJM", HOLDING_CO="A", bbox=(-77.4, 38.7, -77.0, 38.9)),
        dict(NAME="UTILITY B", STATE="VA", TYPE="COOPERATIVE", CNTRL_AREA="PJM", HOLDING_CO="B", bbox=(-77.35, 38.75, -77.25, 38.85)),
    ])
    m = build(root, cfg)["members"].set_index("row_id")
    n4 = m.loc["n4"]  # precise point inside both polygons, no production match
    assert n4.geographic_evidence == "ambiguous_facility_polygons"
    assert n4.identity_level == "ba" and n4.balancing_authority == "PJM" and n4.location_precision == "precise"
    assert pd.isna(n4.utility_name)
    assert n4.identity_candidates == "UTILITY A::PJM::PJM|UTILITY B::PJM::PJM"
    assert n4.candidate_balancing_authorities == "PJM" and n4.candidate_isos == "PJM" and n4.n_identity_candidates == 2
    assert m.loc["n1", "identity_level"] == "utility_ba"  # production match keeps the full identity
    assert m.loc["n1", "identity_candidates"] == "UTILITY A::PJM::PJM"
    assert m.loc["n5", "location_precision"] == "none" and m.loc["n5", "identity_level"] == "none"
    node = build(root, cfg)["clusters"].set_index("site_id").loc[n4.cluster_id]
    assert node.identity_level == "ba" and node.balancing_authority == "PJM" and pd.isna(node.utility_name)
    assert node.location_precision == "precise" and node.n_identity_candidates == 2


@pytest.mark.parametrize("areas,level,ba,iso", [
    ([("PJM", "PJM"), ("MISO", "MISO")], "none", None, None),             # two organised markets: nothing shared
    ([("DUK", None), ("CPLE", None)], "iso", None, "NONISO_SE"),            # different BAs, one implied ISO
    ([("PJM", "PJM"), ("NOT AVAILABLE", None)], "none", None, None),       # a missing candidate BA fails closed
])
def test_candidate_sets_share_iso_or_nothing_and_missing_candidates_fail_closed(inventory, areas, level, ba, iso):
    root, cfg = inventory
    _territories(root, [dict(NAME=f"UTILITY {i}", STATE="VA", TYPE="COOP", CNTRL_AREA=cntrl, HOLDING_CO=str(i),
                             bbox=(-77.4, 38.7, -77.0, 38.9)) for i, (cntrl, _iso) in enumerate(areas)])
    n4 = build(root, cfg)["members"].set_index("row_id").loc["n4"]
    assert n4.identity_level == level
    assert (n4.balancing_authority == ba) if ba else pd.isna(n4.balancing_authority)
    if iso:
        assert n4.iso == iso and n4.region == "SOUTHEAST"
    assert n4.n_identity_candidates == 2


def test_city_centroids_use_a_plausible_area_and_never_a_utility_or_a_private_wire_location(inventory):
    root, cfg = inventory
    n = pd.read_csv(root / "national/us_datacenters_clean.csv")
    n.loc[n.row_id.eq("n4"), "coordinate_precision"] = "centroid_only"
    n.to_csv(root / "national/us_datacenters_clean.csv", index=False)
    # The centroid lies only in UTILITY A; UTILITY B is ~12 km away and inside a 25 km plausible-location circle.
    _territories(root, [
        dict(NAME="UTILITY A", STATE="VA", TYPE="INVESTOR OWNED", CNTRL_AREA="PJM", HOLDING_CO="A", bbox=(-77.4, 38.7, -77.2, 38.9)),
        dict(NAME="UTILITY B", STATE="VA", TYPE="COOPERATIVE", CNTRL_AREA="PJM", HOLDING_CO="B", bbox=(-77.15, 38.7, -77.0, 38.9)),
    ])
    cfg["demand"]["inventory"]["identity_candidates"] = dict(centroid_area_radius_km=25)
    m = build(root, cfg)["members"].set_index("row_id")
    n4 = m.loc["n4"]
    assert n4.geographic_evidence == "centroid_only" and n4.location_precision == "centroid"
    assert n4.identity_level == "ba" and n4.balancing_authority == "PJM" and pd.isna(n4.utility_name)
    assert n4.n_identity_candidates == 2
    cfg["demand"]["inventory"]["identity_candidates"] = dict(centroid_area_radius_km=0)
    n4 = build(root, cfg)["members"].set_index("row_id").loc["n4"]
    assert n4.identity_level == "none" and pd.isna(n4.balancing_authority) and n4.n_identity_candidates == 0


def test_state_ba_regional_units_split_the_state_weight_by_resolved_ba_load(inventory):
    root, cfg = inventory
    directory = root / "data/raw/geo"
    directory.mkdir(parents=True)
    states = ["AL", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"]
    polygons = gpd.GeoDataFrame(dict(STUSPS=states), geometry=[box(-100 + i * .1, 35, -99.95 + i * .1, 35.05) for i in range(49)], crs=4326)
    shapes = directory / "states"
    shapes.mkdir()
    polygons.to_file(shapes / "states.shp")
    with ZipFile(directory / "cb_2023_us_state_5m.zip", "w") as archive:
        for path in shapes.iterdir():
            archive.write(path, path.name)
    cfg["inputs"]["siting_dir"] = "siting"
    (root / "siting/layers").mkdir(parents=True)
    i = states.index("VA")
    pd.DataFrame([dict(lat=35.025, lon=-99.975 + i * .1, net_count=30, ix_count=1, name="VA30")]).to_csv(
        root / "siting/layers/peeringdb_facilities_us.csv", index=False)
    cfg["demand"]["future_allocation"] = dict(method="regional_fibre", regional_units="state_ba")
    members = build(root, cfg)["members"]
    module = import_module("smr_dc_learning.integrated.demand_inventory")
    with pytest.raises(ValueError, match="state_ba regional units require"):
        module.build_regional_nodes(root, cfg, TierParams.default())
    future = module.build_regional_nodes(root, cfg, TierParams.default(), members=members)
    va = future[future.state_abb.eq("VA")].set_index("site_id")
    # Resolved VA members: n1 (PJM, 10 MW IT), the PNNL supplements building:3 (PJM, 5) and building:4 (PJM, 4)
    # and n2 (MISO, 20). n3, n6 and n7 have no production match and no territory, so they do not count.
    assert set(va.index) == {"REGIONAL:VA:PJM", "REGIONAL:VA:MISO"}
    assert va.loc["REGIONAL:VA:PJM", "future_weight"] == pytest.approx(30 * 19 / 39)
    assert va.loc["REGIONAL:VA:MISO", "future_weight"] == pytest.approx(30 * 20 / 39)
    assert va.loc["REGIONAL:VA:PJM", "balancing_authority"] == "PJM" and va.loc["REGIONAL:VA:MISO", "iso"] == "MISO"
    assert va.utility_name.isna().all() and set(va.identity_level) == {"ba"} and set(va.location_precision) == {"regional"}
    assert set(va.future_weight_method) == {"peeringdb_max_net_count_x_resolved_ba_load_share"}
    assert va.loc["REGIONAL:VA:PJM", "lat"] == pytest.approx(38.8)
    assert va.loc["REGIONAL:VA:PJM", "lon"] == pytest.approx((10 * -77.1 + 5 * -77.1002 + 4 * -78.0) / 19)
    others = future[~future.state_abb.eq("VA")]
    assert len(others) == 48 and others.site_id.str.count(":").eq(1).all()
    assert others.balancing_authority.isna().all() and set(others.identity_level) == {"none"}
    assert future.future_weight.sum() == pytest.approx(30 + 48)
    assert future.site_id.is_unique and future.receiving_node_id.is_unique


def test_missing_territory_ba_is_completed_from_eia861_before_candidate_matching(inventory):
    from tests.test_integrated_ba_identity import eia861_zip

    root, cfg = inventory
    _territories(root, [
        dict(NAME="UTILITY A", ID=101, STATE="VA", TYPE="INVESTOR OWNED", CNTRL_AREA="NOT AVAILABLE", HOLDING_CO="A", bbox=(-77.4, 38.7, -77.0, 38.9)),
        dict(NAME="UTILITY B", ID=102, STATE="VA", TYPE="COOPERATIVE", CNTRL_AREA="PJM", HOLDING_CO="B", bbox=(-77.35, 38.75, -77.25, 38.85)),
    ])
    n4 = build(root, cfg)["members"].set_index("row_id").loc["n4"]
    assert n4.identity_level == "none"  # without EIA-861 evidence the missing attribute still fails closed
    eia861_zip(root / "f861.zip", delivery_rows=[(101, "Utility A", "VA", "PJM")])
    cfg["inputs"]["eia861_zip"] = "f861.zip"
    n4 = build(root, cfg)["members"].set_index("row_id").loc["n4"]
    assert n4.identity_level == "ba" and n4.balancing_authority == "PJM" and pd.isna(n4.utility_name)
    assert n4.identity_candidates == "UTILITY A::PJM::PJM|UTILITY B::PJM::PJM"


def test_multi_ba_territory_is_resolved_per_state_or_kept_ambiguous_for_an_exact_member(inventory):
    from tests.test_integrated_ba_identity import eia861_zip

    root, cfg = inventory
    _territories(root, [dict(NAME="UTILITY M", ID=103, STATE="VA", TYPE="COOPERATIVE", CNTRL_AREA="PJM, MISO",
                             HOLDING_CO="M", bbox=(-77.35, 38.75, -77.25, 38.85))])
    n4 = build(root, cfg)["members"].set_index("row_id").loc["n4"]
    # The first listed BA is not adopted: without a state record both BAs stay candidates.
    assert n4.geographic_evidence == "facility_polygon" and n4.utility_name == "UTILITY M"
    assert pd.isna(n4.balancing_authority) and n4.identity_level == "utility"
    assert n4.identity_candidates == "UTILITY M::MISO::MISO|UTILITY M::PJM::PJM"
    eia861_zip(root / "f861.zip", sales_rows=[(103, "Utility M", "VA", "MISO")])
    cfg["inputs"]["eia861_zip"] = "f861.zip"
    n4 = build(root, cfg)["members"].set_index("row_id").loc["n4"]
    assert n4.balancing_authority == "MISO" and n4.identity_level == "utility_ba" and n4.iso == "MISO"
    assert n4.identity_candidates == "UTILITY M::MISO::MISO"


def test_production_match_without_a_territory_ba_is_completed_from_eia861(inventory):
    from tests.test_integrated_ba_identity import eia861_zip

    root, cfg = inventory
    production = pd.read_parquet(root / "production.parquet")
    production.loc[production.site_id.eq("b-1"), "cntrl_area"] = "NOT AVAILABLE"
    production.to_parquet(root / "production.parquet", index=False)
    _territories(root, [dict(NAME="UTILITY A", ID=101, STATE="VA", TYPE="INVESTOR OWNED", CNTRL_AREA="NOT AVAILABLE",
                             HOLDING_CO="A", bbox=(-77.4, 38.7, -77.0, 38.9))])
    n1 = build(root, cfg)["members"].set_index("row_id").loc["n1"]
    assert n1.geographic_evidence == "production_identity_match" and n1.identity_level == "utility"
    eia861_zip(root / "f861.zip", delivery_rows=[(101, "Utility A", "VA", "PJM")])
    cfg["inputs"]["eia861_zip"] = "f861.zip"
    n1 = build(root, cfg)["members"].set_index("row_id").loc["n1"]
    assert n1.identity_level == "utility_ba" and n1.balancing_authority == "PJM"
    assert n1.identity_candidates == "UTILITY A::PJM::PJM"

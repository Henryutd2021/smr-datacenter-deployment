import pandas as pd
import pytest

from smr_dc_learning.commercialization.colo import POOL_COLUMNS, POOL_SITE_COLUMNS, build_pools, components, mode_of
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.demand import MEMBER_COLUMNS
from smr_dc_learning.commercialization.inputs import Inputs
from smr_dc_learning.commercialization.schema import COLO_CELL_COLUMNS, COLO_SLOT_COLUMNS, SEGMENT_COLUMNS


class P:  # minimal policy stand-in
    lead_time_factor = 1.0


def seg_row(sid, region, arrival, volume):
    return dict(segment_id=sid, region=region, buyer_class="other", price_bin=50.0, arrival_year=arrival, kind="announced",
                volume_mw=volume, wholesale_usd_per_mwh=40.0, price_level_usd_per_mwh=60.0)


def fake(members, segments, sites, edges, pooling="t1_components", multiplier=1.0, shift=0, slots=1.0):
    """Sites: (site_id, region, earliest, modules); edges: (site_id, cluster_id, lead, km). Returns the build_pools
    arguments after the policy: inputs, config, segments and the segment members."""
    usable = pd.DataFrame([dict(site_id=s, region=r, earliest_order_year=y, max_modules_by_archetype=f'{{"ipwr77": {m}}}')
                           for s, r, y, m in sites])
    t1 = pd.DataFrame(edges, columns=["site_id", "cluster_id", "interconnection_lead_years", "distance_km"])
    lead = pd.DataFrame(dict(site_id=t1.site_id, delivery_tier="T1", interconnection_lead_years=t1.interconnection_lead_years))
    inp = Inputs(root=None, processed_dir=None, anchor_demand=pd.DataFrame(), price_paths=pd.DataFrame(), sites=usable,
                 usable_sites=usable, lead_times=lead, t1_clusters=frozenset(), price_index={}, hashes={}, t1_edges=t1)
    cfg = load_config(overrides={"delivery": {"colo": {"pooling": pooling}}, "demand": {"colocation_share_multiplier": multiplier},
                                 "siting": {"earliest_order_year_shift": shift, "slot_multiplier": slots}})
    return inp, cfg, pd.DataFrame(segments, columns=SEGMENT_COLUMNS), pd.DataFrame(members, columns=MEMBER_COLUMNS)


SITES = [("a", "PJM", 2033, 24), ("b", "PJM", 2036, 6), ("n", "PJM", 2030, 24), ("c", "MISO", 2033, 24), ("d", "MISO", 2034, 24)]
# c1 and c2 share site a (one neighbourhood); c3 only reaches b; c4 is in MISO on sites c and d; n is a nuclear site with no T1 edge
EDGES = [("a", "c1", 2.0, 5.0), ("a", "c2", 2.5, 9.0), ("b", "c3", 3.0, 12.0), ("c", "c4", 1.5, 4.0), ("d", "c4", 1.9, 14.0)]
SEGMENTS = [seg_row("S1", "PJM", 2038, 300.0), seg_row("S2", "PJM", 2039, 500.0), seg_row("S3", "MISO", 2038, 200.0)]
MEMBERS = [("S1", "c1", 100.0, 100.0), ("S1", "c2", 200.0, 200.0), ("S2", "c3", 200.0, 200.0), ("S2", "x", 300.0, 0.0),
           ("S3", "c4", 100.0, 100.0), ("S3", "y", 100.0, 0.0)]


def test_components_union_find():
    e = pd.DataFrame(EDGES, columns=["site_id", "cluster_id", "lead", "km"])
    comp = components(e)
    assert comp["c1"] == comp["c2"] and comp["c3"] != comp["c1"] and comp["c4"] not in (comp["c1"], comp["c3"])


def test_pools_follow_the_t1_neighbourhoods():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES)
    co = build_pools(inp, cfg, P(), seg, mem)
    p = co.pools.set_index("pool_id")
    assert list(co.pools.columns) == POOL_COLUMNS and list(p.index) == ["MISO#1", "PJM#1", "PJM#2"]
    assert (p["mode"] == [mode_of(i) for i in p.index]).all()
    assert set(co.clusters[co.clusters.pool_id == "PJM#1"].cluster_id) == {"c1", "c2"}      # two clusters sharing a site: one pool
    assert set(co.clusters[co.clusters.pool_id == "PJM#2"].cluster_id) == {"c3"}            # no common site: its own pool
    assert set(co.sites[co.sites.pool_id == "MISO#1"].site_id) == {"c", "d"}
    assert "n" not in set(co.sites.site_id)                                                 # early site without a T1 edge: no private wire
    assert p.loc["PJM#1", "n_sites"] == 1 and p.loc["PJM#1", "max_plants"] == 4 and p.loc["PJM#2", "max_plants"] == 1
    assert p.loc["PJM#1", "colo_mw"] == 300.0 and p.loc["PJM#2", "colo_mw"] == 200.0 and p.loc["MISO#1", "colo_mw"] == 100.0
    assert p.loc["PJM#1", "lead_years"] == pytest.approx(2.25) and p.loc["MISO#1", "lead_years"] == pytest.approx(1.7)
    assert co.unpooled_colo_mw == 0.0


def test_pool_slots_and_earliest_year_come_from_its_own_sites():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES)
    co = build_pools(inp, cfg, P(), seg, mem)
    p = co.pools.set_index("pool_id")
    assert p.loc["PJM#1", "earliest_order_year"] == 2033 and p.loc["PJM#2", "earliest_order_year"] == 2036
    assert p.loc["MISO#1", "earliest_order_year"] == 2033
    s = co.slots.set_index(["mode", "year"]).cum_plants
    assert list(co.slots.columns) == COLO_SLOT_COLUMNS and set(co.slots.year) == set(range(2030, 2061))
    assert s[("colo:PJM#1", 2032)] == 0 and s[("colo:PJM#1", 2033)] == 4
    assert s[("colo:PJM#2", 2035)] == 0 and s[("colo:PJM#2", 2036)] == 1
    assert s[("colo:MISO#1", 2033)] == 4 and s[("colo:MISO#1", 2034)] == 8
    first = co.slots[co.slots.cum_plants >= 1].groupby("mode").year.min()
    assert (first == p.set_index("mode").earliest_order_year).all()


def test_slot_multiplier_scales_pool_slots_and_keeps_their_opening_years():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES, slots=3.0)
    co = build_pools(inp, cfg, P(), seg, mem)
    s = co.slots.set_index(["mode", "year"]).cum_plants
    assert s[("colo:PJM#1", 2032)] == 0 and s[("colo:PJM#1", 2033)] == 12 and s[("colo:MISO#1", 2034)] == 24
    p = co.pools.set_index("pool_id")
    assert p.loc["PJM#1", "max_plants"] == 4 and p.loc["PJM#1", "earliest_order_year"] == 2033   # the sites themselves unchanged


def test_cells_cap_each_pool_at_its_own_load():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES)
    co = build_pools(inp, cfg, P(), seg, mem)
    c = co.cells.set_index(["segment_id", "mode"]).cap_mw
    assert list(co.cells.columns) == COLO_CELL_COLUMNS
    assert c.to_dict() == {("S1", "colo:PJM#1"): 300.0, ("S2", "colo:PJM#2"): 200.0, ("S3", "colo:MISO#1"): 100.0}
    bound = mem.groupby("segment_id").colo_mw.sum()                                        # the segment's colo-flagged MW
    assert (co.cells.groupby("segment_id").cap_mw.sum() <= bound.reindex(co.cells.segment_id.unique()) + 1e-9).all()
    assert co.pools.set_index("pool_id").cap_mw.to_dict() == {"MISO#1": 100.0, "PJM#1": 300.0, "PJM#2": 200.0}
    # the multiplier scales a pool's load down, never above the cluster's increments in the segment
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES, multiplier=0.5)
    half = build_pools(inp, cfg, P(), seg, mem).cells.set_index(["segment_id", "mode"]).cap_mw
    assert half[("S1", "colo:PJM#1")] == 150.0 and half[("S2", "colo:PJM#2")] == 100.0
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES, multiplier=0.0)
    assert build_pools(inp, cfg, P(), seg, mem).cells.empty
    # a multiplier outside [0, 1] is a configuration error (more co-location needs wider T1 eligibility, not modelled)
    for bad in (3.0, -1.0):
        with pytest.raises(ValueError, match="colocation_share_multiplier"):
            load_config(overrides={"demand": {"colocation_share_multiplier": bad}})


def test_region_pooling_merges_a_regions_neighbourhoods():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES, pooling="region")
    co = build_pools(inp, cfg, P(), seg, mem)
    p = co.pools.set_index("pool_id")
    assert list(p.index) == ["MISO#all", "PJM#all"] and p.loc["PJM#all", "n_clusters"] == 3 and p.loc["PJM#all", "n_sites"] == 2
    assert p.loc["PJM#all", "earliest_order_year"] == 2033 and p.loc["PJM#all", "max_plants"] == 5
    assert p.loc["PJM#all", "lead_years"] == pytest.approx(2.5)                            # median of the 2.0 / 2.5 / 3.0 edges
    s = co.slots.set_index(["mode", "year"]).cum_plants
    assert s[("colo:PJM#all", 2033)] == 4 and s[("colo:PJM#all", 2036)] == 5
    c = co.cells.set_index(["segment_id", "mode"]).cap_mw
    assert c.to_dict() == {("S1", "colo:PJM#all"): 300.0, ("S2", "colo:PJM#all"): 200.0, ("S3", "colo:MISO#all"): 100.0}


def test_a_site_serves_one_region():
    # site c (MISO) also reaches the PJM cluster c1, nearer than its own c4: it stays with its own region;
    # site e (SPP) reaches c1 (PJM, 6 km) and c4 (MISO, 5 km): the nearest cluster's region; site f (MISO) reaches only c3 (PJM)
    sites = [*SITES, ("e", "SPP", 2033, 24), ("f", "MISO", 2035, 12)]
    edges = [*EDGES, ("c", "c1", 2.2, 3.0), ("e", "c1", 2.0, 6.0), ("e", "c4", 2.9, 5.0), ("f", "c3", 1.0, 2.0)]
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, sites, edges)
    co = build_pools(inp, cfg, P(), seg, mem)
    p = co.pools.set_index("pool_id")
    assert list(co.sites.columns) == POOL_SITE_COLUMNS and not co.sites.site_id.duplicated().any()
    pool_sites = co.sites.groupby("pool_id").site_id.apply(set).to_dict()
    assert pool_sites == {"MISO#1": {"c", "d", "e"}, "PJM#1": {"a"}, "PJM#2": {"b", "f"}}
    assert co.sites.set_index("site_id").site_region.to_dict()["f"] == "MISO"          # a pool may use a site across the border
    assert p.loc["PJM#1", "lead_years"] == pytest.approx(2.25) and p.loc["MISO#1", "lead_years"] == pytest.approx(1.9)
    assert p.loc["MISO#1", "max_plants"] == 12 and p.loc["PJM#2", "max_plants"] == 3 and p.loc["PJM#2", "earliest_order_year"] == 2035
    s = co.slots.set_index(["mode", "year"]).cum_plants
    assert s[("colo:PJM#2", 2034)] == 0 and s[("colo:PJM#2", 2035)] == 2 and s[("colo:PJM#2", 2036)] == 3


def test_a_pool_may_stand_wholly_across_the_border():
    # site g (MISO) reaches only the PJM cluster c5: its pool PJM#3 is a PJM pool whose plants stand on MISO land
    sites = [*SITES, ("g", "MISO", 2034, 12)]
    edges = [*EDGES, ("g", "c5", 1.2, 7.0)]
    members = [*MEMBERS, ("S2", "c5", 50.0, 50.0)]
    inp, cfg, seg, mem = fake(members, SEGMENTS, sites, edges)
    co = build_pools(inp, cfg, P(), seg, mem)
    p = co.pools.set_index("pool_id")
    assert list(co.pools.columns) == POOL_COLUMNS and co.pools.columns[-1] == "cap_mw"
    assert p.loc["PJM#3", "region"] == "PJM"
    assert co.sites.set_index("site_id").loc["g", "pool_id"] == "PJM#3" and p.loc["PJM#3", "max_plants"] == 2
    assert co.cells.set_index(["segment_id", "mode"]).cap_mw[("S2", "colo:PJM#3")] == 50.0


def test_pool_lead_and_earliest_follow_the_policy_and_the_siting_shift():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, EDGES, shift=1)

    class Slow:
        lead_time_factor = 2.0
    co = build_pools(inp, cfg, Slow(), seg, mem)
    p = co.pools.set_index("pool_id")
    assert p.loc["PJM#1", "lead_years"] == pytest.approx(2.0 * 2.25) and p.loc["MISO#1", "lead_years"] == pytest.approx(2.0 * 1.7)
    assert p.loc["PJM#1", "earliest_order_year"] == 2034 and p.loc["PJM#2", "earliest_order_year"] == 2037
    s = co.slots.set_index(["mode", "year"]).cum_plants
    assert s[("colo:PJM#1", 2033)] == 0 and s[("colo:PJM#1", 2034)] == 4


def test_clusters_without_a_usable_t1_site_are_unpooled():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, [e for e in EDGES if e[1] != "c3"])
    co = build_pools(inp, cfg, P(), seg, mem)
    assert list(co.pools.pool_id) == ["MISO#1", "PJM#1"] and co.unpooled_colo_mw == 200.0
    assert ("S2", "colo:PJM#2") not in set(zip(co.cells.segment_id, co.cells["mode"], strict=True))


def test_no_t1_edges_means_no_pools():
    inp, cfg, seg, mem = fake(MEMBERS, SEGMENTS, SITES, [])
    co = build_pools(inp, cfg, P(), seg, mem)
    assert co.pools.empty and list(co.pools.columns) == POOL_COLUMNS and co.cells.empty and co.slots.empty and co.sites.empty
    assert co.unpooled_colo_mw == 600.0

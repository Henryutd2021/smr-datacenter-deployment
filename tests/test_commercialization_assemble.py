import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.assemble import build
from smr_dc_learning.commercialization.config import deep_merge, load_config
from smr_dc_learning.commercialization.inputs import load_inputs

DATA = ROOT / "data/processed/integrated_grouped_2026-09-25d"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="frozen inputs not present")


@pytest.fixture(scope="module")
def inputs():
    return load_inputs(ROOT, load_config())


def test_build_default_platform(inputs):
    data, ctx = build(ROOT, load_config(), inputs)
    assert data.years[0] == 2030 and data.years[-1] == 2060 and len(data.years) == 31
    assert data.plant_output_mw == pytest.approx(0.93 * 6 * 77.0)
    assert data.criterion.sunset_year == 2035 and data.criterion.line_modules_per_year == 12
    assert 0 < len(data.contracts) < 60000 and len(data.plants) > 0
    assert set(data.contracts.window) <= {"green", "recontract"}
    assert data.learning_modules[0] == 0 and np.all(np.diff(data.learning_cost_usd) > 0)
    reach = 6 * sum(int(c // 6) for c in data.manufacturing_cap_modules.values())
    assert data.learning_modules[-1] == reach and data.merchant_share_max == pytest.approx(0.2)
    assert all(v > 0 for v in data.capex_pv_factor.values())
    assert data.capex_pv_factor[2033] < data.capex_pv_factor[2036] * (1.07 ** 3)   # ITC lowers the 2033 factor
    assert ctx.supported[2035] and not ctx.supported[2036]


def test_public_min_support_requires_unsupported_policy(inputs):
    with pytest.raises(ValueError, match="project-specific support"):           # config.validate rejects it first ...
        load_config(overrides={"lens": "public_min_support"})
    with pytest.raises(ValueError, match="project-specific support"):           # ... and build before reading any input
        build(ROOT, deep_merge(load_config(), {"lens": "public_min_support"}))
    data, ctx = build(ROOT, load_config(overrides={"lens": "public_min_support", "policy": {"case": "P1_no_support"}}), inputs)
    assert data.criterion.sunset_year == 2035 and ctx.supported[2035] and not ctx.supported[2036]


def test_private_wire_pools_on_frozen_inputs(inputs):
    data, ctx = build(ROOT, load_config(), inputs)
    co = ctx.colo
    assert not co.sites.site_id.duplicated().any() and not co.pools.pool_id.duplicated().any()      # a site serves one pool
    assert co.pools.colo_mw.sum() == pytest.approx(ctx.members.colo_mw.sum()) and co.unpooled_colo_mw == 0.0   # pools cover all colo MW
    assert co.pools.n_clusters.sum() == co.clusters.cluster_id.nunique() == len(co.clusters)
    assert (co.pools.earliest_order_year >= 2033).all() and (data.colo_slots[data.colo_slots.year < 2033].cum_plants == 0).all()
    assert co.pools.lead_years.between(1.0, 3.0).all()
    assert set(co.pools["mode"]) == set(data.colo_slots["mode"]) and set(data.colo_cells["mode"]) <= set(co.pools["mode"])
    # the (segment, pool) cells hold each segment's private-wire load exactly once (multiplier 1)
    per_seg = data.colo_cells.groupby("segment_id").cap_mw.sum()
    colo_mw = ctx.members.groupby("segment_id").colo_mw.sum()
    pd.testing.assert_series_equal(per_seg, colo_mw[colo_mw > 0].reindex(per_seg.index), check_names=False)
    assert set(per_seg.index) == set(colo_mw.index[colo_mw > 0])
    assert (per_seg <= ctx.segments.set_index("segment_id").volume_mw.reindex(per_seg.index) + 1e-9).all()
    plants, contracts = data.plants, data.contracts
    colo_p = plants[plants["mode"] != "grid"]
    colo_c = contracts[contracts["mode"] != "grid"]
    earliest = co.pools.set_index("mode").earliest_order_year
    assert colo_p["mode"].str.startswith("colo:").all() and (colo_p.year >= colo_p["mode"].map(earliest)).all()
    assert (colo_c.year >= colo_c["mode"].map(earliest)).all()
    cells = data.colo_cells
    assert set(zip(colo_c.segment_id, colo_c["mode"], strict=True)) <= set(zip(cells.segment_id, cells["mode"], strict=True))
    assert (colo_p.delivery_year - colo_p.year == 5).all()                         # T1 leads of about 2 years: construction binds
    signed = set(zip(colo_c.region, colo_c["mode"], colo_c.year, strict=True))      # a private-wire plant row needs a contract row
    assert all(k in signed for k in zip(colo_p.region, colo_p["mode"], colo_p.year, strict=True))
    assert list(plants.columns[:7]) == ["region", "mode", "year", "delivery_year", "fixed_pv_usd", "merchant_pv_usd_per_mw",
                                        "project_supported"]
    # every plant row, private wires included, counts against its own region's plant slots, and that region has slots
    assert set(plants.region) <= set(data.region_slots.region)
    rs = data.region_slots.set_index(["region", "year"]).cum_plants
    assert rs[("PJM", 2030)] >= 1 and (plants[plants["mode"] == "grid"].year.min() == 2030)   # existing sites open 2030-2032
    assert data.min_fill == pytest.approx(0.2)


def test_region_pooling_sensitivity_on_frozen_inputs(inputs):
    data, ctx = build(ROOT, load_config(overrides={"delivery": {"colo": {"pooling": "region"}}}), inputs)
    base, bctx = build(ROOT, load_config(), inputs)
    co = ctx.colo
    assert co.pools.pool_id.str.endswith("#all").all() and co.pools.region.is_unique
    assert set(co.pools.region) == set(bctx.colo.pools.region) and co.pools.n_clusters.sum() == bctx.colo.pools.n_clusters.sum()
    assert co.pools.colo_mw.sum() == pytest.approx(bctx.colo.pools.colo_mw.sum()) and len(co.sites) == len(bctx.colo.sites)
    # pooling moves load between pools, never in or out of a segment's private-wire volume
    per_seg = lambda d: d.colo_cells.groupby("segment_id").cap_mw.sum().sort_index()  # noqa: E731
    pd.testing.assert_series_equal(per_seg(base), per_seg(data))
    pd.testing.assert_frame_equal(data.plants[data.plants["mode"] == "grid"].reset_index(drop=True),
                                  base.plants[base.plants["mode"] == "grid"].reset_index(drop=True))


def test_macro_noniso_pooling_on_frozen_inputs(inputs):
    data, ctx = build(ROOT, load_config(overrides={"delivery": {"grid": {"noniso_pooling": "macro"}}}), inputs)
    base, bctx = build(ROOT, load_config(), inputs)
    for frame in (ctx.segments, data.plants, data.region_slots, ctx.colo.pools):
        assert not frame.region.str.contains(":").any()                            # ISOs and the non-ISO areas only
    assert {"NONISO_W", "NONISO_SE"} <= set(data.region_slots.region) and ctx.demand_tally["unassigned_ba_mw"] == 0.0
    assert set(data.region_slots.region) == set(ctx.segments.region)                # every supply region now has demand
    load = lambda c: c.segments.volume_mw.sum() + c.demand_tally["small_segments_mw"]  # noqa: E731
    assert load(ctx) == pytest.approx(load(bctx))                                   # the same load, placed by area
    slots = lambda d: d.region_slots.groupby("year").cum_plants.sum()  # noqa: E731
    pd.testing.assert_series_equal(slots(data), slots(base))                        # the same sites, pooled by area

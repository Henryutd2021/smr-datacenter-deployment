import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.demand import MEMBER_COLUMNS, build_segments, increments
from smr_dc_learning.commercialization.inputs import Inputs, load_inputs, region_key
from smr_dc_learning.commercialization.supply import site_plants

DATA = ROOT / "data/processed/integrated_grouped_2026-09-25d"
INDEX = {2026: 0.99, 2027: 0.98, 2028: 0.97, 2029: 0.965, 2030: 0.96}     # stand-in for the input build's national price index


def anchor_rows():
    rows = []
    gates = dict(model_eligible=True, evidence_class_allowed=True, is_smr_candidate=True)
    for y in range(2026, 2031):
        # announced cluster in PJM, clean buyer, ramps 0 -> 300 MW over 2028-2030; ISO outside price = LMP 40 + 8 + capacity 10
        a = {2026: 0, 2027: 0, 2028: 100, 2029: 200, 2030: 300}[y]
        rows.append(dict(cluster_id="c1", year=y, iso="PJM", balancing_authority="PJM", state="VA", tier="H",
                         serviceable_expected_mw=a, residual_serviceable_mw=0.0, demand_pipeline_expected_mw=a, demand_unannounced_mw=0.0,
                         demand_existing_mw=50.0, outside_price_usd_per_mwh=58.0, lmp_mean_usd_per_mwh=40.0, series_id="PJM_DOM",
                         capacity_adder_usd_per_mwh=10.0, delivery_adder_usd_per_mwh=8.0, outside_price_basis="lmp_plus_adders",
                         retail_industrial_usd_per_mwh=85.0, candidate_balancing_authorities="PJM", **gates))
        # non-ISO cluster without BA or candidates, other buyer, unannounced growth 0 -> 40; the input build prices it at EIA-861 retail
        u = {2026: 0, 2027: 10, 2028: 20, 2029: 30, 2030: 40}[y]
        rows.append(dict(cluster_id="c2", year=y, iso="NONISO_W", balancing_authority=None, state="UT", tier="W",
                         serviceable_expected_mw=u, residual_serviceable_mw=u, demand_pipeline_expected_mw=0.0, demand_unannounced_mw=u,
                         demand_existing_mw=0.0, outside_price_usd_per_mwh=71.0, lmp_mean_usd_per_mwh=float("nan"), series_id=None,
                         capacity_adder_usd_per_mwh=0.0, delivery_adder_usd_per_mwh=0.0, outside_price_basis="retail_eia861",
                         retail_industrial_usd_per_mwh=71.0, candidate_balancing_authorities=None,
                         **dict(gates, evidence_class_allowed=False, is_smr_candidate=False)))
        # Alaska is dropped
        rows.append(dict(cluster_id="c3", year=y, iso="NONISO_AK", balancing_authority=None, state="AK", tier="E",
                         serviceable_expected_mw=10 * (y - 2026), residual_serviceable_mw=0.0, demand_pipeline_expected_mw=10 * (y - 2026),
                         demand_unannounced_mw=0.0, demand_existing_mw=0.0, outside_price_usd_per_mwh=200.0, lmp_mean_usd_per_mwh=90.0,
                         series_id="AK",
                         capacity_adder_usd_per_mwh=0.0, delivery_adder_usd_per_mwh=0.0, outside_price_basis="retail_eia861",
                         retail_industrial_usd_per_mwh=200.0, candidate_balancing_authorities="CEA", **gates))
    df = pd.DataFrame(rows)
    df["region"] = [region_key(i, b) for i, b in zip(df.iso, df.balancing_authority, strict=True)]
    return df


def sites_rows():
    return pd.DataFrame(dict(site_id=["s1", "s2", "s3"], iso=["NONISO_W"] * 3, balancing_authority=["PACE", "PACE", "WACM"],
                             state=["UT", "UT", "UT"], region=["NONISO_W:PACE", "NONISO_W:PACE", "NONISO_W:WACM"],
                             **{"available__S2_screen_strict": [True, True, True]}, state_gate_blocked=[False] * 3))


def cfg_with(**demand):
    cfg = load_config()
    cfg["demand"].update(demand)
    return cfg


def inputs(rows):
    paths = pd.DataFrame([dict(cluster_id=c, year=y, price_usd_per_mwh=p * INDEX[y])
                          for c, p in rows.groupby("cluster_id").outside_price_usd_per_mwh.first().items() for y in INDEX])
    return Inputs(root=ROOT, processed_dir=ROOT, anchor_demand=rows, price_paths=paths, sites=sites_rows(), usable_sites=sites_rows(),
                  lead_times=pd.DataFrame(), t1_clusters=frozenset({"c1"}), price_index={}, hashes={})


def test_increments_rules():
    inc, tally = increments(anchor_rows(), sites_rows(), frozenset({"c1"}), cfg_with(unannounced_share=0.5, existing_turnover_per_year=0.1,
                                                                                       existing_turnover_start_year=2029))
    assert "c3" not in set(inc.cluster_id)
    ann = inc[(inc.cluster_id == "c1") & (inc.kind == "announced")].set_index("year").mw
    assert ann.to_dict() == {2028: 100.0, 2029: 100.0, 2030: 100.0}
    un = inc[(inc.cluster_id == "c2") & (inc.kind == "unannounced")]
    assert un.region.unique().tolist() == ["NONISO_W:PACE"]          # no candidate BA: state majority
    assert un.mw.sum() == pytest.approx(20.0)                         # 0.5 x 40
    ex = inc[(inc.cluster_id == "c1") & (inc.kind == "existing")].set_index("year").mw
    assert ex.to_dict() == {2029: pytest.approx(5.0), 2030: pytest.approx(5.0)}
    assert inc[(inc.cluster_id == "c1") & (inc.kind == "announced")].colo_flag.all()
    assert not inc[inc.kind != "announced"].colo_flag.any()
    assert set(inc.buyer_class) == {"clean_buyer", "other"}
    assert (inc[inc.cluster_id == "c1"].wholesale == 50.0).all()
    assert inc[inc.cluster_id == "c2"].wholesale.to_numpy() == pytest.approx(40.0 + 6.3)   # NaN LMP -> national median; non-ISO capacity
    # gross increments before the gates (Alaska's 40 MW included, the whole unannounced residual) and the MW of each gate
    assert tally == {"announced_mw": pytest.approx(340.0), "unannounced_mw": pytest.approx(40.0), "existing_turnover_mw": pytest.approx(10.0),
                     "non_conus_mw": pytest.approx(40.0), "ineligible_mw": 0.0, "unassigned_ba_mw": 0.0}


def test_noniso_lmp_is_filled_from_its_hub_series_first():
    rows = anchor_rows()
    hub = rows[rows.cluster_id == "c1"].assign(cluster_id="c6", lmp_mean_usd_per_mwh=60.0, series_id="MISO_LA")
    rows = pd.concat([rows, hub], ignore_index=True)
    wholesale = lambda r: increments(r, sites_rows(), frozenset(), cfg_with(unannounced_share=1.0))[0].groupby("cluster_id").wholesale.first()  # noqa: E731
    assert wholesale(rows)["c2"] == pytest.approx(50.0 + 6.3)                               # no series: the national median
    rows.loc[rows.cluster_id == "c2", "series_id"] = "MISO_LA"
    assert wholesale(rows)["c2"] == pytest.approx(60.0 + 6.3)                               # its hub series' LMP


@pytest.mark.parametrize("basis,c1,c2", [("wholesale_plus_adders", 58.5, 40.0 + 8.0 + 6.3), ("as_built", 58.5, 71.0),
                                         ("retail", 85.0, 71.0)])
def test_reference_price_basis(basis, c1, c2):
    rows = anchor_rows()
    rows.loc[rows.cluster_id == "c1", ["delivery_adder_usd_per_mwh", "outside_price_usd_per_mwh"]] = [8.5, 58.5]   # a Texas-style adder
    inc = increments(rows, sites_rows(), frozenset(), cfg_with(unannounced_share=1.0, reference_price_basis=basis))[0].set_index("cluster_id")
    assert (inc.loc["c1", "base_price"] == c1).all() and inc.loc["c2", "base_price"].to_numpy() == pytest.approx(c2)
    assert (inc.loc["c1", "wholesale"] == 50.0).all() and inc.loc["c2", "wholesale"].to_numpy() == pytest.approx(46.3)   # basis-independent
    assert inc.loc["c1", "outside_price"].eq(58.5).all() and inc.loc["c2", "outside_price"].eq(71.0).all()


def test_reference_price_basis_fallbacks():
    rows = anchor_rows()
    rows.loc[rows.cluster_id == "c1", "retail_industrial_usd_per_mwh"] = float("nan")
    inc = increments(rows, sites_rows(), frozenset(), cfg_with(reference_price_basis="retail"))[0]
    assert (inc[inc.cluster_id == "c1"].base_price == 58.0).all()                    # no retail price: as-built value
    inc = increments(anchor_rows(), sites_rows(), frozenset(), cfg_with(unannounced_share=1.0, noniso_capacity_value_usd_per_mwh=13.8))[0]
    c2 = inc[inc.cluster_id == "c2"]
    assert c2.base_price.to_numpy() == pytest.approx(40.0 + 8.0 + 13.8) and c2.wholesale.to_numpy() == pytest.approx(53.8)


def test_reference_price_ignores_the_smr_grid_adder():
    # delivery.grid.adder is the seller-side cost of an SMR delivering over the grid (a sensitivity); the
    # buyer's reference keeps its own delivery cost: the input row value, else demand.reference_delivery_adder_usd_per_mwh
    cfg = cfg_with(unannounced_share=1.0)
    cfg["delivery"]["grid"]["adder_usd_per_mwh"] = 12.0
    inc = increments(anchor_rows(), sites_rows(), frozenset(), cfg)[0].groupby("cluster_id").base_price.first()
    assert inc["c1"] == 58.0 and inc["c2"] == pytest.approx(40.0 + 8.0 + 6.3)
    inc = increments(anchor_rows(), sites_rows(), frozenset(), cfg_with(unannounced_share=1.0, reference_delivery_adder_usd_per_mwh=12.0))[0]
    base = inc.groupby("cluster_id").base_price.first()
    assert base["c1"] == 58.0 and base["c2"] == pytest.approx(40.0 + 12.0 + 6.3)       # only rows without an input adder move
    assert (inc[inc.cluster_id == "c1"].wholesale == 50.0).all() and inc[inc.cluster_id == "c2"].wholesale.to_numpy() == pytest.approx(46.3)


def test_capacity_value_mode_uniform():
    rows = anchor_rows()
    by = lambda **kw: increments(rows, sites_rows(), frozenset(), cfg_with(unannounced_share=1.0, **kw))[0].groupby("cluster_id")  # noqa: E731
    asb = by()                                                                            # as_built: PJM keeps its input adder 10
    assert asb.base_price.first()["c1"] == 58.0 and asb.wholesale.first()["c1"] == 50.0
    uni = by(capacity_value_mode="uniform")                                               # every region gets the configured value
    for c in ("c1", "c2"):
        assert uni.base_price.first()[c] == pytest.approx(40.0 + 8.0 + 6.3) and uni.wholesale.first()[c] == pytest.approx(46.3)
    zero = by(capacity_value_mode="uniform", noniso_capacity_value_usd_per_mwh=0.0)
    assert zero.base_price.first().to_dict() == {"c1": pytest.approx(48.0), "c2": pytest.approx(48.0)}
    built = by(capacity_value_mode="uniform", reference_price_basis="as_built")           # as_built: ISO rows follow the mode,
    assert built.base_price.first()["c1"] == pytest.approx(40.0 + 8.0 + 6.3) and built.wholesale.first()["c1"] == pytest.approx(46.3)
    assert built.base_price.first()["c2"] == 71.0                                         # non-ISO rows keep their input price


def test_transient_unannounced_is_not_double_counted():
    rows = anchor_rows()
    bump = {2026: 0.0, 2027: 10.0, 2028: 20.0, 2029: 0.0, 2030: 40.0}      # early residual absorbed in 2029, then regrows
    m = rows.cluster_id == "c2"
    rows.loc[m, "demand_unannounced_mw"] = rows.loc[m, "year"].map(bump)
    rows.loc[m, ["serviceable_expected_mw", "residual_serviceable_mw", "demand_pipeline_expected_mw"]] = 0.0
    inc = increments(rows, sites_rows(), frozenset(), cfg_with(unannounced_share=1.0))[0]
    un = inc[(inc.cluster_id == "c2") & (inc.kind == "unannounced")].set_index("year").mw
    assert un.to_dict() == {2030: pytest.approx(40.0)}                    # plain positive differences would give 60


def test_unknown_ba_exclude():
    inc, tally = increments(anchor_rows(), sites_rows(), frozenset(), cfg_with(unannounced_share=1.0, unknown_ba="exclude"))
    assert "c2" not in set(inc.cluster_id)
    assert tally["unassigned_ba_mw"] == pytest.approx(40.0)


def unknown_rows():
    """Unknown-BA clusters, 100 MW each: El Paso (EPE sites only in NM), an ISO-only candidate, a UT cluster whose candidates differ
    by state."""
    base = anchor_rows()
    one = base[base.cluster_id == "c2"]
    rows = []
    for cid, state, cands in (("ep", "TX", "EPE|ERCO"), ("ia", "TX", "XYZ|ERCO"), ("ut", "UT", "WACM|PACE")):
        r = one.assign(cluster_id=cid, state=state, candidate_balancing_authorities=cands, lmp_mean_usd_per_mwh=30.0)
        r["serviceable_expected_mw"] = r["demand_pipeline_expected_mw"] = r.year.map({2026: 0.0, 2027: 100.0, 2028: 100.0, 2029: 100.0,
                                                                                        2030: 100.0})
        r["residual_serviceable_mw"] = 0.0
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def unknown_sites():
    regions = ["NONISO_W:EPE"] * 3 + ["NONISO_W:PACE"] * 2 + ["NONISO_W:WACM"] * 6 + ["ERCOT"]
    states = ["NM"] * 3 + ["UT"] * 2 + ["UT"] + ["WY"] * 5 + ["TX"]
    return pd.DataFrame(dict(site_id=[f"s{i}" for i in range(len(regions))], region=regions, state=states))


def test_unknown_ba_candidates():
    inc, tally = increments(unknown_rows(), unknown_sites(), frozenset(), cfg_with())
    placed = inc.groupby("cluster_id").region.first().to_dict()
    assert placed == {"ep": "NONISO_W:EPE",      # no EPE site in Texas: the candidate's sites in New Mexico
                      "ia": "ERCOT",             # no non-ISO candidate has a site: the ISO candidate
                      "ut": "NONISO_W:PACE"}     # PACE has more sites in Utah, although WACM has more overall
    assert tally["unassigned_ba_mw"] == 0.0


def test_macro_noniso_pooling_pools_demand_and_sites_by_noniso_area():
    cfg = cfg_with(unannounced_share=1.0, unknown_ba="exclude")
    cfg["delivery"]["grid"]["noniso_pooling"] = "macro"
    inc, tally = increments(unknown_rows(), unknown_sites(), frozenset(), cfg)
    # every non-ISO row belongs to its area, so no BA is unknown and nothing is unassigned, whatever unknown_ba says
    assert set(inc.region) == {"NONISO_W"} and tally["unassigned_ba_mw"] == 0.0
    inp = inputs(anchor_rows())
    inp.usable_sites = unknown_sites().assign(max_modules_by_archetype='{"ipwr77": 6}', earliest_order_year=2033)
    regions = site_plants(inp, cfg).region
    assert set(regions) == {"NONISO_W", "ERCOT"} and (regions == "NONISO_W").sum() == 11


def test_eligibility_gates():
    rows = anchor_rows()
    pool = rows[rows.cluster_id == "c1"].assign(cluster_id="c4", model_eligible=False, is_smr_candidate=False,   # accounting-only pool
                                                lmp_mean_usd_per_mwh=100.0)
    rows = pd.concat([rows, pool], ignore_index=True)
    kept = lambda rule: increments(rows, sites_rows(), frozenset(), cfg_with(unannounced_share=1.0, eligibility=rule))  # noqa: E731
    assert set(kept("all")[0].cluster_id) == {"c1", "c2", "c4"}
    inc, tally = kept("model_eligible")
    assert set(inc.cluster_id) == {"c1", "c2"} and tally["ineligible_mw"] == pytest.approx(300.0)
    for rule in ("all", "model_eligible"):                                # the gate does not move the LMP fill of kept rows
        assert kept(rule)[0].query("cluster_id == 'c2'").wholesale.to_numpy() == pytest.approx((40.0 + 100.0) / 2 + 6.3)
    assert set(kept("evidence_allowed")[0].cluster_id) == {"c1"} and set(kept("smr_candidate")[0].cluster_id) == {"c1"}
    assert kept("smr_candidate")[1]["ineligible_mw"] == pytest.approx(340.0)


def test_segments_are_annual_with_rescaled_price_paths():
    seg, prices, _, _ = build_segments(inputs(anchor_rows()), cfg_with(unannounced_share=1.0))
    s = seg[seg.kind == "announced"]
    assert s.volume_mw.sum() == pytest.approx(300.0)
    assert sorted(s.arrival_year.tolist()) == [2028, 2029, 2030]          # one segment per arrival year
    assert (s.price_bin == 50.0).all() and (s.wholesale_usd_per_mwh == 50.0).all() and (s.price_level_usd_per_mwh == 58.0).all()
    p = prices.set_index(["segment_id", "year"]).price_usd_per_mwh
    sid = s.segment_id.iloc[0]
    assert p[(sid, 2030)] == pytest.approx(58.0 * 0.96) and p[(sid, 2070)] == pytest.approx(58.0 * 0.96)   # level x index, flat after
    u = seg[seg.kind == "unannounced"]                                     # c2's input retail path rescaled to its reference price
    assert u.price_level_usd_per_mwh.to_numpy() == pytest.approx(54.3) and (u.price_bin == 50.0).all()
    assert all(p[(sid, y)] == pytest.approx(54.3 * 0.96) for sid in u.segment_id for y in (2030, 2070))


def test_retail_basis_paths_are_rescaled_to_the_reference_price():
    for basis, level in (("wholesale_plus_adders", 54.3), ("as_built", 71.0)):
        seg, prices, _, _ = build_segments(inputs(anchor_rows()), cfg_with(unannounced_share=1.0, reference_price_basis=basis))
        u = seg[seg.kind == "unannounced"].merge(prices, on="segment_id").set_index("year")
        assert u.price_level_usd_per_mwh.to_numpy() == pytest.approx(level)
        assert (u.price_usd_per_mwh / u.price_level_usd_per_mwh).loc[2030].to_numpy() == pytest.approx(0.96)   # path / level = index


def test_segment_tally_and_members():
    cfg = cfg_with(unannounced_share=1.0, existing_turnover_per_year=0.1, existing_turnover_start_year=2029, min_segment_mw=12.0)
    seg, _, m, tally = build_segments(inputs(anchor_rows()), cfg)
    total, inc_tally = increments(anchor_rows(), sites_rows(), frozenset(), cfg)
    assert tally == dict(inc_tally, small_segments_mw=pytest.approx(40.0 + 10.0))   # four 10 MW c2 cohorts and two 5 MW turnover segments
    assert list(m.columns) == MEMBER_COLUMNS and set(m.segment_id) == set(seg.segment_id)
    assert m.mw.sum() == pytest.approx(300.0) and seg.volume_mw.sum() == pytest.approx(300.0)
    assert m.colo_mw.sum() == pytest.approx(300.0) and set(m.cluster_id) == {"c1"}
    assert seg.volume_mw.sum() + tally["small_segments_mw"] == pytest.approx(total.mw.sum())


@pytest.mark.skipif(not DATA.exists(), reason="frozen inputs not present")
def test_segments_on_frozen_inputs_conserve_announced_load():
    cfg = load_config()
    inp = load_inputs(ROOT, cfg)
    seg, prices, _, tally = build_segments(inp, cfg)
    ann = seg[seg.kind == "announced"].volume_mw.sum() / 1000
    assert 85.0 < ann <= 97.1                         # 97.0 GW nationally; AK/HI and the accounting-only pools (3.8 GW) drop
    assert seg.segment_id.is_unique and (seg.volume_mw > 0).all()
    assert 300 < len(seg) < 900
    assert prices.groupby("segment_id").year.nunique().eq(cfg["horizon"]["last_demand_year"] - cfg["horizon"]["base_year"] + 1).all()
    assert seg.wholesale_usd_per_mwh.between(15.0, 150.0).all()
    assert tally["unassigned_ba_mw"] == 0.0 and seg[seg.region == "NONISO_W:EPE"].volume_mw.sum() > 700.0   # El Paso load is kept
    everything, all_tally = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters,
                                       dict(cfg, demand=dict(cfg["demand"], eligibility="all")))
    drops = ("non_conus_mw", "ineligible_mw", "unassigned_ba_mw", "small_segments_mw")
    assert seg.volume_mw.sum() + sum(tally[k] for k in drops) == pytest.approx(everything.mw.sum() + sum(all_tally[k] for k in drops[:3]))
    # announced increments are those of announced (pipeline) load only: the gross tally is its persistent envelope
    a = inp.anchor_demand.sort_values(["cluster_id", "year"])
    env = a.demand_pipeline_expected_mw[::-1].groupby(a.cluster_id[::-1]).cummin()[::-1]
    assert tally["announced_mw"] == pytest.approx(env.groupby(a.cluster_id).diff().clip(lower=0.0)[a.year >= 2027].sum())
    trend = prices[prices.year == 2030].merge(seg, on="segment_id")
    # the input level is the 2024 price at index year 2025, so the 2030 trend is the index ratio, not 1
    assert (trend.price_usd_per_mwh / trend.price_level_usd_per_mwh).to_numpy() == pytest.approx(0.96348, abs=1e-5)


@pytest.mark.skipif(not DATA.exists(), reason="frozen inputs not present")
def test_reference_basis_on_frozen_inputs():
    cfg = load_config()
    inp = load_inputs(ROOT, cfg)
    for basis in ("wholesale_plus_adders", "as_built"):
        inc = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, load_config(overrides={"demand": {"reference_price_basis": basis}}))[0]
        iso = inc[~inc.region.str.startswith("NONISO")]
        assert len(iso) and (iso.base_price == iso.outside_price).all(), basis    # ISO rows keep exactly the input outside price
    noniso = inc[inc.region.str.startswith("NONISO")]
    assert (noniso.base_price == noniso.outside_price).all()                     # as_built: the input retail price
    wh = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, cfg)[0]
    noniso = wh[wh.region.str.startswith("NONISO")]
    assert np.average(noniso.base_price, weights=noniso.mw) < np.average(noniso.outside_price, weights=noniso.mw) - 20.0
    # capacity uniform under as_built: ISO rows take the wholesale-equivalent price with the uniform value, non-ISO rows keep the input's
    uniform = lambda basis: increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, load_config(overrides={  # noqa: E731
        "demand": {"reference_price_basis": basis, "capacity_value_mode": "uniform"}}))[0]
    ab, wu = uniform("as_built"), uniform("wholesale_plus_adders")
    iso = ~ab.region.str.startswith("NONISO")
    assert (ab.base_price[iso] == wu.base_price[iso]).all() and (ab.base_price[~iso] == ab.outside_price[~iso]).all()


@pytest.mark.skipif(not DATA.exists(), reason="frozen inputs not present")
def test_unannounced_increments_equal_the_persistent_2050_level():
    cfg = load_config(overrides={"demand": {"unannounced_share": 1.0}})
    inp = load_inputs(ROOT, cfg)
    inc = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, cfg)[0]
    kept = set(inc.cluster_id)
    a = inp.anchor_demand
    level_2050 = a[(a.year == 2050) & a.cluster_id.isin(kept)].demand_unannounced_mw.sum()
    assert inc[inc.kind == "unannounced"].mw.sum() == pytest.approx(level_2050, rel=1e-3)


@pytest.mark.skipif(not DATA.exists(), reason="frozen inputs not present")
def test_reference_price_and_capacity_value_sensitivities_on_frozen_inputs():
    cfg = load_config()
    inp = load_inputs(ROOT, cfg)
    # the SMR's grid delivery adder (a sensitivity) moves no reference price, so no segment
    base, high = (build_segments(inp, load_config(overrides={"delivery": {"grid": {"adder_usd_per_mwh": v}}})) for v in (8.0, 12.0))
    for a, b in zip(base[:3], high[:3], strict=True):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert base[3] == high[3]
    # uniform capacity value: every row's capacity term is the configured 6.3, in place of the input ISO adders
    a = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, cfg)[0]
    u = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, load_config(overrides={"demand": {"capacity_value_mode": "uniform"}}))[0]
    assert a[["cluster_id", "year", "kind", "mw"]].equals(u[["cluster_id", "year", "kind", "mw"]])
    adder = a.merge(inp.anchor_demand[["cluster_id", "year", "capacity_adder_usd_per_mwh"]], on=["cluster_id", "year"], how="left")
    noniso = a.region.str.startswith("NONISO").to_numpy()
    expected = np.where(noniso, 0.0, 6.3 - adder.capacity_adder_usd_per_mwh.fillna(0.0).to_numpy())
    assert (u.base_price - a.base_price).to_numpy() == pytest.approx(expected, abs=1e-9)
    assert (u.wholesale - a.wholesale).to_numpy() == pytest.approx(expected, abs=1e-9)
    caps = adder[~noniso].groupby("region").capacity_adder_usd_per_mwh.max()
    assert (caps >= 0.0).all() and set(caps.index[caps > 0]) == {"ISONE", "PJM"}   # as_built: only PJM and ISONE carry an adder

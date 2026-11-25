"""Demand compression must preserve accounting and prevent invented delivery."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import demand_groups as dg


def fixture():
    attrs, members, rows, cohorts, prices = [], [], [], [], []
    for i, (mw, evidence, price) in enumerate([(60., "facility_polygon", 80.), (60., "facility_polygon", 90.),
                                              (200., "ambiguous_facility_polygons", 80.), (30., "ambiguous_facility_polygons", 80.)]):
        cid = f"n{i}"
        known = evidence == "facility_polygon"
        attr = dict(cluster_id=cid, state="VA", iso="PJM", region="PJM", utility="U" if known else None,
                    balancing_authority="B" if known else None, receiving_node_id="r" if known else cid,
                    geographic_evidence=evidence, model_eligible=True, lat=38.+i*.01, lon=-78., tier="H",
                    series_id="PJM:A", outside_price_usd_per_mwh=price, clean_firm_requirement="preferred",
                    is_synthetic=False, fibre_access_score=.8, member_radius_km=0., existing_load_base_mw=20.,
                    # candidate ISOs of the overlapping territories (identity-scenario T3 needs an organised market)
                    candidate_isos=None if known else "PJM")
        attrs.append(attr)
        members.append(dict(facility_id=f"f{i}", cluster_id=cid, lat=attr['lat'], lon=-78., avg_mw_raw=mw,
                            avg_mw_base=20., excluded=False, geographic_evidence=evidence))
        cohorts.append(dict(cluster_id=cid, cohort_id="unknown", load_mw=20., base_load_year=2026,
                            available_from_year=2026, contract_end_year=np.nan, current_supply="grid",
                            exit_cost_usd_per_kw=0., conversion_cost_usd_per_kw=0., evidence_status="unknown"))
        for y in [2026, *range(2035, 2041)]:
            rows.append(dict(attr, year=y, demand_existing_mw=20., demand_pipeline_expected_mw=mw,
                             demand_pipeline_nominal_mw=mw*3, demand_unannounced_mw=0.,
                             demand_expected_mw=20.+mw, demand_nominal_mw=20.+mw*3,
                             demand_flexible_expected_mw=0., demand_flexible_mw=0., demand_fixed_mw=20.+mw*3,
                             demand_training_like_expected_mw=0., demand_training_like_mw=0.))
            prices.append(dict(cluster_id=cid, option_id="grid", year=y, price_usd_per_mwh=price))
    cfg = dict(demand=dict(grouping=dict(enabled=True, core_radius_km=50., max_radius_km=100.,
                                       max_pairwise_km=200., screening_start_year=2035, screening_end_year=2040,
                                       sustained_years=5, explicit_min_avg_mw=100., standalone_min_avg_mw=150.),
                           data_vintage_year=2026),
               model=dict(start_year=2030, existing_load_turnover=dict(case="cohort", unknown_contract_case="locked")))
    return pd.DataFrame(rows), pd.DataFrame(members), pd.DataFrame(cohorts), pd.DataFrame(prices), cfg


def grouped(panel, members, cohorts, prices, cfg):
    built = dg.build_demand_groups(panel, members, cohorts, cfg)
    result = dg.aggregate_grouped_demand(panel, cohorts, prices, built['mapping'], built['subloads'], built['groups'], cfg)
    return built, result


def test_groups_reduce_nodes_without_averaging_prices_or_inventing_connections():
    p,m,c,prices,cfg = fixture()
    b,r = grouped(p,m,c,prices,cfg)
    # one territory-proxy group (two prices) plus two precise-location units whose identity stays ambiguous
    assert len(b['groups']) == 3 and set(b['groups'].group_kind) == {'territory_proxy', 'location_only'}
    assert r['panel'].cluster_id.nunique() == 4
    physical = r['groups'].query("group_kind == 'territory_proxy'")
    assert len(physical) == 1 and physical.is_smr_candidate.all()  # 60 + 60 passes group 100
    assert physical.smr_tiers_deterministic.item() == 'T1|T2|T3'
    units = r['groups'].query("group_kind == 'location_only'").set_index('demand_group_id')
    assert units.smr_tiers_deterministic.eq('T1').all() and units.smr_tiers_scenario.eq('T2|T3').all()
    assert units.utility.isna().all() and units.balancing_authority.isna().all()
    assert sorted(units.is_smr_candidate) == [False, True]  # 200 MW single unit passes 150; 30 MW does not
    assert set(r['outside_price_paths'].price_usd_per_mwh) == {80.,90.}
    assert r['supply_cohorts'].load_mw.sum() == pytest.approx(c.load_mw.sum())
    for col in [k for k in p if k.startswith('demand_') and k.endswith('_mw')]:
        np.testing.assert_allclose(p.groupby('year')[col].sum(),r['panel'].groupby('year')[col].sum(),atol=1e-6)


def test_strict_gate_reproduces_territory_only_candidates_without_changing_accounting():
    p,m,c,prices,cfg = fixture()
    b,_ = grouped(p,m,c,prices,cfg)
    strict = deepcopy(cfg)
    strict['model']['smr_eligibility'] = dict(evidence_classes=['territory_proxy'])
    r = dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],strict)
    g = r['groups'].set_index('group_kind')
    assert g.loc['territory_proxy','is_smr_candidate']
    assert not g.loc['location_only','is_smr_candidate'].any()
    assert set(g.loc['location_only','candidate_tier']) == {'evidence_class_excluded'}
    assert not g.loc['location_only','evidence_class_allowed'].any()
    for col in [k for k in p if k.startswith('demand_') and k.endswith('_mw')]:
        np.testing.assert_allclose(p.groupby('year')[col].sum(),r['panel'].groupby('year')[col].sum(),atol=1e-6)
    market = r['market_by_evidence']
    assert set(market.group_kind) == {'territory_proxy','location_only'}
    y = market[market.year.eq(2040)].set_index('group_kind')
    assert y.loc['location_only','candidate_serviceable_expected_mw'] == 0.
    assert y.loc['location_only','serviceable_expected_mw'] == pytest.approx(230.)
    assert y.loc['territory_proxy','candidate_serviceable_expected_mw'] == pytest.approx(120.)
    assert y.share_of_national_expected.sum() == pytest.approx(1.)


@pytest.mark.parametrize('bad', [dict(evidence_classes=['unresolved']), dict(evidence_classes=['nonsense']),
                                 dict(evidence_classes=[]), dict(regional_residual_share=1.5),
                                 dict(identity_scenarios='guess')])
def test_invalid_eligibility_options_fail_closed(bad):
    p,m,c,prices,cfg = fixture()
    b,_ = grouped(p,m,c,prices,cfg)
    cfg = deepcopy(cfg)
    cfg['model']['smr_eligibility'] = bad
    with pytest.raises(ValueError, match='smr_eligibility'):
        dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],cfg)


def test_fixed_membership_reclassifies_realized_projects_and_locked_stock():
    p,m,c,prices,cfg=fixture()
    b,_r=grouped(p,m,c,prices,cfg)
    p['demand_pipeline_expected_mw']=0.
    p['demand_expected_mw']=p.demand_existing_mw
    locked=dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],cfg)
    assert not locked['groups'].is_smr_candidate.any()
    assert locked['groups'].nominal_watchlist.any()
    cfg=deepcopy(cfg)
    cfg['model']['existing_load_turnover']['unknown_contract_case']='open'
    c['load_mw']=200.
    p['demand_existing_mw']=200.
    p['demand_expected_mw']=200.
    unlocked=dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],cfg)
    assert unlocked['groups'].query('model_eligible').is_smr_candidate.all()


def test_one_year_spike_is_not_five_year_sustained_demand():
    p,m,c,prices,cfg=fixture()
    p.loc[p.year != 2040,'demand_pipeline_expected_mw']=0.
    _,r=grouped(p,m,c,prices,cfg)
    assert not r['groups'].is_smr_candidate.any()


def test_different_electrical_cells_cannot_merge_and_mapping_is_order_independent():
    p,m,c,prices,cfg=fixture()
    p.loc[p.cluster_id=='n1','receiving_node_id']='other'
    p.loc[p.cluster_id=='n1','utility']='Other'
    a,_=grouped(p,m,c,prices,cfg)
    b,_=grouped(p.sample(frac=1,random_state=4),m.sample(frac=1,random_state=5),c,prices,cfg)
    pd.testing.assert_frame_equal(a['mapping'].sort_values('source_cluster_id').reset_index(drop=True),
                                  b['mapping'].sort_values('source_cluster_id').reset_index(drop=True))
    assert len(a['groups'].query("group_kind == 'territory_proxy'"))==2


def test_duplicate_or_missing_source_mapping_fails_instead_of_dropping_load():
    p,m,c,prices,cfg=fixture()
    b,_=grouped(p,m,c,prices,cfg)
    for broken in [b['mapping'].iloc[:-1],pd.concat([b['mapping'],b['mapping'].iloc[:1]])]:
        with pytest.raises(ValueError,match='mapping'):
            dg.aggregate_grouped_demand(p,c,prices,broken,b['subloads'],b['groups'],cfg)


def test_regional_residual_never_supplies_physical_candidate_threshold():
    p,m,c,prices,cfg=fixture()
    p.loc[p.cluster_id=='n0','is_synthetic']=True
    p.loc[p.cluster_id=='n0','geographic_evidence']='regional_proxy'
    p.loc[p.cluster_id=='n0','demand_unannounced_mw']=10000.
    b,r=grouped(p,m,c,prices,cfg)
    g=r['groups'].set_index('group_kind')
    assert g.loc['regional_residual','candidate_tier']=='regional_residual_uncertain'
    assert not g.loc['regional_residual','is_smr_candidate']
    assert not g.loc['territory_proxy','is_smr_candidate']  # remaining known singleton 60 < 150
    assert g.loc['regional_residual','smr_tiers_deterministic']=='T2|T3'
    # Only the explicit scenario share opens the residual, and only when the class is admitted.
    cfg=deepcopy(cfg)
    cfg['model']['smr_eligibility']=dict(regional_residual_share=0.25)
    r=dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],cfg)
    g=r['groups'].set_index('group_kind')
    assert not g.loc['regional_residual','is_smr_candidate'] and g.loc['regional_residual','sustained_expected_mw']==pytest.approx(2560.)  # 25 % residual + the unit's 60 MW pipeline
    cfg['model']['smr_eligibility']=dict(evidence_classes=[*dg.DEFAULT_EVIDENCE_CLASSES,'regional_residual'],regional_residual_share=0.25)
    r=dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],cfg)
    g=r['groups'].set_index('group_kind')
    assert g.loc['regional_residual','is_smr_candidate'] and g.loc['regional_residual','candidate_tier']=='regional_scenario_candidate'
    y=r['market_by_evidence'].query('year==2040').set_index('group_kind')
    assert y.loc['regional_residual','residual_serviceable_mw']==pytest.approx(2500.)
    assert y.loc['regional_residual','demand_unannounced_mw']==pytest.approx(10000.)


def test_heterogeneous_source_stock_paths_cannot_redistribute_contracts():
    p,m,c,prices,cfg=fixture()
    p.loc[p.cluster_id=='n1','outside_price_usd_per_mwh']=80.  # n0 + n1 now share one economic subload
    prices.loc[prices.cluster_id=='n1','price_usd_per_mwh']=80.
    b,_=grouped(p,m,c,prices,cfg)
    assert b['subloads'].query("group_kind == 'territory_proxy'").n_source_nodes.item()==2
    p.loc[(p.cluster_id=='n1') & (p.year==2040),'demand_existing_mw']=10.
    with pytest.raises(ValueError,match='stock survival profiles'):
        dg.aggregate_grouped_demand(p,c,prices,b['mapping'],b['subloads'],b['groups'],cfg)


def test_removed_source_capacity_override_requires_explicit_remap():
    p,m,c,prices,cfg=fixture()
    b,_=grouped(p,m,c,prices,cfg)
    model={'supply_paths':{'technologies':{'grid':{'existing_capacity_mw_by_cluster':{'n0':100}}}}}
    with pytest.raises(ValueError,match='source-specific model overrides'):
        dg.validate_group_model_overrides(model,p,b['subloads'])


def test_missing_identity_sentinels_do_not_become_electrical_evidence():
    p,m,c,prices,cfg=fixture()
    p.loc[p.cluster_id.isin(['n0','n1']),'balancing_authority']='NOT AVAILABLE'
    b,r=grouped(p,m,c,prices,cfg)
    assert not b['groups'].group_kind.isin(['territory_proxy','ba_proxy']).any()
    assert b['groups'].smr_tiers_deterministic.eq('T1').all()  # precise points keep only the distance path
    assert b['groups'].balancing_authority.isna().all() and b['groups'].utility.isna().all()
    assert b['subloads'].balancing_authority.isna().all() and b['subloads'].utility.isna().all()
    assert r['groups'].set_index('demand_group_id').is_smr_candidate.sum()==1  # the 200 MW precise unit alone


def test_single_units_below_screening_reach_are_pooled_for_accounting_only():
    p,m,c,prices,cfg=fixture()
    # n3: 30 MW expected / 90 MW nominal pipeline plus 20 MW stock -> a 110 MW nominal envelope cannot reach 150 MW
    cfg=deepcopy(cfg)
    cfg['demand']['grouping']['pool_single_units_below_nominal_mw']=120.
    b,r=grouped(p,m,c,prices,cfg)
    g=r['groups'].set_index('group_kind')
    assert 'background_pool' in g.index and g.loc['background_pool','n_source_nodes']==1
    assert g.loc['background_pool','candidate_tier']=='background_pool' and not g.loc['background_pool','model_eligible']
    assert b['mapping'].set_index('source_cluster_id').loc['n3','source_evidence_class']=='location_only'
    assert g.loc['background_pool','source_evidence_classes']=='location_only'
    assert b['subloads'].query("group_kind == 'background_pool'").receiving_node_id.str.startswith('ACCOUNTING:').all()
    assert g.loc['location_only','n_source_nodes']==1  # the 200 MW unit keeps its own supply unit
    for col in [k for k in p if k.startswith('demand_') and k.endswith('_mw')]:
        np.testing.assert_allclose(p.groupby('year')[col].sum(),r['panel'].groupby('year')[col].sum(),atol=1e-6)
    cfg['demand']['grouping']['pool_single_units_below_nominal_mw']=0.
    b,_=grouped(p,m,c,prices,cfg)
    assert 'background_pool' not in set(b['groups'].group_kind)
    cfg['demand']['grouping']['pool_single_units_below_nominal_mw']=200.
    with pytest.raises(ValueError,match='standalone'):
        grouped(p,m,c,prices,cfg)
    cfg['demand']['grouping']['pool_single_units_below_nominal_mw']=50.
    cfg['model']['smr_eligibility']=dict(evidence_classes=['background_pool'])
    with pytest.raises(ValueError,match='smr_eligibility'):
        grouped(p,m,c,prices,cfg)

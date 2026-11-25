import json

import numpy as np
import pytest
import yaml

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization import learning_analysis as la
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.economics import standby_per_mw_yr
from smr_dc_learning.integrated import learning_state as ls

PI = {2022: 118.023, 2024: 125.428}
BASE = {"L0_component_base": {}}
V7 = {"wacc7_20y_tail": la.FINANCE_VARIANTS["wacc7_20y_tail"]}
BUS = ("plant_bus",)
needs_git = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="records git provenance: needs a git checkout")
TAIL = 29.65   # about the model's own tail on an earlier input build (model_tail_price: 0.8 x volume-weighted wholesale)


def design():
    return ls.design_params(["ipwr77"], 0.93, price_index=PI, basis_year=2024)["ipwr77"]


def test_decomposition_sums_to_foak():
    d = la.decomposition(ROOT, load_config(), PI)
    assert d.usd_per_kw.sum() == pytest.approx(10000.0 * 125.428 / 118.023, rel=1e-9)
    assert d.share.sum() == pytest.approx(1.0)
    assert set(d.category) == {"learning", "constant", "contingency", "indirect"}


def test_price_curve_reference_points():
    cur = la.price_curves(ROOT, load_config(), PI, design(), BASE, V7, plant_grid=np.array([1, 100, 100_000]), bases=BUS)
    p = cur.set_index("plant").price_usd_per_mwh
    assert p[1] == pytest.approx(181.7, abs=0.2)                     # BatchSpec.cost_recovery_ppa at the anchor
    assert p[100_000] < p[100] < p[1]


def test_delivered_bases_carry_the_milp_delivery_terms():
    cfg = load_config()
    cur = la.price_curves(ROOT, cfg, PI, design(), BASE, V7, plant_grid=[1], tail_price=TAIL).set_index("basis").price_usd_per_mwh
    assert cur["plant_bus"] == pytest.approx(181.7, abs=0.2)
    assert cur["plant_bus"] < cur["delivered_colo"] < cur["delivered_grid"]   # colo: lower adder and upgrade than the grid
    assert la.basis_terms(cfg, PI, "plant_bus") == {}
    grid = la.basis_terms(cfg, PI, "delivered_grid", TAIL)
    assert set(grid) == {"adder", "haircut", "upgrade_usd_per_kw", "standby_per_mw_yr", "tail_price", "bypass_credit"}   # on time: no pre-arrival year
    assert grid["upgrade_usd_per_kw"] == 300.0 and grid["standby_per_mw_yr"] == standby_per_mw_yr(cfg, PI) and grid["bypass_credit"] == 0.0
    assert la.basis_terms(cfg, PI, "delivered_colo", TAIL)["bypass_credit"] == 0.0
    with pytest.raises(ValueError):
        la.basis_terms(cfg, PI, "delivered_grid")


def test_colo_basis_nets_the_private_wire_bypass_value():
    kw = dict(price_index=PI, design=design(), cases=BASE, variants=V7, bases=("delivered_grid", "delivered_colo"), tail_price=TAIL)
    base, bypass = load_config(), load_config(overrides={"delivery": {"colo": {"bypass_value_usd_per_mwh": 10.0}}})
    p0 = la.price_curves(ROOT, base, plant_grid=[1, 217], **kw).set_index(["basis", "plant"]).price_usd_per_mwh
    p1 = la.price_curves(ROOT, bypass, plant_grid=[1, 217], **kw).set_index(["basis", "plant"]).price_usd_per_mwh
    assert np.allclose(p1.xs("delivered_colo") - p0.xs("delivered_colo"), -10.0) and np.allclose(p1.xs("delivered_grid"), p0.xs("delivered_grid"))
    limit = lambda cfg: la.prices_at_scale(ROOT, cfg, gwe_points=(), reach_years=(), **kw).set_index("basis").limit_price_infinite_volume  # noqa: E731
    assert limit(bypass)["delivered_colo"] == pytest.approx(limit(base)["delivered_colo"] - 10.0)
    req = dict(root=ROOT, price_index=PI, design=design(), variant=V7["wacc7_20y_tail"], floor_share=0.20, basis="delivered_colo", tail_price=TAIL)
    assert la.required_system_lr(85.0, 50.0, cfg=bypass, **req) == pytest.approx(la.required_system_lr(95.0, 50.0, cfg=base, **req), abs=1e-9)


def test_prices_at_scale_are_monotone_between_foak_and_the_limit():
    cases = {k: la.DEFAULT_CASES[k] for k in ("L0_component_base", "L3_noak_premium_learns", "L4_two_bucket_fleet", "L5_system_15pct")}
    s = la.prices_at_scale(ROOT, load_config(), PI, design(), cases, V7, tail_price=TAIL)
    assert set(s.basis) == set(la.BASES) and len(s) == 12
    cols = ["price_foak", "price_at_10_gwe", "price_at_50_gwe", "price_at_100_gwe", "price_at_reach_2050", "price_at_reach_2060"]
    assert (s.reach_gwe_2050 < s.reach_gwe_2060).all()
    for _, r in s.iterrows():
        seq = r[cols].to_numpy(dtype=float)           # scales rise along the columns (reach 2050 > 100 GWe)
        assert np.all(np.diff(seq) < 0)
        if r.has_capex_floor:
            assert seq[-1] > r.limit_price_infinite_volume > 0 and r.limit_unit_cost_usd_per_kw > 0
        else:                                         # no capital-cost floor: no limit, not O&M + fuel
            assert r.case == "L4_two_bucket_fleet" and np.isnan(r.limit_price_infinite_volume) and np.isnan(r.limit_unit_cost_usd_per_kw)
    s = s.set_index(["case", "basis"])
    assert s.loc[("L0_component_base", "plant_bus"), "price_foak"] == pytest.approx(181.7, abs=0.2)
    assert s.loc[("L3_noak_premium_learns", "plant_bus"), "limit_price_infinite_volume"] < s.loc[("L0_component_base", "plant_bus"), "limit_price_infinite_volume"]
    gap = lambda col: s.loc[("L0_component_base", "delivered_grid"), col] - s.loc[("L0_component_base", "plant_bus"), col]  # noqa: E731
    assert gap("limit_price_infinite_volume") == pytest.approx(gap("price_foak"), rel=1e-9)   # the delivery terms do not depend on capex


def test_required_learning_rate_is_monotone_and_nan_below_the_floor():
    kw = dict(root=ROOT, cfg=load_config(), price_index=PI, design=design(), variant=la.FINANCE_VARIANTS["wacc7_20y_tail"])
    r1 = la.required_system_lr(150.0, 50.0, floor_share=0.20, **kw)
    r2 = la.required_system_lr(110.0, 50.0, floor_share=0.20, **kw)
    assert 0.0 < r1 < r2 < 0.6
    assert la.required_system_lr(110.0, 100.0, floor_share=0.20, **kw) < r2
    assert np.isnan(la.required_system_lr(40.0, 50.0, floor_share=0.20, **kw))


def test_required_learning_rate_inverts_on_the_delivered_basis():
    kw = dict(root=ROOT, cfg=load_config(), price_index=PI, design=design(), variant=la.FINANCE_VARIANTS["wacc7_20y_tail"], floor_share=0.20)
    bus = la.required_system_lr(85.0, 50.0, **kw)
    grid = la.required_system_lr(85.0, 50.0, basis="delivered_grid", tail_price=TAIL, **kw)
    colo = la.required_system_lr(85.0, 50.0, basis="delivered_colo", tail_price=TAIL, **kw)
    assert bus < colo < grid


def test_spec_section_6_5_snapshot():
    """Reference snapshot of the learning-analysis prices (delivered grid / plant bus, wacc7_20y_tail, at the model's tail), to about 0.5 USD/MWh."""
    cases = {k: la.DEFAULT_CASES[k] for k in ("L0_component_base", "L3_noak_premium_learns", "L4_two_bucket_fleet", "L5_system_10pct",
                                              "L5_system_15pct")}
    s = la.prices_at_scale(ROOT, load_config(), PI, design(), cases, V7, tail_price=TAIL, gwe_points=(100.0,), reach_years=(2050, 2060))
    s = s.set_index(["case", "basis"])
    cols = ["price_foak", "price_at_100_gwe", "price_at_reach_2050", "limit_price_infinite_volume"]
    nan = float("nan")
    spec = {"L0_component_base": ((198.8, 175.5, 175.0, 130.4), (181.7, 158.4, 157.9, 113.3)),
            "L3_noak_premium_learns": ((198.8, 154.2, 153.3, 94.0), (181.7, 137.1, 136.2, 76.9)),
            "L4_two_bucket_fleet": ((198.8, 131.1, 129.8, nan), (181.7, 113.9, 112.7, nan)),
            "L5_system_10pct": ((198.8, 125.6, 124.4, 77.6), (181.7, 108.4, 107.3, 60.5)),
            "L5_system_15pct": ((198.8, 106.5, 105.4, 77.6), (181.7, 89.4, 88.3, 60.5))}
    for case, (grid, bus) in spec.items():
        assert s.loc[(case, "delivered_grid"), cols].to_numpy(dtype=float) == pytest.approx(grid, abs=0.5, nan_ok=True), case
        assert s.loc[(case, "plant_bus"), cols].to_numpy(dtype=float) == pytest.approx(bus, abs=0.5, nan_ok=True), case
    assert s.loc[("L0_component_base", "delivered_colo"), "price_foak"] - s.loc[("L0_component_base", "plant_bus"), "price_foak"] == pytest.approx(8.0, abs=0.5)
    assert s.reach_gwe_2050.iloc[0] == pytest.approx(118.0, abs=0.5) and s.reach_gwe_2060.iloc[0] == pytest.approx(233.0, abs=0.5)
    kw = dict(root=ROOT, cfg=load_config(), price_index=PI, design=design(), variant=V7["wacc7_20y_tail"], floor_share=0.20, tail_price=TAIL)
    rates = {(tp, b): la.required_system_lr(tp, 50.0, basis=b, **kw) for tp in (85.0, 100.0) for b in la.BASES}
    assert rates == pytest.approx({(85.0, "delivered_grid"): 0.30, (85.0, "delivered_colo"): 0.22, (85.0, "plant_bus"): 0.18,
                                   (100.0, "delivered_grid"): 0.19, (100.0, "delivered_colo"): 0.16, (100.0, "plant_bus"): 0.13}, abs=0.006)
    d = la.decomposition(ROOT, load_config(), PI)
    assert d[d.category == "contingency"].share.sum() == pytest.approx(0.182, abs=0.002)   # share of the contingency category


def test_reference_case_is_the_milp_default():
    base = load_config()["cost"]["learning"]
    assert {k: base[k] for k in la.REFERENCE_LEARNING} == la.REFERENCE_LEARNING == la.DEFAULT_CASES["L0_component_base"]
    assert all(set(ov) == set(la.REFERENCE_LEARNING) for ov in la.DEFAULT_CASES.values())   # every case fixes every varied key


@pytest.mark.parametrize("learning", [{"form": "system_lr"}, {"background_multiplier": 3.0}])
def test_run_analysis_rejects_run_level_learning_settings(learning, tmp_path):
    cfg = load_config(overrides={"cost": {"learning": learning}})
    with pytest.raises(ValueError, match=r"cost\.learning keys"):
        la.run_analysis(ROOT, cfg, tmp_path / "out", tail_price=TAIL)
    assert not (tmp_path / "out").exists()               # rejected before anything is written


def test_settings_outside_the_learning_block_apply():
    for overrides in (None, {"cost": {"tier": "low"}}, {"cost": {"learning": {"onsite_transfer": 1}}}, {"finance": {"tail_price_factor": 0.5}}):
        la.check_run_learning(load_config(overrides=overrides))
    price = lambda cfg: la.price_curves(ROOT, cfg, PI, design(), BASE, V7, plant_grid=[100], bases=BUS).price_usd_per_mwh.iloc[0]  # noqa: E731
    ref = price(load_config())
    assert price(load_config(overrides={"cost": {"tier": "low"}})) < ref - 20.0                # the tier scales every case
    assert price(load_config(overrides={"finance": {"spend_profile": "back"}})) < ref          # later spending costs less in PV
    assert price(load_config(overrides={"finance": {"wacc": 0.05}})) == ref                    # WACC comes from the variant


@pytest.mark.skipif(not (ROOT / load_config()["inputs"]["processed_dir"]).exists(), reason="needs the frozen inputs")
def test_model_tail_price_is_the_tail_the_tests_use():
    from smr_dc_learning.commercialization.inputs import load_inputs

    cfg = load_config()
    assert la.model_tail_price(cfg, load_inputs(ROOT, cfg)) == pytest.approx(TAIL, abs=0.05)


@pytest.mark.skipif(not (ROOT / load_config()["inputs"]["processed_dir"]).exists(), reason="needs the frozen inputs")
def test_reference_levels_default_to_the_model_wtp_at_arrival(tmp_path):
    """Without wtp_levels run_meta carries the model's p50/p90 at arrival (about 51 and 68)."""
    from smr_dc_learning.commercialization.inputs import load_inputs

    cfg = load_config()
    inputs = load_inputs(ROOT, cfg)
    levels = la.run_analysis(ROOT, cfg, tmp_path, tail_price=TAIL, inputs=inputs, cases=BASE)["meta"]["wtp_levels"]
    assert levels == la.wtp_reference_levels(ROOT, cfg, inputs) and list(levels) == list(la.WTP_QUANTILES)
    assert list(levels.values()) == pytest.approx([51.0, 68.0], abs=0.5)


@needs_git
def test_run_analysis_writes_tables_and_provenance(tmp_path):
    cfg = load_config()
    cases = {k: la.DEFAULT_CASES[k] for k in ("L0_component_base", "L4_two_bucket_fleet")}
    res = la.run_analysis(ROOT, cfg, tmp_path, wtp_levels={"DC p50": 60.0}, tail_price=TAIL, cases=cases)
    tables = ("decomposition", "price_curves", "prices_at_scale", "required_learning_rates", "component_audit",
              "effective_learning_rates", "learning_sensitivities", "ranked_sensitivities")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*(f"{name}.csv" for name in tables), "config.yaml", "run_meta.json"])
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["cost"]["learning"] == cfg["cost"]["learning"]
    meta = json.loads((tmp_path / "run_meta.json").read_text())
    assert meta["tail_price_usd_per_mwh"] == TAIL and meta["tail_source"] == "explicit" and meta["learning"] == cfg["cost"]["learning"]
    assert meta["wtp_levels"] == {"DC p50": 60.0}                                    # given levels replace the model's
    assert meta["git_commit"] and "git_dirty_paths" in meta and set(meta["input_hashes"]) >= {cfg["inputs"]["integrated_base"], *la.WORKBOOKS}
    assert res["price_curves"].cum_gwe.max() == pytest.approx(la.MAX_GWE, rel=0.01)
    req = res["requirements"]
    assert set(req.basis) == set(la.BASES)
    assert len(req) == len(la.BASES) * len(la.FINANCE_VARIANTS) * len(la.REQUIRED_PRICES) * len(la.REQUIRED_GWE)
    below = req[(req.basis == "delivered_grid") & (req.variant == "wacc7_20y_tail") & (req.target_price == 60.0)]
    assert np.isnan(below.required_lr).all() and (below.target_price < below.floor_price_usd_per_mwh).all()   # NaN because 60 < floor price
    lim = res["prices_at_scale"].set_index("case")
    assert lim.loc["L4_two_bucket_fleet"].limit_unit_cost_usd_per_kw.isna().all()
    assert (lim.loc["L0_component_base"].limit_unit_cost_usd_per_kw > 5000.0).all()


def test_component_audit_preserves_cost_weights_and_workbook_evidence():
    audit = la.component_audit(ROOT, load_config(), PI)
    assert len(audit) == 47 and (audit.c1 > 0).sum() == 46
    assert audit.foak_share.sum() == pytest.approx(1.)
    assert audit.foak_group_allocation_usd_per_kw.sum() == pytest.approx(10627.42008)
    assert audit.loc[audit.is_constant, 'foak_share'].sum() == pytest.approx(.5499153967)
    d = audit.set_index('name')
    assert d.loc['22.factory_manufacturing', 'master_row'] == 16
    assert 'RAND' in d.loc['22.factory_manufacturing', 'source_evidence anchors']
    assert d.loc['21.site_material', 'override_clock'] == 'site'
    assert d.loc['29.account', 'override_clock'] == 'none'
    assert d.loc['18.repeatable_preconstruction_services', 'child_row'] == 2
    assert d.loc['26.site_labor', 'source_kind'] == 'generic_code_prior'


def test_effective_learning_reports_marginal_plant_and_local_doubling():
    d = la.effective_learning_rates(ROOT, load_config(), PI, cases=BASE, gwe_points=(10., 50., 100.), doubling_plants=(1, 2))
    r = d[d.point == '100_gwe'].iloc[0]
    assert r.plant == 217 and r.actual_cumulative_gwe == pytest.approx(100.254)
    assert r.plant_cost_usd_per_kw == pytest.approx(8996.12854, abs=.001)
    assert r.forward_doubling_lr == pytest.approx(.01618, abs=.00001)
    assert r.average_since_foak_lr == pytest.approx(.02124, abs=.00001)
    assert r.infinite_volume_limit_usd_per_kw == pytest.approx(5844.18193, abs=.001)
    assert d.loc[d.point == 'plant_1', 'average_since_foak_lr'].isna().all()


def test_learning_sensitivities_rank_fixed_foak_net_effects_and_keep_structural_interactions():
    d = la.learning_sensitivities(ROOT, load_config(), PI)
    assert (d.foak_usd_per_kw - 10627.42008).abs().max() < .001
    high = d[(d.intervention_type == 'component_to_high') & (d.target_gwe == 100.)].sort_values('saving_usd_per_kw', ascending=False)
    assert high.component.head(4).tolist() == ['21.site_labor', '22.factory_manufacturing', '23.factory_manufacturing', '21.site_material']
    assert high.saving_usd_per_kw.iloc[0] == pytest.approx(267.9596, abs=.01)
    assert high.iloc[3].infinite_volume_limit_usd_per_kw < 5831.0
    structural = d[d.target_gwe == 100.].set_index('case')
    assert structural.loc['S_contingency_and_premium', 'plant_cost_usd_per_kw'] < structural.loc['S_contingency_indirect_and_premium', 'plant_cost_usd_per_kw']
    assert 'not additive' in structural.loc['S_contingency_indirect_and_premium', 'interpretation']
    assert all(json.loads(x).get('component_rates') for x in high.learning_overrides_json)


def test_component_audit_exposes_trust_deposit_correction_without_erasing_prior_evidence():
    d = la.component_audit(ROOT, load_config(), PI)
    corrected = d[d.gn == 54]
    assert len(corrected) == 5
    assert corrected.active_lr.eq(0.).all() and corrected.is_constant.all()
    assert corrected.clock.eq('none').all() and corrected.override_clock.eq('none').all()
    assert corrected.cost_boundary_corrected.all() and not d[d.gn != 54].cost_boundary_corrected.any()
    assert corrected.cost_boundary_source.str.contains('Backend!S47', regex=False).all()
    assert corrected.cost_boundary_reason.str.contains('trust', case=False).all()
    assert (corrected.lr_base > 0).sum() == 2
    assert (corrected['child_child LR centre'] > 0).sum() == 2
    assert corrected.foak_group_allocation_usd_per_kw.sum() == pytest.approx(18.9317119657)


def test_learning_sensitivities_exclude_decommissioning_trust_deposit_interventions():
    d = la.learning_sensitivities(ROOT, load_config(), PI, gwe_points=(100.,))
    components = d[d.intervention_type.str.startswith('component_')]
    assert not components.component.str.startswith('54.').any()
    assert len(components[components.intervention_type == 'component_to_high']) == 20
    assert len(components[components.intervention_type == 'component_plus_1pp']) == 15

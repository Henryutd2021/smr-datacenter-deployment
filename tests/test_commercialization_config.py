import pytest

from smr_dc_learning.commercialization import config as cc
from smr_dc_learning.commercialization.schema import (
    CONTRACT_COLUMNS,
    PLANT_COLUMNS,
    SEGMENT_COLUMNS,
    CriterionSpec,
)


def test_default_config_loads_with_expected_defaults():
    cfg = cc.load_config()
    assert cfg["lens"] == "platform"
    assert cfg["plant"]["min_fill"] == 0.2 and cfg["solver"]["l3_workers"] == 1 and cfg["solver"]["mip_gap"] == 1e-3
    assert cfg["cost"]["tier_multipliers"]["very_low"] == 0.6 and cfg["delivery"]["grid"]["noniso_pooling"] == "ba"
    assert cfg["plant"]["modules_per_plant"] == 6
    assert cfg["plant"]["module_mwe"] == 77.0
    assert cfg["cost"]["tier"] == "mid"
    assert cfg["inputs"]["processed_dir"] == "data/processed/integrated_grouped_2026-09-25d"
    assert cfg["horizon"]["base_year"] == 2030 and cfg["horizon"]["last_order_year"] == 2060


def test_parse_set_builds_nested_dict_with_yaml_values():
    assert cc.parse_set(["cost.tier=low", "wtp.window.lock_years=10", "demand.unannounced_share=0.5"]) == {
        "cost": {"tier": "low"}, "wtp": {"window": {"lock_years": 10}}, "demand": {"unannounced_share": 0.5}}


def test_parse_set_converts_year_keys():
    cfg = cc.load_config(overrides=cc.parse_set(["manufacturing.national_cap_mwe_per_yr.2050=20000"]))
    assert cfg["manufacturing"]["national_cap_mwe_per_yr"][2050] == 20000


def test_unknown_override_key_raises():
    with pytest.raises(KeyError, match=r"cost\.nope"):
        cc.load_config(overrides={"cost": {"nope": 1}})


def test_window_extension_and_slot_multiplier_default_to_no_change():
    cfg = cc.load_config()
    assert cfg["wtp"]["window"]["extend_years"] == 0 and cfg["siting"]["slot_multiplier"] == 1.0
    cfg = cc.load_config(overrides={"wtp": {"window": {"extend_years": 2}}, "siting": {"slot_multiplier": 100.0}})
    assert cfg["wtp"]["window"]["extend_years"] == 2 and cfg["siting"]["slot_multiplier"] == 100.0
    assert cc.load_config(overrides={"wtp": {"window": {"recontract": "open", "extend_years": 20}}})   # open: no next opening


def test_override_merges_deeply():
    cfg = cc.load_config(overrides={"wtp": {"window": {"lock_years": 5}}})
    assert cfg["wtp"]["window"]["lock_years"] == 5
    assert cfg["wtp"]["window"]["wait_years"] == 1


def test_invalid_lens_and_tier_rejected():
    with pytest.raises(ValueError, match="lens"):
        cc.load_config(overrides={"lens": "nonsense"})
    with pytest.raises(ValueError, match="tier"):
        cc.load_config(overrides={"cost": {"tier": "extreme"}})


def test_schema_columns_and_criterion():
    assert PLANT_COLUMNS[:4] == ["region", "mode", "year", "delivery_year"]
    assert "coef_pv_usd_per_mw" in CONTRACT_COLUMNS and "haircut" in CONTRACT_COLUMNS
    assert SEGMENT_COLUMNS[0] == "segment_id"
    c = CriterionSpec(line_modules_per_year=12, consecutive_years=5, sunset_year=2035)
    assert c.sunset_year == 2035


@pytest.mark.parametrize("overrides,match", [
    ({"demand": {"reference_price_basis": "lmp"}}, "reference_price_basis"),
    ({"demand": {"unknown_ba": "assign_state_majority"}}, "unknown_ba"),
    ({"delivery": {"grid": {"noniso_pooling": "state"}}}, "noniso_pooling"),
    ({"demand": {"reference_price_basis": "retail", "capacity_value_mode": "uniform"}}, "capacity_value_mode"),
    ({"demand": {"reference_price_basis": "as_built"}, "delivery": {"colo": {"bypass_value_usd_per_mwh": 20.0}}}, "bypass_value"),
    ({"demand": {"reference_price_basis": "retail"}, "delivery": {"colo": {"bypass_value_usd_per_mwh": 20.0}}}, "bypass_value"),
    ({"cost": {"learning": {"form": "two_bucket", "factory_lr_multiplier": 0.5}}}, "factory_lr_multiplier"),
    ({"cost": {"learning": {"form": "system_lr", "onsite_lr_multiplier": 2.0}}}, "onsite_lr_multiplier"),
    ({"cost": {"learning": {"form": "two_bucket", "case": "high"}}}, "case"),
    ({"cost": {"learning": {"form": "two_bucket", "noak_premium_learning_rate": 0.095}}}, "noak_premium_learning_rate"),
    ({"cost": {"learning": {"form": "system_lr", "contingency_follows_learning": True}}}, "contingency_follows_learning"),
    ({"cost": {"learning": {"form": "system_lr", "onsite_transfer": 0.0}}}, "onsite_transfer"),
    ({"cost": {"learning": {"form": "system_lr", "onsite_index_cap": 4}}}, "onsite_index_cap"),
    ({"delivery": {"grid": {"noniso_pooling": "macro"}}, "demand": {"unknown_ba": "exclude"}}, "unknown_ba"),
    ({"plant": {"min_fill": 1.0}}, "min_fill"),
    ({"plant": {"min_fill": -0.1}}, "min_fill"),
    ({"solver": {"l3_workers": 0}}, "l3_workers"),
    ({"delivery": {"colo": {"pooling": "state"}}}, "pooling"),
    ({"market": {"entry_rule": "average"}}, "entry_rule"),
    ({"wtp": {"window": {"recontract": "rolling"}}}, "recontract"),
    ({"wtp": {"window": {"wait_years": 0, "lock_years": 0}}}, "recontract"),
    ({"wtp": {"window": {"extend_years": -1}}}, "extend_years"),
    ({"wtp": {"window": {"extend_years": 15}}}, "extend_years"),                 # x >= L would reach the next opening
    ({"siting": {"slot_multiplier": 0.0}}, "slot_multiplier"),
    ({"cost": {"learning": {"breakpoints": {"max_relative_error": 0.0}}}}, "max_relative_error"),
    ({"cost": {"learning": {"breakpoints": {"max_increment_error": 0.0}}}}, "max_increment_error"),
    ({"demand": {"colocation_share_multiplier": 2.0}}, "colocation_share_multiplier"),
    ({"delivery": {"colo": {"bypass_value_usd_per_mwh": -5.0}}}, "bypass_value_usd_per_mwh"),
    ({"demand": {"capacity_value_mode": "pjm"}}, "capacity_value_mode"),
    ({"cost": {"learning": {"system_lr": {"floor_share": 1.2}}}}, "floor_share"),
    ({"cost": {"learning": {"background_multiplier": -1.0}}}, "background_multiplier"),
    ({"lens": "public_min_support", "policy": {"case": "P1_no_support"}, "public_support": {"sunset_year": 2058}}, "sunset_year"),
])
def test_validation_rejects_bad_values(overrides, match):
    with pytest.raises(ValueError, match=match):
        cc.load_config(overrides=overrides)


@pytest.mark.parametrize("case", ["P0_48e", "P6_loan_guarantee", "P7_grant_pool", "nope"])
def test_public_min_support_rejects_project_support_before_any_input_is_read(case, monkeypatch):
    from smr_dc_learning.commercialization import ROOT, assemble
    over = {"lens": "public_min_support", "policy": {"case": case}}
    with pytest.raises(ValueError, match=r"project-specific support, one of \['P1_no_support', 'P4_carbon190', 'P5_clean_firm_premium'\]"):
        cc.load_config(overrides=over)
    monkeypatch.setattr(assemble, "load_inputs", lambda *a, **k: pytest.fail("inputs read before the policy check"))
    with pytest.raises(ValueError, match="project-specific support"):        # build checks it too, before reading inputs
        assemble.build(ROOT, cc.deep_merge(cc.load_config(), over))
    for ok in ("P1_no_support", "P4_carbon190", "P5_clean_firm_premium"):
        assert cc.load_config(overrides=dict(over, policy={"case": ok}))["policy"]["case"] == ok


def test_type_changes_are_rejected_and_open_maps_accept_new_keys():
    with pytest.raises(TypeError, match="mapping"):
        cc.load_config(overrides={"wtp": {"cfe": 5}})
    with pytest.raises(TypeError, match="not a mapping"):
        cc.load_config(overrides={"cost": {"learning": {"onsite_index_cap": {"x": 4}}}})
    cfg = cc.load_config(overrides={"manufacturing": {"national_cap_mwe_per_yr": {2045: 9000}}, "cost": {"tier_multipliers": {"vanatta": 0.6}}})
    assert cfg["manufacturing"]["national_cap_mwe_per_yr"][2045] == 9000 and cfg["cost"]["tier_multipliers"]["vanatta"] == 0.6


def test_validation_accepts_the_allowed_combinations():
    cc.load_config(overrides={"delivery": {"colo": {"bypass_value_usd_per_mwh": 20.0}}})              # wholesale-equivalent basis
    cc.load_config(overrides={"demand": {"reference_price_basis": "as_built", "capacity_value_mode": "uniform"}})
    cc.load_config(overrides={"cost": {"learning": {"form": "component", "factory_lr_multiplier": 0.5, "onsite_lr_multiplier": 2.0}}})
    cc.load_config(overrides={"cost": {"learning": {"form": "system_lr"}}, "plant": {"min_fill": 0.0}})
    cc.load_config(overrides={"cost": {"learning": {"form": "two_bucket", "onsite_index_cap": 4, "onsite_transfer": 0.0}}})


@pytest.mark.parametrize("key,value", [
    ("plant.modules_per_plant", 6.9), ("plant.modules_per_plant", True),
    ("plant.module_mwe", 0), ("plant.availability", 1.4), ("plant.availability", 0),
    ("plant.economic_life_years", -1), ("plant.construction_years", 0),
    ("plant.construction_delay_years", -1), ("finance.contract_years", 0),
    ("finance.wacc", -0.5), ("finance.wacc", float("nan")),
    ("delivery.grid.haircut", 1.2), ("delivery.colo.haircut", 0),
    ("criterion.consecutive_years", 0), ("criterion.line_modules_per_year", 0),
    ("criterion.consecutive_years", 2.5), ("horizon.last_order_year", 2060.5),
    ("manufacturing.modules_per_year_first", -1), ("manufacturing.growth", -0.1),
    ("manufacturing.national_cap_mwe_per_yr.2045", -1),
    ("solver.threads", -1), ("solver.time_limit_s", 0), ("solver.mip_gap", 1.1),
    ("wtp.window.lock_years", True), ("cost.tier_multipliers.mid", float("inf")),
    ("finance.wacc", "inf"), ("solver.time_limit_s", "inf"),
    ("siting.earliest_order_year_shift", 1.9), ("demand.arrival_first_year", 2027.9),
    ("public_support.sunset_year", 2035.9), ("wtp.cfe.available_year", 2034.5),
])
def test_physical_counts_years_and_finite_values_are_validated(key, value):
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        cc.load_config(overrides=cc.nested(key, value))


def test_zero_interest_and_zero_manufacturing_growth_are_valid():
    cc.load_config(overrides={"finance": {"wacc": 0.0}, "manufacturing": {"growth": 0.0}})

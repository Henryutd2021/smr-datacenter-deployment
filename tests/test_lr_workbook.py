"""Loader tests for the component learning-rate workbook (integrated v1.0)."""
from pathlib import Path

import pytest

from smr_dc_learning.learning import lr_workbook as lrw

WB = Path(__file__).resolve().parents[1] / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx"


@pytest.fixture(scope="module")
def master():
    return lrw.load_master_table(WB)


def test_master_table_has_55_targets_with_expected_tier_counts(master):
    assert len(master) == 55
    assert master["tier"].value_counts().to_dict() == {"A": 19, "B": 10, "C": 11, "D": 15}
    assert set(master.columns) >= {"target_id", "gn", "account", "channel", "tier", "lr_low", "lr_base", "lr_high",
                                   "sampling_enabled", "experience_basis", "condition_gate", "non_learning_model"}


def test_master_table_values_are_fractions_not_percent(master):
    row = master.set_index("target_id").loc["22.factory_manufacturing"]
    assert (row.lr_low, row.lr_base, row.lr_high) == pytest.approx((0.03, 0.07, 0.14))
    assert row.gn == 22 and row.tier == "A" and bool(row.sampling_enabled) is True


def test_formal_priors_has_19_rows_with_min_mode_max():
    priors = lrw.load_formal_priors(WB)
    assert len(priors) == 19
    row = priors.set_index("target_id").loc["25.advanced_fuel_manufacturing"]
    assert (row.lr_min, row.lr_mode, row.lr_max) == pytest.approx((0.05, 0.12, 0.20))


def test_child_weights_sum_to_one_per_parent():
    cw = lrw.load_child_weights(WB)
    sums = cw.groupby("parent_id")["weight"].sum()
    assert len(sums) == 11
    assert all(abs(s - 1.0) < 1e-9 for s in sums)


def test_leaf_learning_rates_never_lists_a_parent_beside_its_children():
    leaf = lrw.leaf_learning_rates(WB)
    ids = set(leaf["target_id"])
    assert "22.composite" not in ids and "21.composite" not in ids and "33.account" not in ids
    assert {"22.factory_manufacturing", "22.site_labor", "22.site_material"} <= ids
    per_gn = leaf.groupby("gn")["weight"].sum()
    assert all(abs(s - 1.0) < 1e-9 for s in per_gn), per_gn[abs(per_gn - 1) > 1e-9]


def test_leaf_learning_rates_assigns_experience_clocks():
    leaf = lrw.leaf_learning_rates(WB).set_index("target_id")
    assert leaf.loc["22.factory_manufacturing", "clock"] == "factory"
    assert leaf.loc["22.site_labor", "clock"] == "site"
    assert leaf.loc["22.site_material", "clock"] == "none"
    assert leaf.loc["11.account", "clock"] == "none" and leaf.loc["11.account", "lr_base"] == 0.0
    assert leaf.loc["26.account", "clock"] == "factory" and leaf.loc["26.account", "weight"] == 1.0
    assert leaf.loc["33.commissioning_cost", "clock"] == "site"
    assert leaf.loc["33.commissioning_cost", "lr_base"] == pytest.approx(0.03)


def test_leaf_learning_rates_uses_zero_for_gated_tier_b_by_default():
    leaf = lrw.leaf_learning_rates(WB).set_index("target_id")
    assert leaf.loc["13.account", "lr_base"] == 0.0
    gated = lrw.leaf_learning_rates(WB, use_conditional=True).set_index("target_id")
    assert gated.loc["13.account", "lr_base"] == pytest.approx(0.03)

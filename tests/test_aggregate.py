"""Tests for the component-to-system cost/learning aggregation (Harrison Eq. 5b applied to GN-COA accounts)."""
from pathlib import Path

import numpy as np
import pytest

from smr_dc_learning.learning import aggregate as agg
from smr_dc_learning.learning import inl_workbook as inl

ROOT = Path(__file__).resolve().parents[1]
LR_WB = ROOT / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx"
INL_WB = ROOT / "data/inputs/components/INL-RPT-24-77048-R1.xlsx"


@pytest.fixture(scope="module")
def smbwr_block():
    d = inl.list_designs(INL_WB)
    return int(d[(d.reactor_name == "SMBWR") & (d.deployment == "FOAK")].block_id.iloc[0])


@pytest.fixture(scope="module")
def cs(smbwr_block):
    return agg.build_component_set(lr_workbook=LR_WB, inl_workbook=INL_WB, block_id=smbwr_block, design="bwr300")


def test_component_costs_sum_to_account_total(cs):
    assert cs.total_c1() == pytest.approx(5050.42, abs=0.1)
    assert all(c.c1 >= 0 for c in cs.components)


def test_direct_accounts_use_design_specific_channel_split(cs):
    comp = cs.get("22.factory_manufacturing")
    fr = inl.channel_fractions(INL_WB, cs.block_id).set_index("gn").loc[22]
    assert comp.c1 == pytest.approx(556.260384 * fr.factory, rel=1e-6)
    assert comp.k == pytest.approx(0.93) and comp.clock == "factory"


def test_non_learning_accounts_have_unit_progress_ratio(cs):
    for name in ("11.account", "19.account", "29.account", "22.site_material"):
        assert cs.get(name).k == 1.0 and cs.get(name).clock == "none"


def test_bucket_costs_partition_total_and_learn(cs):
    assert cs.factory_cost(1) + cs.onsite_cost(1) == pytest.approx(cs.total_c1())
    assert cs.factory_cost(2) < cs.factory_cost(1)
    assert cs.onsite_cost(2) < cs.onsite_cost(1)
    # factory bucket learns with cumulative national units N, onsite with same-site module index m
    n = np.array([1, 2, 4, 8])
    assert np.all(np.diff(cs.factory_cost(n)) < 0)


def test_effective_learning_rates_are_in_the_range_of_the_priors(cs):
    eff = cs.effective_learning_rates(n_max=64)
    assert 0.02 < eff["factory"] < 0.10
    assert 0.0 < eff["onsite"] < 0.05
    assert 0.0 < eff["system"] < eff["factory"]


def test_factory_share_calibration_to_vanatta_eq7(smbwr_block):
    cal = agg.build_component_set(lr_workbook=LR_WB, inl_workbook=INL_WB, block_id=smbwr_block, design="bwr300",
                                  calibrate_factory_share_mwe=290.0)
    target = agg.vanatta_factory_share(290.0)
    assert target == pytest.approx(0.9082 * 290.0 ** -0.288)
    assert cal.factory_share() == pytest.approx(target, abs=1e-3)
    assert cal.total_c1() == pytest.approx(5050.42, abs=0.1)


def test_sampled_component_set_stays_within_prior_bounds(cs):
    rng = np.random.default_rng(1)
    s = cs.sample(rng)
    for c, c0 in zip(s.components, cs.components):
        assert c0.lr_low - 1e-12 <= 1 - c.k <= c0.lr_high + 1e-12
        assert c.c1 == c0.c1

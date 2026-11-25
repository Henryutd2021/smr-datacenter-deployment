from types import SimpleNamespace

import pandas as pd
import pytest

from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.wtp import wtp_table

SEG = pd.DataFrame([dict(segment_id="a", region="PJM", buyer_class="clean_buyer", price_bin=60.0, arrival_year=2035, kind="announced",
                         volume_mw=1.0, wholesale_usd_per_mwh=45.0, price_level_usd_per_mwh=60.0),
                    dict(segment_id="b", region="PJM", buyer_class="other", price_bin=60.0, arrival_year=2035, kind="existing",
                         volume_mw=1.0, wholesale_usd_per_mwh=45.0, price_level_usd_per_mwh=60.0)])
PRICES = pd.DataFrame([dict(segment_id=s, year=y, price_usd_per_mwh=p) for s in "ab"
                       for y, p in ((2030, 60.0), (2031, 60.0), (2035, 66.0))])
C190 = 190.0 * 125.428 / 105.377


def table(carbon=0.0, premium=0.0, seg=SEG, **wtp):
    cfg = load_config(overrides={"wtp": wtp} if wtp else None)
    pol = SimpleNamespace(carbon_usd_per_t=carbon, mandated_premium_usd_per_mwh=premium)
    return wtp_table(seg, PRICES, cfg, pol).set_index(["segment_id", "year"])


def test_no_policy_reference_is_grid():
    t = table(speed_value_usd_per_mwh=20.0)
    assert t.loc[("a", 2035), "p_ref"] == pytest.approx(66.0)                # the grid price: no carbon price
    assert t.loc[("a", 2035), "wtp_full"] == pytest.approx(81.0)             # clean value 15 < CFE premium 25: not capped
    assert t.loc[("a", 2035), "wtp_green"] == pytest.approx(101.0)
    assert t.loc[("b", 2035), "wtp_full"] == pytest.approx(66.0)
    assert t.loc[("b", 2035), "wtp_green"] == pytest.approx(66.0)        # existing load has no speed value
    assert t.loc[("a", 2030), "tail_price"] == pytest.approx(0.8 * 45.0)
    assert t.loc[("a", 2035), "tail_price"] == pytest.approx(0.8 * 45.0 * 66.0 / 60.0)   # wholesale follows the price trend


def test_trend_is_relative_to_the_price_level():
    t = table(seg=SEG.assign(price_level_usd_per_mwh=64.0))              # the path sits below its level in 2030 (index < 1)
    assert t.loc[("a", 2030), "tail_price"] == pytest.approx(0.8 * 45.0 * 60.0 / 64.0)


def test_carbon_price_is_capped_by_the_clean_substitute():
    t = table(carbon=C190)
    assert t.loc[("a", 2035), "p_ref"] == pytest.approx(66.0 + 25.0 + 0.05 * C190)   # the substitute is the cheaper reference
    assert t.loc[("a", 2035), "wtp_full"] == pytest.approx(66.0 + 25.0 + 0.05 * C190)
    assert t.loc[("b", 2035), "wtp_full"] == pytest.approx(66.0 + 25.0 + 0.05 * C190)
    assert t.loc[("a", 2031), "wtp_full"] == pytest.approx(60.0 + 0.35 * C190 + 15.0)   # substitute not yet available
    assert t.loc[("a", 2031), "tail_price"] == pytest.approx(0.8 * (45.0 + 0.35 * C190))
    # the seller side carries the same capped policy uplift as the buyer's reference
    assert t.loc[("a", 2035), "tail_price"] == pytest.approx(0.8 * (45.0 * 66.0 / 60.0 + 25.0 + 0.05 * C190))


def test_without_substitute_carbon_passes_through_and_premium_adds():
    t = table(carbon=C190, premium=40.0, cfe={"enabled": False})
    assert t.loc[("a", 2035), "wtp_full"] == pytest.approx(66.0 + 0.35 * C190 + 15.0 + 40.0)
    assert t.loc[("a", 2035), "p_ref"] == pytest.approx(66.0 + 0.35 * C190)
    assert t.loc[("a", 2035), "tail_price"] == pytest.approx(0.8 * (45.0 * 66.0 / 60.0 + 0.35 * C190))   # full pass-through


@pytest.mark.parametrize("cfe_premium", [10.0, 25.0])
def test_clean_value_is_capped_by_the_substitute_without_carbon(cfe_premium):
    t = table(clean_value_usd_per_mwh={"clean_buyer": 50.0}, speed_value_usd_per_mwh=20.0, cfe={"premium_usd_per_mwh": cfe_premium})
    assert t.loc[("a", 2035), "wtp_full"] == pytest.approx(66.0 + cfe_premium)        # buys the 24/7 CFE product instead
    assert t.loc[("a", 2035), "wtp_green"] == pytest.approx(66.0 + cfe_premium + 20.0)
    assert t.loc[("a", 2035), "p_ref"] == pytest.approx(66.0)
    assert t.loc[("a", 2031), "wtp_full"] == pytest.approx(60.0 + 50.0)               # substitute not yet available
    assert t.loc[("b", 2035), "wtp_full"] == pytest.approx(66.0)
    t = table(clean_value_usd_per_mwh={"clean_buyer": 50.0}, cfe={"premium_usd_per_mwh": cfe_premium, "enabled": False})
    assert t.loc[("a", 2035), "wtp_full"] == pytest.approx(66.0 + 50.0)               # no substitute: the full clean value


def test_uplift_and_mandated_premium_stay_out_of_the_tail():
    base = table()
    t = table(premium=5.0, uplift_usd_per_mwh=7.0)
    assert t.loc[("a", 2035), "wtp_full"] == pytest.approx(66.0 + 15.0 + 5.0 + 7.0)
    assert t.loc[("b", 2035), "wtp_green"] == pytest.approx(66.0 + 5.0 + 7.0)
    assert (t.tail_price == base.tail_price).all() and (t.p_ref == base.p_ref).all()

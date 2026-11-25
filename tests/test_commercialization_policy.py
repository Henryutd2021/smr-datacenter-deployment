import pytest

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.inputs import price_index
from smr_dc_learning.commercialization.policy import load_policy

YEARS = list(range(2030, 2061))


def effects(case):
    cfg = load_config(overrides={"policy": {"case": case}})
    return load_policy(ROOT, cfg, price_index(ROOT, cfg), YEARS)


def test_p0_itc_schedule_and_sunset():
    p = effects("P0_48e")
    assert p.itc[2033] == pytest.approx(0.30) and p.itc[2034] == pytest.approx(0.225) and p.itc[2035] == pytest.approx(0.15)
    assert p.itc[2036] == 0.0
    assert p.sunset_year == 2035 and p.supported[2035] and not p.supported[2036]
    assert p.wacc[2031] == pytest.approx(0.07)


def test_p1_has_no_project_support():
    p = effects("P1_no_support")
    assert p.sunset_year is None and not any(p.supported.values())


def test_p4_carbon_is_deflated_to_2024_dollars():
    p = effects("P4_carbon190")
    assert p.carbon_usd_per_t == pytest.approx(190.0 * 125.428 / 105.377, rel=1e-9)
    assert p.sunset_year is None


def test_p3_ptc_window_and_dollars():
    p = effects("P3_ptc")
    assert p.ptc_usd_per_mwh == pytest.approx(31.0 * 125.428 / 133.910, rel=1e-9)
    assert p.ptc_eligible(2035) and not p.ptc_eligible(2036)
    assert p.sunset_year == 2035


def test_p6_loan_guarantee_lowers_wacc_until_sunset():
    p = effects("P6_loan_guarantee")
    assert p.wacc[2033] == pytest.approx(0.05) and p.wacc[2040] == pytest.approx(0.07)


@pytest.mark.parametrize("case", ["P7_grant_pool", "P8_state_gate_delay"])
def test_unmodelled_instruments_fail_fast(case):
    with pytest.raises(NotImplementedError, match=case):
        effects(case)


def test_p3_ptc_phases_down_with_the_construction_start_year():
    """45Y(d): 100 / 75 / 50 % of the credit for construction starts in 2033 / 2034 / 2035, as for 48E (ledger PO-P008)."""
    from smr_dc_learning.commercialization.economics import ptc_function
    p = effects("P3_ptc")
    full = p.ptc_usd_per_mwh
    assert ptc_function(p, 2033, 2038)(2038) == pytest.approx(full)
    assert ptc_function(p, 2034, 2039)(2039) == pytest.approx(0.75 * full)
    assert ptc_function(p, 2035, 2040)(2040) == pytest.approx(0.50 * full)
    assert ptc_function(p, 2036, 2041)(2041) == 0.0


def test_p3_phase_down_reaches_the_shared_policy_case():
    from smr_dc_learning.integrated.policy import load_policy_cases
    case = load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")["P3_ptc"]
    full = case.ptc_usd_per_mwh
    assert case.ptc_rate(2034, cod_year=2039, operating_year=2040) == pytest.approx(0.75 * full)
    assert case.ptc_rate(2035, cod_year=2040, operating_year=2040) == pytest.approx(0.50 * full)
    assert case.ptc_rate(2032, cod_year=2037, operating_year=2046) == pytest.approx(full)

"""Tests for the learning-curve mathematics (Harrison 2014, ORNL/TM-2014/28).

Worked examples in the report are used as oracles:
  Eq. 4   y_n = y_1 * n^{log_b k}
  Eq. 5b  C_n = sum_m c_{m,1} n^{log_b k_m}
  Eq. 6   C_n ~ C_1 n^{log_2 K}  (K fitted)
  Eq. 8   n_NOAK > ceil(|log_b k| / u)
  Eq. 9   sigma_{y_n}^2 = (y_1 log_b n k^{log_b n - 1})^2 sigma_k^2
  Eq. 10  system variance = sum over components of Eq. 9 terms
"""
import math

import numpy as np
import pytest

from smr_dc_learning.learning import curves


def test_unit_cost_doubling_halves_by_progress_ratio():
    # k = 0.9, b = 2: cost of unit 2 is 0.9 * y1, unit 4 is 0.81 * y1
    assert curves.unit_cost(2, y1=100.0, k=0.9) == pytest.approx(90.0)
    assert curves.unit_cost(4, y1=100.0, k=0.9) == pytest.approx(81.0)


def test_unit_cost_thirtieth_unit_matches_harrison_example():
    # Harrison Sec. 4: k=0.90, 30th unit ~ 0.5963 of initial cost
    assert curves.unit_cost(30, y1=1.0, k=0.9) == pytest.approx(0.5963, abs=5e-4)


def test_unit_cost_first_unit_is_y1_and_vectorised():
    n = np.array([1, 2, 4, 8])
    out = curves.unit_cost(n, y1=1.0, k=0.8)
    assert out.tolist() == pytest.approx([1.0, 0.8, 0.64, 0.512])


def test_learning_rate_conversions_round_trip():
    assert curves.progress_ratio(0.07) == pytest.approx(0.93)
    assert curves.learning_exponent(0.07) == pytest.approx(math.log2(0.93))
    assert curves.learning_rate_from_ratio(0.93) == pytest.approx(0.07)
    assert curves.learning_exponent(0.0) == 0.0


def test_system_cost_sums_component_curves():
    comps = [curves.Component("a", c1=0.5, k=0.9), curves.Component("b", c1=0.5, k=0.7)]
    expect = 0.5 * 8 ** math.log2(0.9) + 0.5 * 8 ** math.log2(0.7)
    assert curves.system_cost(8, comps) == pytest.approx(expect)
    assert curves.system_cost(1, comps) == pytest.approx(1.0)


def test_effective_multiplier_equal_initial_costs_matches_harrison_fig5():
    # Four components, equal c1, k = 0.9, 0.8, 0.7, 0.6 -> K ~ 0.79 (C_n = 0.9383 n^-0.344)
    comps = [curves.Component(str(k), c1=0.25, k=k) for k in (0.9, 0.8, 0.7, 0.6)]
    K, prefactor = curves.effective_multiplier(comps, n_max=30)
    assert K == pytest.approx(0.79, abs=0.01)
    assert prefactor == pytest.approx(0.9383, abs=0.01)


def test_effective_multiplier_unequal_initial_costs_matches_harrison_table1():
    # Table 1: fractions 0.1/0.2/0.3/0.4 with k 0.9/0.8/0.7/0.6 -> K ~ 0.74
    comps = [
        curves.Component("k0.9", c1=0.1, k=0.9),
        curves.Component("k0.8", c1=0.2, k=0.8),
        curves.Component("k0.7", c1=0.3, k=0.7),
        curves.Component("k0.6", c1=0.4, k=0.6),
    ]
    K, _ = curves.effective_multiplier(comps, n_max=30)
    assert K == pytest.approx(0.74, abs=0.01)


def test_component_cost_fractions_shift_toward_slow_learners():
    comps = [curves.Component("slow", c1=0.5, k=0.9), curves.Component("fast", c1=0.5, k=0.6)]
    frac = curves.component_fractions(30, comps)
    assert frac["slow"] > 0.8 and frac["fast"] < 0.2
    assert sum(frac.values()) == pytest.approx(1.0)


def test_noak_threshold_matches_harrison_eq8_examples():
    assert curves.noak_threshold(k=0.9, u=0.01) == 16
    assert curves.noak_threshold(k=0.9, u=0.001) == 153
    assert curves.noak_threshold(k=0.6, u=0.01) == 74
    assert curves.noak_threshold(k=0.6, u=0.001) == 737


def test_unit_cost_sigma_peaks_at_n7_for_k07_sigma01():
    # Harrison Fig. 9: single component, sigma_k = 0.1, k = 0.7 -> max absolute sigma at n = 7
    n = np.arange(1, 31)
    sig = curves.unit_cost_sigma(n, y1=1.0, k=0.7, sigma_k=0.1)
    assert int(n[np.argmax(sig)]) == 7
    assert sig[0] == pytest.approx(0.0)  # log_b 1 = 0 -> no uncertainty at the prototype


def test_system_cost_sigma_peaks_at_n5_for_two_component_example():
    # Harrison Fig. 12: c1 = 0.5 each, k = 0.7 and 0.6, sigma_k = 0.1 -> system max at n = 5
    comps = [
        curves.Component("k0.7", c1=0.5, k=0.7, sigma_k=0.1),
        curves.Component("k0.6", c1=0.5, k=0.6, sigma_k=0.1),
    ]
    n = np.arange(1, 31)
    sig = curves.system_cost_sigma(n, comps)
    assert int(n[np.argmax(sig)]) == 5


def test_pert_samples_have_expected_mean_and_bounds():
    rng = np.random.default_rng(0)
    x = curves.pert_sample(0.03, 0.07, 0.14, size=20000, rng=rng)
    assert x.min() >= 0.03 and x.max() <= 0.14
    assert x.mean() == pytest.approx((0.03 + 4 * 0.07 + 0.14) / 6, abs=0.002)


def test_pert_degenerate_when_min_equals_max():
    rng = np.random.default_rng(0)
    x = curves.pert_sample(0.0, 0.0, 0.0, size=5, rng=rng)
    assert x.tolist() == [0.0] * 5

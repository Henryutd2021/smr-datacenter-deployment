"""Learning-curve mathematics after Harrison (2014), ORNL/TM-2014/28.

Notation (report equation numbers in brackets):

* progress ratio ``k`` = 1 - LR, learning exponent ``d = log_b k`` (b = 2 for doubling)
* [4]  unit cost  ``y_n = y_1 * n ** log_b(k)``
* [5b] system cost ``C_n = sum_m c_{m,1} * n ** log_{b_m}(k_m)``
* [6]  effective system multiplier ``K`` from a power-law fit ``C_n ~ A * n ** log_2(K)``
* [8]  NOAK threshold ``n > ceil(|log_b k| / u)``
* [9]  unit-cost uncertainty from uncertainty in ``k``
* [10] system-cost uncertainty assuming independent component learning curves

All functions accept scalars or numpy arrays for ``n``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Component",
    "component_fractions",
    "effective_multiplier",
    "learning_exponent",
    "learning_rate_from_ratio",
    "noak_threshold",
    "pert_sample",
    "progress_ratio",
    "system_cost",
    "system_cost_sigma",
    "unit_cost",
    "unit_cost_sigma",
]


def progress_ratio(learning_rate: float) -> float:
    """Progress ratio k = 1 - LR (LR = 0.07 -> k = 0.93)."""
    return 1.0 - learning_rate


def learning_rate_from_ratio(k: float) -> float:
    """LR = 1 - k."""
    return 1.0 - k


def learning_exponent(learning_rate: float, b: float = 2.0) -> float:
    """Exponent d = log_b(1 - LR); 0 when there is no learning."""
    k = progress_ratio(learning_rate)
    if k == 1.0:
        return 0.0
    return math.log(k) / math.log(b)


def _log_b(x, b: float):
    return np.log(x) / math.log(b)


def unit_cost(n, y1: float, k: float, b: float = 2.0):
    """[4] Cost of the n-th unit given first-unit cost y1 and progress ratio k."""
    n_arr = np.asarray(n, dtype=float)
    out = y1 * n_arr ** _log_b(k, b)
    return float(out) if out.ndim == 0 else out


@dataclass(frozen=True)
class Component:
    """One learning component: first-unit cost c1, progress ratio k, log base b, sigma of k."""

    name: str
    c1: float
    k: float
    b: float = 2.0
    sigma_k: float = 0.0

    def cost(self, n):
        return unit_cost(n, self.c1, self.k, self.b)


def system_cost(n, components: list[Component]):
    """[5b] System cost as the sum of independently learning component costs."""
    total = sum(c.cost(n) for c in components)
    return float(total) if np.ndim(total) == 0 else total


def component_fractions(n, components: list[Component]) -> dict[str, float]:
    """Share of the n-th system cost carried by each component (Harrison Figs. 6 and 8)."""
    total = system_cost(n, components)
    return {c.name: float(c.cost(n)) / total for c in components}


def effective_multiplier(components: list[Component], n_max: int, b: float = 2.0) -> tuple[float, float]:
    """[6] Fit C_n ~ A * n**d over n = 1..n_max in log-log space; return (K = b**d, A)."""
    n = np.arange(1, n_max + 1, dtype=float)
    cost = system_cost(n, components)
    slope, intercept = np.polyfit(np.log(n), np.log(cost), 1)
    return float(b**slope), float(math.exp(intercept))


def noak_threshold(k: float, u: float, b: float = 2.0) -> int:
    """[8] Number of units after which the per-unit change is below the cut-off fraction u."""
    return math.ceil(abs(math.log(k) / math.log(b)) / u)


def unit_cost_sigma(n, y1: float, k: float, sigma_k: float, b: float = 2.0):
    """[9] Standard deviation of y_n induced by sigma_k (first-order propagation)."""
    n_arr = np.asarray(n, dtype=float)
    ln = _log_b(n_arr, b)
    out = np.abs(y1 * ln * k ** (ln - 1.0) * sigma_k)
    return float(out) if out.ndim == 0 else out


def system_cost_sigma(n, components: list[Component]):
    """[10] Standard deviation of C_n assuming independent component learning curves."""
    var = sum(unit_cost_sigma(n, c.c1, c.k, c.sigma_k, c.b) ** 2 for c in components)
    out = np.sqrt(var)
    return float(out) if np.ndim(out) == 0 else out


def pert_sample(low: float, mode: float, high: float, size: int, rng: np.random.Generator, lamb: float = 4.0):
    """Draw from a (modified) PERT distribution on [low, high] with the given mode.

    Mean = (low + lamb*mode + high) / (lamb + 2). Degenerates to a constant when high == low.
    """
    if high <= low:
        return np.full(size, float(low))
    alpha = 1.0 + lamb * (mode - low) / (high - low)
    beta = 1.0 + lamb * (high - mode) / (high - low)
    return low + (high - low) * rng.beta(alpha, beta, size=size)

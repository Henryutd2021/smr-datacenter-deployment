"""Overnight capital cost per module and the platform's cumulative learning cost.

Experience counts industry modules on the order clock. Factory items learn per module; onsite items learn per
plant (whole-reactor rates) with fleet-wide transfer phi. Each learning group is calibrated so that the first
plant's average cost equals the anchor. Money: 2024 USD per kWe.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from smr_dc_learning.integrated import learning_state as ls

CONTINGENCY_ACCOUNTS = (19, 29, 49, 59)
INDIRECT_ACCOUNTS = (31, 32, 35, 36)
DECOMMISSIONING_ACCOUNT = 54
DECOMMISSIONING_BOUNDARY_REASON = (
    "GN54 is the first decommissioning trust payment, not physical dismantling work. "
    "Retain its cost and original priors, but disable component and premium learning."
)
BASIS_YEAR = 2024
NOAK_SCALE_FACTOR = 1.7814   # FOAK anchor / INL MMNC NOAK 6x77 total = 10,000 / 5,613.55 (2022 USD), rounded
EXACT_PLANTS = 20            # breakpoints: one per plant up to this many plants, then geometric with GROWTH
GROWTH = 1.25


def component_set(root, design: str, case: str, factory_lr_multiplier: float = 1.0, onsite_lr_multiplier: float = 1.0):
    """Read-only ComponentSet of one design (never mutate it). Parses the two workbooks once per process and key."""
    return _component_set(str(Path(root).resolve()), str(design), str(case), float(factory_lr_multiplier),
                          float(onsite_lr_multiplier))


@functools.lru_cache(maxsize=64)
def _component_set(root: str, design: str, case: str, factory_mult: float, onsite_mult: float):
    cs = ls.build_component_sets(Path(root), [design], case, factory_lr_multiplier=factory_mult,
                                onsite_lr_multiplier=onsite_mult)[design]
    # INL Backend!S47 explicitly identifies this capital item as the first annual trust payment.
    # Correct only the commercialization view; keep the upstream components and prior evidence intact.
    corrections = {
        c.name: dict(reason=DECOMMISSIONING_BOUNDARY_REASON,
                     source="INL-RPT-24-77048-R1.xlsx Backend!S47 comment; report sections 5.1.5-5.1.6",
                     source_url="https://inldigitallibrary.inl.gov/sites/STI/STI/Sort_107010.pdf",
                     original_k=c.k, original_clock=c.clock)
        for c in cs.components if c.gn == DECOMMISSIONING_ACCOUNT
    }
    return replace(cs, components=[replace(c, k=1.0, clock="none") if c.name in corrections else c for c in cs.components],
                   meta={**cs.meta, "cost_boundary_corrections": corrections})


def cost_scale(cfg: dict, cs, price_index: dict) -> float:
    """Factor from the workbook's USD per kWe to 2024 USD per kWe at the run's cost tier."""
    return float(cfg["cost"]["tier_multipliers"][cfg["cost"]["tier"]]) * price_index[BASIS_YEAR] / price_index[int(cs.dollar_year)]


def apply_component_rates(cs, rates: dict[str, float], reference):
    """Absolute rates after case/multipliers, on copies; the workbook high case supplies admissible clocks.

    A positive high prior can activate a base-zero material channel. Accounts with no high-case learning clock
    require a structural cost scenario, not a component-rate override. Shared group FOAK calibration is unchanged.
    """
    clocks = {c.name: c.clock for c in reference.components}
    valid = {c.name: c for c in cs.components}
    values = {}
    for name, value in rates.items():
        if name not in valid:
            raise ValueError(f"unknown component name {name!r}")
        rate = float(value)
        if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
            raise ValueError(f"component {name!r} learning rate must be finite and in [0, 1)")
        if rate > 0.0 and valid[name].gn == DECOMMISSIONING_ACCOUNT:
            raise ValueError(f"component {name!r} is a decommissioning trust payment and cannot learn")
        if rate > 0.0 and clocks[name] not in ("factory", "site"):
            raise ValueError(f"component {name!r} has no factory/site clock in the workbook high case")
        values[name] = rate
    return replace(cs, components=[replace(c, k=1.0 - values[c.name],
                                           clock=clocks[c.name] if values[c.name] > 0.0 else c.clock)
                                   if c.name in values else c for c in cs.components])


@dataclass(frozen=True)
class CostCurve:
    unit_cost: Callable[[np.ndarray], np.ndarray]
    foak_usd_per_kw: float
    asymptote_usd_per_kw: float
    modules_per_plant: int


def _modules(i) -> np.ndarray:
    i = np.atleast_1d(np.asarray(i, dtype=float))
    if np.any(i < 1.0):
        raise ValueError("experience index must be >= 1")
    return i


def _module_index(i: np.ndarray) -> np.ndarray:
    return i


def _site_index(i: np.ndarray, P: int, lc: dict) -> np.ndarray:
    phi = float(lc["onsite_transfer"])
    base = np.ceil(i / P - 1e-12) if lc["onsite_clock"] == "plant" else i
    idx = 1.0 + phi * (base - 1.0)
    cap = lc.get("onsite_index_cap")
    return np.minimum(idx, float(cap)) if cap else idx


def _calibration(c1: np.ndarray, expo: np.ndarray, index: Callable, P: int) -> float:
    first = np.arange(1, P + 1, dtype=float)
    mean = float(np.mean((c1[:, None] * index(first)[None, :] ** expo[:, None]).sum(axis=0)))
    return float(c1.sum() / mean) if mean > 0 else 1.0


def system_lr_curve(foak: float, learning_rate: float, floor_share: float, modules_per_plant: int, clock: str = "module") -> CostCurve:
    """unit(i) = foak * (floor + (1 - floor) * x(i)^e / mean(x(1..P)^e)), e = log2(1 - rate), x = module or plant index.
    Only the learning term is calibrated, so plant 1 averages the anchor; the asymptote is floor * foak, or foak at rate 0."""
    P, floor, e = int(modules_per_plant), float(floor_share), math.log2(1.0 - float(learning_rate))
    x = (lambda i: i) if clock == "module" else (lambda i: np.ceil(i / P - 1e-12))
    norm = float(np.mean(x(np.arange(1, P + 1, dtype=float)) ** e))

    def unit(i):
        return foak * (floor + (1.0 - floor) * x(_modules(i)) ** e / norm)

    return CostCurve(unit, foak, foak * floor if float(learning_rate) > 0.0 else foak, P)


def _component_groups(cs, lc: dict, site: Callable, site_limit: float):
    """Component form in workbook USD per kWe: learning groups (c1, exponents, index, index at infinite volume), the
    constant cost and the contingency factor (contingency as a share of the learned base cost when it follows learning)."""
    comps = cs.components
    c1 = np.array([c.c1 for c in comps], dtype=float)
    expo = np.array([math.log2(c.k) for c in comps], dtype=float)
    clock = np.array([c.clock for c in comps])
    gn = np.array([c.gn for c in comps])
    whole = np.array([c.name.endswith(".account") for c in comps])
    follows = bool(lc["contingency_follows_learning"])
    cont = np.isin(gn, CONTINGENCY_ACCOUNTS)
    rate = float(lc["indirect_learning_rate"])
    if rate > 0:
        ind = np.isin(gn, INDIRECT_ACCOUNTS) & (clock == "none") & whole
        expo, clock = np.where(ind, math.log2(1.0 - rate), expo), np.where(ind, "site", clock)
    clock = np.where(expo >= 0.0, "none", clock)   # an item that does not learn is constant: never scaled by a group kappa
    const_mask = (clock == "none") & ~(cont if follows else np.zeros_like(cont))
    prem_rate = float(lc["noak_premium_learning_rate"])
    premium_mask = const_mask & (gn != DECOMMISSIONING_ACCOUNT)
    prem_c1 = np.where(premium_mask, c1 * (1.0 - 1.0 / NOAK_SCALE_FACTOR), 0.0) if prem_rate > 0 else np.zeros_like(c1)
    base_c1 = c1 - prem_c1
    groups = []
    for mask, idx, limit in ((clock == "factory", _module_index, math.inf), (clock == "site", site, site_limit)):
        if mask.any():
            groups.append((base_c1[mask & ~(cont & follows)], expo[mask & ~(cont & follows)], idx, limit))
    if prem_rate > 0:                       # the premium learns on the module clock: INL's mean SMR rate is per unit
        groups.append((prem_c1[const_mask], np.full(int(const_mask.sum()), math.log2(1.0 - prem_rate)), _module_index, math.inf))
    constant = float(base_c1[(clock == "none") & ~(cont & follows)].sum())
    factor = float(c1.sum()) / (float(c1.sum()) - float(c1[cont].sum())) if follows else 1.0
    return groups, constant, factor


def _two_bucket_groups(cs, lc: dict, site: Callable, site_limit: float) -> list:
    """Two-bucket form in shares of the anchor: the factory share on the module clock, the rest on the onsite index."""
    f, tb = cs.factory_share(), lc["two_bucket"]
    return [(np.array([f]), np.array([math.log2(1.0 - float(tb["factory_lr"]))]), _module_index, math.inf),
            (np.array([1.0 - f]), np.array([math.log2(1.0 - float(tb["onsite_lr"]))]), site, site_limit)]


def build_cost_curve(root: Path, cfg: dict, price_index: dict[int, float]) -> CostCurve:
    lc, design = cfg["cost"]["learning"], cfg["plant"]["design"]
    P, form = int(cfg["plant"]["modules_per_plant"]), lc["form"]
    cs = component_set(root, design, lc["case"] if form == "component" else "base",
                       float(lc["factory_lr_multiplier"]), float(lc["onsite_lr_multiplier"]))
    rates = lc.get("component_rates", {})
    if rates:
        if form != "component":
            raise ValueError("component_rates only applies to the component learning form")
        cs = apply_component_rates(cs, rates, component_set(root, design, "high"))
    scale = cost_scale(cfg, cs, price_index)
    foak = cs.total_c1() * scale
    if form == "system_lr":
        s = lc["system_lr"]
        return system_lr_curve(foak, float(s["learning_rate"]), float(s["floor_share"]), P, str(s["clock"]))

    def site(i):
        return _site_index(i, P, lc)

    cap = lc.get("onsite_index_cap")
    site_limit = 1.0 if float(lc["onsite_transfer"]) == 0.0 else float(cap) if cap else math.inf   # onsite index at infinite volume
    if form == "component":
        groups, constant, factor = _component_groups(cs, lc, site, site_limit)
    else:                                   # two_bucket: groups in shares, scaled by the anchor
        groups, constant, factor, scale = _two_bucket_groups(cs, lc, site, site_limit), 0.0, 1.0, foak
    kappas = [_calibration(c1, e, idx, P) for c1, e, idx, _ in groups]

    def unit(i):
        i = _modules(i)
        total = np.full(i.shape, constant, dtype=float)
        for (c1, e, idx, _), kap in zip(groups, kappas):
            total += kap * (c1[:, None] * idx(i)[None, :] ** e[:, None]).sum(axis=0)
        return total * factor * scale

    frozen = sum(kap * float((c1 * limit ** e).sum()) for (c1, e, _, limit), kap in zip(groups, kappas))
    return CostCurve(unit, foak, (constant + frozen) * factor * scale, P)


def plant_average_cost(curve: CostCurve, plant_index: int) -> float:
    P = int(curve.modules_per_plant)
    i = np.arange((int(plant_index) - 1) * P + 1, int(plant_index) * P + 1, dtype=float)
    return float(np.mean(curve.unit_cost(i)))


def cumulative_cost_usd(curve: CostCurve, n_max: int, module_mwe: float) -> np.ndarray:
    n = np.arange(1, int(n_max) + 1, dtype=float)
    return np.concatenate([[0.0], np.cumsum(curve.unit_cost(n) * float(module_mwe) * 1000.0)])


def learning_cost_function(curve: CostCurve, cfg: dict, max_modules: int) -> tuple[np.ndarray, np.ndarray]:
    """Breakpoints (multiples of P from 0 to max_modules, the manufacturing reach) and G at them, refined until the chords
    are within max_relative_error of G and within max_increment_error of every per-plant increment G(N + P) - G(N)."""
    P = int(cfg["plant"]["modules_per_plant"])
    lc = cfg["cost"]["learning"]
    bp, b = lc["breakpoints"], float(lc["background_multiplier"])
    max_mod = int(math.ceil(int(max_modules) / P)) * P
    tc = cumulative_cost_usd(curve, int(math.ceil((1.0 + b) * max_mod)) + 1, float(cfg["plant"]["module_mwe"]))

    def G(N):
        x = (1.0 + b) * np.asarray(N, dtype=float)
        lo = np.floor(x + 1e-9).astype(int)
        frac = np.clip(x - lo, 0.0, 1.0)
        hi = np.minimum(lo + 1, len(tc) - 1)
        return (tc[lo] + frac * (tc[hi] - tc[lo])) / (1.0 + b)

    pts = set(range(0, min(EXACT_PLANTS * P, max_mod) + 1, P))
    x = max(pts)
    while x < max_mod:
        x = min(max_mod, int(math.ceil(x * GROWTH / P)) * P)
        pts.add(x)
    grid = np.arange(0, max_mod + 1, P)
    exact, tol, step_tol = G(grid), float(bp["max_relative_error"]), float(bp["max_increment_error"])
    inc = np.diff(exact)
    for _ in range(200):
        xs = np.array(sorted(pts), dtype=float)
        pwl = np.interp(grid, xs, G(xs))
        bad_level = np.abs(pwl - exact) > tol * np.maximum(exact, 1.0)
        bad_step = np.abs(np.diff(pwl) - inc) > step_tol * np.maximum(inc, 1.0)
        bad = grid[bad_level | np.concatenate([[False], bad_step])]   # a bad step is charged to its end point, inside the same chord
        if bad.size == 0:
            break
        new = set()
        for g0 in bad:
            j = int(np.searchsorted(xs, g0))
            mid = int(round((xs[j - 1] + xs[j]) / 2.0 / P)) * P
            if xs[j - 1] < mid < xs[j]:
                new.add(mid)
        if not new:
            break
        pts |= new
    xs = np.array(sorted(pts), dtype=float)
    return xs, G(xs)

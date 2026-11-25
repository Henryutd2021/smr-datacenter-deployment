"""Commercialization test."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from smr_dc_learning.commercialization import model
from smr_dc_learning.commercialization.schema import ModelData, Solution, is_colo

TAKEOFF_EPS_USD = 1e-6                     # a takeoff plant must be worth more than this (USD, PV at the base year)
MAIN_WINDOWS = ((2040, 2044), (2045, 2049))   # the old planner's success windows (calendar order years) and the GWe
MAIN_MIN_GWE = 0.3                         # of unsupported orders each must hold


def next_plant_capex_usd(data: ModelData, N: float) -> float:
    """Overnight capex (2024 USD) of one more plant at platform experience N, as the MILP charges it: G(N + P) - G(N) on
    the learning breakpoints. Past the last breakpoint (which the MILP cannot reach) G continues at its last slope."""
    xs, ys = np.asarray(data.learning_modules, float), np.asarray(data.learning_cost_usd, float)

    def G(v: float) -> float:
        if v <= xs[-1] or len(xs) < 2:
            return float(np.interp(v, xs, ys))
        return float(ys[-1] + (v - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]))
    return G(float(N) + int(data.modules_per_plant)) - G(float(N))


def _open_rows(data: ModelData, solution: Solution, t: int) -> set:
    """(region, mode) plant rows of year t with contract room left after the solution's contracts before t: some year-t
    contract row whose segment (and, for a private wire, whose (segment, pool) cell) still has volume."""
    prior, c = solution.contracts[solution.contracts.year < t], data.contracts[data.contracts.year == t]
    vol = data.segments.set_index("segment_id").volume_mw.astype(float).sub(prior.groupby("segment_id").mw.sum(), fill_value=0.0)
    cells = data.colo_cells.set_index(["segment_id", "mode"]).cap_mw.astype(float)
    cells = cells.sub(prior.groupby(["segment_id", "mode"]).mw.sum(), fill_value=0.0)
    room = [min(vol.get(s, 0.0), cells.get((s, md), 0.0)) if is_colo(md) else vol.get(s, 0.0) for s, md in zip(c.segment_id, c["mode"])]
    return {(r, md) for r, md, v in zip(c.region, c["mode"], room) if v > 1e-9}


def takeoff_year(solution: Solution, data: ModelData, supported: dict | None = None, *, solver_kw: dict | None = None) -> int | None:
    """First layer, ex post: the first order year t in which one new plant without project-specific support, ordered
    first in year t, has positive NPV (more than TAKEOFF_EPS_USD); see _takeoff."""
    return _takeoff(solution, data, supported, solver_kw)[0]


def _takeoff(solution: Solution, data: ModelData, supported: dict | None, solver_kw: dict | None) -> tuple[int | None, list[int]]:
    """(takeoff year, earlier years whose solve stopped without settling, which make the year an upper bound).

    Each test is the platform MILP of the order years up to t (model.restrict) with the solution's decisions before t
    fixed (plants, contracts, merchant sales: experience, slots, segment volumes and private-wire cells as the solution
    left them), year t's manufacturing cap at one plant and only year t priced (objective_from_year); so the plant pays
    G(N + P) - G(N), earns from its row's contracts and merchant sales (not necessarily at full output) under every model
    constraint, and the solution's own first order of year t qualifies. The plant's row must have contract room: plant
    rows without it (and supported plant rows) stay closed. Years with project-specific support (``supported[t]``, for
    example the L3 support period) are not tested. The solves use the solution's scale (meta["scale"]) and ``solver_kw``
    (threads, mip_gap, time_limit; the run's solver settings)."""
    undecided: list[int] = []
    if solution.objective_usd is None or data.contracts.empty or data.plants.empty:
        return None, undecided
    supported, P = supported or {}, int(data.modules_per_plant)
    kw = dict(solver_kw or {}, lens="platform", scale=float(solution.meta.get("scale", 1e6)), cutoff=TAKEOFF_EPS_USD)
    fix = {"n": {}, "x": {}, "u": {}}
    for t in (int(y) for y in data.years):
        if not supported.get(t, False) and float(data.manufacturing_cap_modules.get(t, 0.0)) >= P - 1e-9:
            rows, open_rows = data.plants[data.plants.year == t], _open_rows(data, solution, t)
            closed = {(r, md, t): 0.0 for r, md, s in zip(rows.region, rows["mode"], rows.project_supported)
                      if bool(s) or (r, md) not in open_rows}
            if len(closed) < len(rows):
                sub = model.restrict(data, t)
                sub = replace(sub, manufacturing_cap_modules={**sub.manufacturing_cap_modules, t: float(P)})
                sol = model.solve_platform(sub, fix=dict(fix, n={**fix["n"], **closed}), objective_from_year=t, **kw)
                cohort = sol.cohorts.npv_pv_usd[sol.cohorts.year == t].sum() if len(sol.cohorts) else 0.0
                if sol.objective_usd is not None and (sol.plants.year == t).any() and cohort > TAKEOFF_EPS_USD:
                    return t, undecided
                if sol.status not in model.RESOLVED:
                    undecided.append(t)
        for part, vals in model.fixed_year(data, solution, t).items():
            fix[part].update(vals)
    return None, undecided


def evaluate(solution: Solution, data: ModelData, supported: dict, *, solver_kw: dict | None = None, takeoff: bool = True) -> dict:
    """The commercialization test (passed: ``criterion.line_modules_per_year`` unsupported modules in each of
    ``criterion.consecutive_years`` consecutive years after the last supported year), the takeoff year (with
    takeoff_undecided_years, _takeoff; ``solver_kw`` for its solves; ``takeoff`` False skips those solves and leaves
    None and [], for a solution without a whole plan whose takeoff the summary would not report) and the main
    planner's criterion for cross-model statements: main_window_gwe, the unsupported orders (GWe, module_mwe from
    data.meta) in each MAIN_WINDOWS window, and main_criterion_passed, each window at least MAIN_MIN_GWE; None when a
    window lies outside the order years, is supported throughout, or the module size is unknown."""
    P, crit = int(data.modules_per_plant), data.criterion
    mods = {}
    if len(solution.plants):
        mods = (solution.plants.groupby("year").n_plants.sum() * P).to_dict()
    ts = max((y for y, s in supported.items() if s), default=None)
    unsupported, run, best, first = {}, 0, 0, None
    for y in data.years:
        m = float(mods.get(y, 0.0))
        unsupported[y] = 0.0 if supported.get(y, False) else m
        if ts is not None and y <= ts:
            continue
        run = run + 1 if unsupported[y] >= float(crit.line_modules_per_year) - 1e-9 else 0
        best = max(best, run)
        if first is None and run >= int(crit.consecutive_years):
            first = y - int(crit.consecutive_years) + 1
    mwe, years = data.meta.get("module_mwe"), {int(y) for y in data.years}
    gwe = None if mwe is None else {f"{a}_{b}": sum(unsupported.get(y, 0.0) for y in range(a, b + 1)) * float(mwe) / 1000.0
                                    for a, b in MAIN_WINDOWS}
    judged = gwe is not None and all(set(range(a, b + 1)) <= years and not all(supported.get(y, False) for y in range(a, b + 1))
                                     for a, b in MAIN_WINDOWS)
    year, undecided = _takeoff(solution, data, supported, solver_kw) if takeoff else (None, [])
    return dict(passed=first is not None, first_window_start=first, longest_run_years=best, sunset_year=ts,
                takeoff_year=year, takeoff_undecided_years=undecided, first_order_year=min(mods) if mods else None,
                total_modules=float(sum(mods.values())), unsupported_modules_by_year=unsupported,
                main_criterion_passed=all(v >= MAIN_MIN_GWE for v in gwe.values()) if judged else None,
                main_window_gwe=gwe)

"""Lens market (L0): each order year decides alone, without foresight or cross-year subsidy."""
from __future__ import annotations

import math
import time
from dataclasses import replace

from smr_dc_learning.commercialization.model import fixed_year, restrict, solve_platform
from smr_dc_learning.commercialization.schema import ModelData, Solution

ENTRY_RULES = ("sequential", "batch")
# year solves take about a second at any gap, so a looser global gap buys no speed and would only perturb entry decisions
MARKET_MIP_GAP = 1e-6


def _ok(sol: Solution) -> bool:
    return sol.objective_usd is not None and sol.status in ("optimal", "time_limit")


def _entered(sol: Solution, t: int) -> float:
    return float(sol.plants.n_plants[sol.plants.year == t].sum()) if len(sol.plants) else 0.0


def _cohort(sol: Solution, t: int) -> float:
    return float(sol.cohorts.npv_pv_usd[sol.cohorts.year == t].sum()) if len(sol.cohorts) else 0.0


def _solve_year(sub: ModelData, t: int, fix: dict, rule: str, **solver_kw) -> tuple[Solution, int]:
    """Year-t solve given the fixed history; returns the solution and the number of solves. Every solve prices only year
    t (model.solve_platform objective_from_year: the fixed history would only inflate the relative gap). batch: one
    solve at the year's manufacturing cap, so the cohort shares its intra-year learning on average. sequential: plants
    enter one at a time; the k-th enters only if the solve with the year's cap set to k plants and the k-1 plants
    already accepted kept (lower bounds) uses k plants and the year's cohort value does not fall below the k-1 value
    (within 1e-6 of the larger of the two values, at least 1e-6 ``scale`` USD), so each plant pays its own increment
    G(N + kP) - G(N + (k-1)P) and no later plant subsidises an earlier one. Among contracts of equal value the earliest
    arrival is signed (solve_platform tie_break_year): in the batch solve, and for sequential entry in one more solve
    with the accepted plants fixed, adopted when it is optimal (else only its status is kept, as meta tie_break_status).
    The year's status is time_limit when an entry decision rests on a solve stopped at the time limit. A failed solve
    (no incumbent, or a status other than optimal/time_limit) is returned as it is."""
    kw = dict(solver_kw, lens="platform", objective_from_year=t)
    if rule == "batch":
        return solve_platform(sub, fix=fix, tie_break_year=t, **kw), 1
    P, scale = int(sub.modules_per_plant), float(solver_kw.get("scale", 1e6))
    capped = lambda k: replace(sub, manufacturing_cap_modules={**sub.manufacturing_cap_modules, t: float(k * P)})  # noqa: E731
    best, v_prev, solves, stopped = None, 0.0, 0, False
    for k in range(1, math.floor(float(sub.manufacturing_cap_modules.get(t, 0.0)) / P + 1e-9) + 1):
        sol = solve_platform(capped(k), fix=dict(fix, n_lb={} if best is None else fixed_year(sub, best, t)["n"]), **kw)
        solves += 1
        if not _ok(sol):
            return sol, solves
        stopped = stopped or sol.status == "time_limit"
        v = _cohort(sol, t)
        if _entered(sol, t) < k - 0.5 or v < v_prev - max(1e-6 * scale, 1e-6 * max(abs(v), abs(v_prev))):
            if best is None and _entered(sol, t) < 0.5:
                best = sol                                   # the first plant does not pay: this solve is the year's solution
            break
        best, v_prev = sol, v
    if best is None:                                         # no plant fits under the cap, or a suboptimal first solve
        best = solve_platform(capped(0), fix=fix, **kw)
        solves += 1
    elif _entered(best, t) > 0.5:                            # the accepted plants fixed: break contract ties
        tie = solve_platform(sub, fix=dict(fix, n={**fix["n"], **fixed_year(sub, best, t)["n"]}), tie_break_year=t, **kw)
        solves += 1
        if tie.status == "optimal":
            best = tie
        else:                                                # not adopted: keep its status visible
            best.meta["tie_break_status"] = tie.status
    if stopped and _ok(best) and best.status != "time_limit":
        best.status = "time_limit"                           # an entry decision rests on a solve stopped at the limit
    return best, solves


def solve_market(data: ModelData, *, entry_rule: str | None = None, first_entry_only: bool = False, **solver_kw) -> Solution:
    """Year by year with earlier decisions fixed. ``entry_rule`` (default sequential) is sequential or batch (see
    _solve_year). Year solves use a MIP gap of at most MARKET_MIP_GAP (meta market_mip_gap) whatever the gap passed.
    objective_usd is the ledger NPV of all years (meta ledger_npv_usd: each year solve's objective prices only its own
    year). If a year fails, the last good year's solution is returned with the failing status and
    ``meta["failed_year"]``; else the status is the first year status that is not optimal. ``first_entry_only`` stops
    after the first year in which a plant enters; meta["first_entry_year"] is that year (None without entry). bound_usd
    and mip_gap are None (they belong to single years); ``meta["year_solves"]`` keeps each year's status, year value
    (objective_usd), its bound, gap and absolute gap (bound minus value), the ledger cohort value, the number of solves
    and the status of the contract tie-break (None when it did not run; a sequential tie-break solve that is not
    optimal keeps its status, and the year keeps the plan of its entry solves)."""
    rule = entry_rule or "sequential"
    if rule not in ENTRY_RULES:
        raise ValueError(f"market entry rule must be one of {ENTRY_RULES}, not {rule!r}")
    if not data.years:
        raise ValueError("no order years")
    t0 = time.perf_counter()
    gap = min(float(solver_kw.get("mip_gap", MARKET_MIP_GAP)), MARKET_MIP_GAP)
    kw = dict(solver_kw, mip_gap=gap)
    fix = {"n": {}, "x": {}, "u": {}}
    statuses, year_solves, good, sol, failed = {}, {}, None, None, None
    for t in (int(y) for y in data.years):
        sub = restrict(data, t)
        sol, k = _solve_year(sub, t, fix, rule, **kw)
        statuses[t] = sol.status
        abs_gap = None if sol.objective_usd is None or sol.bound_usd is None else sol.bound_usd - sol.objective_usd
        year_solves[t] = dict(status=sol.status, objective_usd=sol.objective_usd, bound_usd=sol.bound_usd, mip_gap=sol.mip_gap,
                              abs_gap_usd=abs_gap, cohort_npv_usd=_cohort(sol, t) if _ok(sol) else None, n_solves=k,
                              tie_break_status=sol.meta.get("tie_break_status"))
        if not _ok(sol):
            failed = t
            break
        good = sol
        for part, vals in fixed_year(sub, sol, t).items():
            fix[part].update(vals)
        if first_entry_only and _entered(sol, t) > 0.5:
            break
    out = good if good is not None else sol
    if out.objective_usd is not None:                        # the last year solve priced only its own year
        out.objective_usd = float(out.meta.get("ledger_npv_usd", out.objective_usd))
    out.lens, out.wall_s, out.bound_usd, out.mip_gap = "market", time.perf_counter() - t0, None, None
    out.meta.update(entry_rule=rule, market_mip_gap=gap, solves=sum(r["n_solves"] for r in year_solves.values()), statuses=statuses,
                    year_solves=year_solves, first_entry_year=int(out.plants.year.min()) if len(out.plants) else None)
    if failed is not None:
        out.status = statuses[failed]
        out.meta["failed_year"] = failed
    else:
        out.status = next((s for s in statuses.values() if s != "optimal"), "optimal")
    return out

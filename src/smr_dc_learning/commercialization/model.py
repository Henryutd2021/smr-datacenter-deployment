"""Platform MILP with an incremental piecewise-linear learning cost.

Gurobi only: raise when it is unavailable, never fall back. Objective values are handled in units of
``scale`` USD (default million USD) and reported back in USD.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd

from smr_dc_learning.commercialization.schema import ModelData, Solution, is_colo
from smr_dc_learning.integrated import solver as isolver

STATUS = {2: "optimal", 3: "infeasible", 4: "inf_or_unbd", 5: "unbounded", 6: "cutoff", 9: "time_limit", 10: "solution_limit",
          11: "interrupted"}
OBJECTIVES = ("npv", "min_presunset_support", "min_postsunset_gap", "min_postsunset_gap_unsupported")
# two-stage objectives: stage 1 minimises the support (or the post-sunset gap), stage 2 maximises the NPV among its optima;
# meta keys of stage 1: value, dual bound, status, relative gap
STAGE1_KEYS = {
    "min_presunset_support": ("min_support_no_recovery_usd", "min_support_lower_bound_usd", "min_support_status", "min_support_gap"),
    "min_postsunset_gap": ("postsunset_gap_usd", "postsunset_gap_lower_bound_usd", "postsunset_gap_status", "postsunset_gap_mip_gap"),
    "min_postsunset_gap_unsupported": ("postsunset_gap_no_support_usd", "postsunset_gap_no_support_lower_bound_usd",
                                       "postsunset_gap_no_support_status", "postsunset_gap_no_support_mip_gap")}
# lens L3 solves (runner.solve_public_min_support): objective -> name of their record in meta["l3_solves"], of their summary
# keys (results.l3_summary) and of a companion's files (<name>_plants.csv, <name>_cohorts.csv)
COMPANIONS = {"min_postsunset_gap": "postsunset_gap", "min_postsunset_gap_unsupported": "postsunset_gap_no_support",
              "min_presunset_support": "min_support"}
# post-sunset gap objectives (V_t + gap_t >= 0 after the sunset) and the meta key of their plan's gap by year;
# the unsupported variant also holds every cohort up to the sunset to V_t >= 0 (no pre-sunset support)
GAP_BY_YEAR_KEYS = {"min_postsunset_gap": "postsunset_gap_by_year", "min_postsunset_gap_unsupported": "postsunset_gap_no_support_by_year"}
RESOLVED = ("optimal", "infeasible", "cutoff")
LEDGER_TOL_MW = 1e-3                    # contract and merchant MW below this are solver slivers, not decisions
HISTORY_NOISE_MW = 1e-8                 # a fixed history above a cap by more than this (solver tolerance) resets the cap to it
HISTORY_GUARD_MW = 1e-4                 # ... and by more than this is no tolerance but an error in the history
IDLE_FILL = 0.05                        # a plant row whose fill (delivered + merchant MW over its output) is below this idles


def restrict(data: ModelData, last_year: int) -> ModelData:
    years = [y for y in data.years if y <= last_year]
    keep = lambda df: df[df.year <= last_year].reset_index(drop=True)  # noqa: E731
    return replace(data, years=years, plants=keep(data.plants), contracts=keep(data.contracts), region_slots=keep(data.region_slots),
                   colo_slots=keep(data.colo_slots),
                   manufacturing_cap_modules={y: data.manufacturing_cap_modules[y] for y in years},
                   capex_pv_factor={y: data.capex_pv_factor[y] for y in years})


def window_starts(data: ModelData) -> list[int]:
    """Possible starts of the L3 criterion window: after the sunset year, with the whole window inside the order horizon."""
    years, crit = [int(y) for y in data.years], data.criterion
    first = years[0] if crit.sunset_year is None else int(crit.sunset_year) + 1
    return [s for s in years if s >= first and s + int(crit.consecutive_years) - 1 <= years[-1]]


def clip_to_plants(n, x, u, rowp, haircut, out: float, share: float, colo, tol: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Clip contract MW ``x`` (``rowp``: plant row of each contract) and merchant MW ``u`` to the integer plants ``n`` so
    that capacity and the merchant share hold exactly: a row's contracts are scaled by min(1, out n / delivered), so a row
    with n = 0 keeps none, and its merchant sales are capped by the room left and the share cap (none on a private wire).
    Values below ``tol`` MW are dropped before the merchant cap is set."""
    n, h = np.asarray(n, float), np.asarray(haircut, float)
    rowp = np.asarray(rowp, dtype=int)
    keep = lambda v: np.where(v >= tol, v, 0.0)  # noqa: E731
    cap = out * n
    x = keep(np.asarray(x, float))
    # bincount of an empty array is int64 even with float weights: keep d float so a year without contracts works
    d = np.bincount(rowp, weights=x / h, minlength=len(n)).astype(float, copy=False)
    f = np.where(d > cap, np.divide(cap, d, out=np.zeros_like(d), where=d > 0), 1.0)
    x = keep(x * f[rowp])
    d = np.bincount(rowp, weights=x / h, minlength=len(n)).astype(float, copy=False)
    room = np.maximum(cap - d, 0.0)
    if share < 1.0:
        room = np.minimum(room, share / (1.0 - share) * d)
    return x, keep(np.where(np.asarray(colo, bool), 0.0, np.minimum(np.asarray(u, float), room)))


def fixed_year(data: ModelData, sol: Solution, t: int) -> dict:
    """Year-t decisions of ``sol`` as a solve_platform ``fix`` ({"n", "x", "u"}): every year-t plant and contract row of
    ``data`` at the solution's value (integer plants, contract and merchant MW already clipped to them), 0 when absent."""
    def pick(df, cols, v):
        df = df[df.year == t]
        return {k: float(w) for k, w in zip(zip(*(df[q] for q in cols)), df[v])}
    p, c = data.plants[data.plants.year == t], data.contracts[data.contracts.year == t]
    n, x, u = (pick(sol.plants, ["region", "mode"], "n_plants"), pick(sol.contracts, ["segment_id", "mode"], "mw"),
               pick(sol.merchant, ["region", "mode"], "mw"))
    return dict(n={(r, md, t): n.get((r, md), 0.0) for r, md in zip(p.region, p["mode"])},
                x={(s, md, t): x.get((s, md), 0.0) for s, md in zip(c.segment_id, c["mode"])},
                u={(r, md, t): u.get((r, md), 0.0) for r, md in zip(p.region, p["mode"])})


def _empty(lens: str, status: str, wall: float, meta: dict | None = None, bound: float | None = None) -> Solution:
    return Solution(lens, status, None, bound, None, wall,
                    pd.DataFrame(columns=["region", "mode", "year", "n_plants", "contracted_mw", "fill"]),
                    pd.DataFrame(columns=["segment_id", "region", "mode", "year", "mw"]),
                    pd.DataFrame(columns=["region", "mode", "year", "mw"]),
                    pd.DataFrame(columns=["year", "cum_modules", "cum_cost_usd", "capex_increment_usd"]),
                    pd.DataFrame(columns=["year", "revenue_pv_usd", "fixed_pv_usd", "capex_pv_usd", "npv_pv_usd"]), dict(meta or {}))


def _optimize(m) -> str:
    """Optimise; when presolve cannot tell infeasible from unbounded (status 4), re-solve with DualReductions = 0."""
    m.optimize()
    if m.Status == 4:
        m.Params.DualReductions = 0
        m.optimize()
    return STATUS.get(m.Status, f"gurobi_status_{m.Status}")


def _bound(m) -> float | None:
    """Dual bound in model units, or None when Gurobi has none (no B&B yet, LP without a solution, infinite)."""
    if not m.IsMIP:
        return m.ObjVal if m.SolCount else None
    try:
        b = float(m.ObjBound)
    except Exception:          # gurobipy raises AttributeError or GurobiError when the attribute is unavailable
        return None
    return b if math.isfinite(b) and abs(b) < 1e99 else None


def _mipgap(m) -> float | None:
    if not m.IsMIP:
        return 0.0 if m.SolCount else None
    try:
        return float(m.MIPGap)
    except Exception:          # unavailable without an incumbent
        return None


def _relgap(value: float | None, bound: float | None) -> float | None:
    """Gurobi's MIP gap |bound - value| / |value|."""
    if value is None or bound is None:
        return None
    if value == 0.0:
        return 0.0 if bound == value else math.inf
    return abs(bound - value) / abs(value)


def _index(data: ModelData, scale: float) -> SimpleNamespace:
    """Rows, their indices by year and plant, and the coefficients in model units (``scale`` USD), shared by the MILP
    and its ledgers."""
    plants, contracts = data.plants.reset_index(drop=True), data.contracts.reset_index(drop=True)
    pidx = {k: i for i, k in enumerate(zip(plants.region, plants["mode"], plants.year.astype(int)))}
    rowp = np.array([pidx[k] for k in zip(contracts.region, contracts["mode"], contracts.year.astype(int))], dtype=int)
    plants_in_year, contracts_in_year, by_plant = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, y in enumerate(plants.year.astype(int)):
        plants_in_year[y].append(i)
    for j, (i, y) in enumerate(zip(rowp, contracts.year.astype(int))):
        contracts_in_year[y].append(j)
        by_plant[int(i)].append(j)
    return SimpleNamespace(
        years=[int(y) for y in data.years], plants=plants, contracts=contracts, pidx=pidx, rowp=rowp,
        cidx={k: j for j, k in enumerate(zip(contracts.segment_id, contracts["mode"], contracts.year.astype(int)))},
        plants_in_year=plants_in_year, contracts_in_year=contracts_in_year, by_plant=by_plant,
        coef=contracts.coef_pv_usd_per_mw.to_numpy(float) / scale, hair=contracts.haircut.to_numpy(float),
        merch=plants.merchant_pv_usd_per_mw.to_numpy(float) / scale, fixed=plants.fixed_pv_usd.to_numpy(float) / scale,
        pmode=np.array([is_colo(v) for v in plants["mode"]], dtype=bool), P=int(data.modules_per_plant),
        out=float(data.plant_output_mw), share=float(data.merchant_share_max),
        xs=[float(v) for v in data.learning_modules], ys=[float(v) / scale for v in data.learning_cost_usd])


def _build(m, data: ModelData, ix: SimpleNamespace, lens: str, objective: str, window_start: int | None,
           objective_from_year: int | None, fix: dict | None) -> SimpleNamespace:
    """Variables, constraints, the (first-stage) objective and the fixed values of one MILP."""
    import gurobipy as gp
    from gurobipy import GRB

    years, plants, contracts, P, out, share, xs, ys = ix.years, ix.plants, ix.contracts, ix.P, ix.out, ix.share, ix.xs, ix.ys
    K = len(xs) - 1
    seglen = [xs[k + 1] - xs[k] for k in range(K)]
    slope = [(ys[k + 1] - ys[k]) / seglen[k] for k in range(K)]
    # rows with plants and merchant sales fixed (a fixed history from ledgers that drop slivers) skip the min-fill check
    held = {ix.pidx[k] for k in (fix or {}).get("n", {}) if k in ix.pidx and k in (fix or {}).get("u", {})}
    n = m.addVars(len(plants), vtype=GRB.INTEGER, lb=0.0, name="n")
    u = m.addVars(len(plants), lb=0.0, name="u")
    x = m.addVars(len(contracts), lb=0.0, name="x")
    N = m.addVars(years, lb=0.0, ub=xs[-1], name="N")
    g = m.addVars(years, lb=0.0, name="g")
    d = m.addVars(years, range(K), lb=0.0, name="delta")
    full = m.addVars(years, range(max(K - 1, 0)), vtype=GRB.BINARY, name="full")
    modules, cohort = {}, {}
    for kt, y in enumerate(years):
        prev = years[kt - 1] if kt else None
        modules[y] = P * gp.quicksum(n[i] for i in ix.plants_in_year[y])
        m.addConstr(N[y] == (N[prev] if prev is not None else 0.0) + modules[y], name=f"cum[{y}]")
        # incremental learning cost; experience never falls, so segment fills and fill flags only grow over time
        for k in range(K):
            d[y, k].UB = seglen[k]
            if prev is not None:
                m.addConstr(d[y, k] >= d[prev, k], name=f"fill_t[{y},{k}]")
        m.addConstr(N[y] == gp.quicksum(d[y, k] for k in range(K)), name=f"learnN[{y}]")
        m.addConstr(g[y] == ys[0] + gp.quicksum(slope[k] * d[y, k] for k in range(K)), name=f"learn[{y}]")
        for k in range(K - 1):
            m.addConstr(d[y, k] >= seglen[k] * full[y, k], name=f"full_lo[{y},{k}]")
            m.addConstr(d[y, k + 1] <= seglen[k + 1] * full[y, k], name=f"full_hi[{y},{k}]")
            if prev is not None:
                m.addConstr(full[y, k] >= full[prev, k], name=f"full_t[{y},{k}]")
        m.addConstr(modules[y] <= float(data.manufacturing_cap_modules.get(y, 0.0)), name=f"mfg[{y}]")
    for i in range(len(plants)):
        delivered = gp.quicksum(x[j] * (1.0 / ix.hair[j]) for j in ix.by_plant[i])
        m.addConstr(delivered + u[i] <= out * n[i], name=f"cap[{i}]")
        if ix.pmode[i]:
            u[i].UB = 0.0                                    # private wire: no sales into the regional pool
        elif share < 1.0:
            m.addConstr((1.0 - share) * u[i] <= share * delivered, name=f"merchant[{i}]")
        if data.min_fill > 0.0 and i not in held:            # no learning-only plants
            m.addConstr(delivered + u[i] >= float(data.min_fill) * out * n[i], name=f"min_fill[{i}]")
    seg = data.segments.set_index("segment_id")
    cmode = contracts["mode"].to_numpy()
    colo_c = np.array([is_colo(v) for v in cmode], dtype=bool)
    # a fixed history (a solution's ledger) can exceed a volume or cell cap by the solver's feasibility tolerance: the
    # cap admits it but leaves no room, instead of making every later year infeasible (float noise keeps the cap as it is)
    held_mw = np.zeros(len(contracts))

    def room(cap: float, held: float, what: str) -> float:
        if held > cap + HISTORY_GUARD_MW:
            raise ValueError(f"fixed history signs {held:.6f} MW in {what}, above its cap of {cap:.6f} MW")
        return held if held > cap + HISTORY_NOISE_MW else cap
    for key, val in (fix or {}).get("x", {}).items():
        if key in ix.cidx:
            held_mw[ix.cidx[key]] = float(val)
    for s, idx in contracts.groupby("segment_id").indices.items():
        m.addConstr(gp.quicksum(x[j] for j in idx) <= room(float(seg.at[s, "volume_mw"]), float(held_mw[idx].sum()), f"segment {s}"),
                    name=f"vol[{s}]")
    # private-wire pools: each (segment, pool) cell caps that pool's contracts; each pool's own sites cap its plants
    by_cell = defaultdict(list)
    for j, (s, md) in enumerate(zip(contracts.segment_id, cmode)):
        if colo_c[j]:
            by_cell[(s, md)].append(j)
    caps = {(s, md): float(cap) for s, md, cap in data.colo_cells[["segment_id", "mode", "cap_mw"]].itertuples(index=False)}
    for (s, md), cap in caps.items():
        if (s, md) in by_cell:
            m.addConstr(gp.quicksum(x[j] for j in by_cell[(s, md)]) <= room(cap, float(held_mw[by_cell[(s, md)]].sum()), f"cell ({s}, {md})"),
                        name=f"colo_cell[{s},{md}]")
    for key, idx in by_cell.items():                        # a private wire contracts only through its cell
        if key not in caps:
            for j in idx:
                x[j].UB = 0.0
    cslots = {(md, int(y)): float(c) for md, y, c in data.colo_slots[["mode", "year", "cum_plants"]].itertuples(index=False)}
    if cslots:
        for md, grp in plants[ix.pmode].groupby("mode"):
            for y in years:
                idx = grp.index[grp.year.astype(int) <= y]
                if len(idx):
                    m.addConstr(gp.quicksum(n[i] for i in idx) <= cslots.get((md, y), 0.0), name=f"colo_slots[{md},{y}]")
    slots = {(r, int(y)): float(c) for r, y, c in data.region_slots[["region", "year", "cum_plants"]].itertuples(index=False)}
    for r, grp in plants.groupby("region"):                 # a pool row uses its own region's slots
        for y in years:
            idx = grp.index[grp.year.astype(int) <= y]
            if len(idx):
                m.addConstr(gp.quicksum(n[i] for i in idx) <= slots.get((r, y), 0.0), name=f"slots[{r},{y}]")
    for kt, y in enumerate(years):
        rev = (gp.quicksum(ix.coef[j] * x[j] for j in ix.contracts_in_year[y])
               + gp.quicksum(ix.merch[i] * u[i] for i in ix.plants_in_year[y]))
        fix_c = gp.quicksum(ix.fixed[i] * n[i] for i in ix.plants_in_year[y])
        capex = float(data.capex_pv_factor[y]) * (g[y] - (g[years[kt - 1]] if kt else 0.0))
        cohort[y] = rev - fix_c - capex
    total, first, starts, z = gp.quicksum(cohort.values()), None, [], {}
    # the market prices only its own year: the fixed history is a constant that would inflate the relative gap
    priced = total if objective_from_year is None else gp.quicksum(v for y, v in cohort.items() if y >= int(objective_from_year))
    ts = data.criterion.sunset_year
    if lens == "public_min_support":
        crit = data.criterion
        post = [y for y in years if ts is None or y > ts]
        gap = m.addVars(post, lb=0.0, name="gap") if objective in GAP_BY_YEAR_KEYS else None
        for y in post:     # self-financing after the sunset; the elastic objective prices the shortfall instead
            m.addConstr(cohort[y] + (gap[y] if gap is not None else 0.0) >= 0.0, name=f"self_financing[{y}]")
        L = int(crit.consecutive_years)
        starts = window_starts(data)
        if not starts:
            raise ValueError(f"no {L}-year criterion window fits after the sunset year {ts} in the order horizon")
        z = m.addVars(starts, vtype=GRB.BINARY, name="window_start")
        m.addConstr(z.sum() == 1, name="window_pick")
        for s in starts:
            if window_start is None:
                z[s].BranchPriority = 10                     # the window start drives the rest: branch on it first
            else:
                z[s].LB = z[s].UB = float(s == int(window_start))
        for y in years:
            cover = [s for s in starts if s <= y < s + L]
            if cover:
                m.addConstr(modules[y] >= float(crit.line_modules_per_year) * gp.quicksum(z[s] for s in cover), name=f"line[{y}]")
        if objective == "min_presunset_support":   # no recovery: each pre-sunset cohort loss is paid, never recovered
            pre = [y for y in years if y <= int(ts)]
            support = m.addVars(pre, lb=0.0, name="support")
            for y in pre:
                m.addConstr(support[y] >= -cohort[y], name=f"support[{y}]")
            first = support.sum()
        elif gap is not None:
            if objective == "min_postsunset_gap_unsupported" and ts is not None:
                for y in years:     # no pre-sunset support: each cohort up to the sunset pays for itself
                    if y <= int(ts):
                        m.addConstr(cohort[y] >= 0.0, name=f"no_support[{y}]")
            first = gap.sum()
    if first is None:
        m.setObjective(priced, GRB.MAXIMIZE)
    else:
        m.setObjective(first, GRB.MINIMIZE)
    for key, val in (fix or {}).get("n", {}).items():
        if key in ix.pidx:
            n[ix.pidx[key]].LB = n[ix.pidx[key]].UB = float(val)
    for key, val in (fix or {}).get("n_lb", {}).items():
        if key in ix.pidx:
            n[ix.pidx[key]].LB = float(val)
    for key, val in (fix or {}).get("u", {}).items():
        if key in ix.pidx:
            u[ix.pidx[key]].LB = u[ix.pidx[key]].UB = float(val)
    for key, val in (fix or {}).get("x", {}).items():
        if key in ix.cidx:
            x[ix.cidx[key]].LB = x[ix.cidx[key]].UB = float(val)
    return SimpleNamespace(n=n, u=u, x=x, z=z, starts=starts, total=total, priced=priced, first=first)


def _lexicographic(m, hold, name: str, objective, cutoff: float, time_limit: float, start) -> str:
    """Re-solve that holds the previous stage's value (constraint ``hold``) and maximises ``objective`` from the plan
    ``start`` (values of every variable), under Gurobi Cutoff ``cutoff`` (model units)."""
    from gurobipy import GRB

    m.addConstr(hold, name=name)
    m.setObjective(objective, GRB.MAXIMIZE)
    m.Params.Cutoff = cutoff
    m.Params.TimeLimit = float(time_limit)
    m.setAttr("Start", m.getVars(), start)
    return _optimize(m)


def _ledgers(data: ModelData, ix: SimpleNamespace, nv: np.ndarray, xv: np.ndarray, uv: np.ndarray, scale: float) -> tuple:
    """Ledgers of a rounded plan (integer plants ``nv``, contract and merchant MW ``xv``, ``uv`` clipped to them): built
    rows (with contracted_mw and fill), signed contracts, merchant sales, learning (N on multiples of P, G interpolated
    on the breakpoints) and cohorts, and the plants of rows whose fill is below IDLE_FILL."""
    learning, cohorts, cum, g_prev = [], [], 0.0, 0.0
    for y in ix.years:
        pi, cj = ix.plants_in_year[y], ix.contracts_in_year[y]
        cum += ix.P * float(nv[pi].sum())
        gy = float(np.interp(cum, ix.xs, ix.ys)) * scale
        rev = (float(ix.coef[cj] @ xv[cj]) + float(ix.merch[pi] @ uv[pi])) * scale
        fix_c = float(ix.fixed[pi] @ nv[pi]) * scale
        capex = float(data.capex_pv_factor[y]) * (gy - g_prev)
        learning.append(dict(year=y, cum_modules=cum, cum_cost_usd=gy, capex_increment_usd=gy - g_prev))
        cohorts.append(dict(year=y, revenue_pv_usd=rev, fixed_pv_usd=fix_c, capex_pv_usd=capex, npv_pv_usd=rev - fix_c - capex))
        g_prev = gy
    # per plant row: contract MW, and fill = (delivered + merchant MW) / output, so near-idle plants show
    plants, contracts, rowp = ix.plants, ix.contracts, ix.rowp
    cmw = np.bincount(rowp, weights=xv, minlength=len(plants)).astype(float, copy=False)
    delivered = np.bincount(rowp, weights=xv / ix.hair, minlength=len(plants)).astype(float, copy=False)
    fill = np.divide(delivered + uv, ix.out * nv, out=np.zeros(len(plants)), where=nv > 0.5)
    built = (plants.assign(n_plants=nv, contracted_mw=cmw, fill=fill)[nv > 0.5]
             [["region", "mode", "year", "n_plants", "contracted_mw", "fill"]].reset_index(drop=True))
    signed = contracts.assign(mw=xv)[xv > 0.0][["segment_id", "region", "mode", "year", "mw"]].reset_index(drop=True)
    sold = plants.assign(mw=uv)[uv > 0.0][["region", "mode", "year", "mw"]].reset_index(drop=True)
    return (built, signed, sold, pd.DataFrame(learning), pd.DataFrame(cohorts),
            float(nv[(nv > 0.5) & (fill < IDLE_FILL)].sum()))


def solve_platform(data: ModelData, *, lens: str = "platform", threads: int = 1, mip_gap: float = 1e-6, time_limit: float = 900.0,
                   scale: float = 1e6, fix: dict | None = None, objective: str = "npv", window_start: int | None = None,
                   cutoff: float | None = None, objective_from_year: int | None = None, tie_break_year: int | None = None,
                   solution_limit: int | None = None, stage2_cutoff: tuple[float, float] | None = None) -> Solution:
    """One MILP solve. ``objective`` npv maximises the platform NPV; the two-stage objectives (lens public_min_support)
    first minimise the no-recovery pre-sunset support or the post-sunset gap (``V_t + gap_t >= 0`` replaces ``V_t >= 0``;
    min_postsunset_gap_unsupported also holds every cohort up to the sunset to ``V_t >= 0``, the gap when no pre-sunset
    support is paid), then maximise the NPV within 1e-6 (relative, at least 1e-6 ``scale`` USD) of that minimum, starting
    from the stage-1 plan; each stage has its own time limit. While stage 1 is not optimal the status stays stage 1's
    (meta stage2_status keeps stage 2's). ``window_start`` fixes the L3 criterion window (one sub-MILP of the
    decomposition); without it the window start binaries are branched on first. ``cutoff`` (USD, the first stage's
    objective) is Gurobi's Cutoff: plans worse than it are not wanted, and status is ``cutoff`` when none is better (also
    when presolve reports the model infeasible under the cutoff), with the cutoff as the proven bound.
    ``stage2_cutoff`` (v, c), USD: when stage 1 ties v, stage 2 keeps only plans worth more than c (stage2_status
    ``cutoff`` when none is).

    Lens platform only (the market's year solves): ``objective_from_year`` prices only the cohorts of that year and
    later, so the earlier cohorts, fixed by ``fix``, are no constant inflating Gurobi's relative gap; objective_usd and
    bound_usd are then the priced years' value. ``tie_break_year`` adds a second stage after the NPV solve: that year's
    plants fixed at their rounded values and the priced value held within 1e-9 (relative), it maximises
    sum (A - arrival year) x over the year's contracts (A = the latest arrival + 1), so among contracts of equal value
    the earliest arrival (whose green window closes first) is signed, whatever the row order; ties between contracts of
    the same arrival year, like siting among plant rows of equal value, are left to the solver (deterministic for a given
    input order). objective_usd is the priced value of the final plan and bound_usd and mip_gap stay the NPV stage's
    (meta tie_break_status).

    ``fix`` holds values to fix ({"n", "u"} by (region, mode, year), {"x"} by (segment_id, mode, year)) and plant lower
    bounds {"n_lb"}; every row not fully fixed sells at least ``data.min_fill`` of its output. Fixed contracts above a
    segment volume or a private-wire cell cap by the solver's tolerance (more than HISTORY_NOISE_MW) raise that cap to
    them, leaving no room; more than HISTORY_GUARD_MW above is an error (ValueError).

    meta always holds the model size and ``scale``. ``plants`` holds, per built row, contracted_mw (contract MW) and fill
    ((delivered + merchant MW) / (plant output x n_plants)); meta["idle_plants"] counts the plants of rows whose fill is
    below IDLE_FILL."""
    if lens not in ("platform", "public_min_support"):
        raise ValueError(f"solve_platform handles lenses platform and public_min_support, not {lens!r}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, not {objective!r}")
    if objective != "npv" and lens != "public_min_support":
        raise ValueError(f"objective {objective} needs lens public_min_support")
    if objective == "min_presunset_support" and data.criterion.sunset_year is None:
        raise ValueError("objective min_presunset_support needs lens public_min_support and a sunset year")
    if window_start is not None and (lens != "public_min_support" or int(window_start) not in window_starts(data)):
        raise ValueError(f"window_start {window_start} is not a criterion window start of lens public_min_support")
    if (objective_from_year is not None or tie_break_year is not None) and lens != "platform":
        raise ValueError("objective_from_year and tie_break_year apply to lens platform (the market's year solves)")
    if solution_limit is not None and objective != "npv":
        raise ValueError("solution_limit applies to the npv objective")
    if not isolver.gurobi_available():
        raise RuntimeError(f"Gurobi is required: {isolver.gurobi_reason()}")
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    ix = _index(data, scale)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("smr_commercialization", env=env) as m:
            v = _build(m, data, ix, lens, objective, window_start, objective_from_year, fix)
            m.Params.Threads = int(threads)
            m.Params.MIPGap = float(mip_gap)
            m.Params.TimeLimit = float(time_limit)
            if cutoff is not None:
                m.Params.Cutoff = float(cutoff) / scale
            if solution_limit is not None:           # feasibility checks: stop at the first plan
                m.Params.SolutionLimit = int(solution_limit)
            m.update()
            meta = dict(n_vars=m.NumVars, n_constrs=m.NumConstrs, n_int=m.NumIntVars, gurobi=".".join(map(str, gp.gurobi.version())),
                        scale=scale)
            status = _optimize(m)
            if cutoff is not None and status == "infeasible":
                status = "cutoff"           # presolve can prove that no plan beats the cutoff and report it infeasible
            cut = float(cutoff) / scale if cutoff is not None and status == "cutoff" else None   # proven: no plan beats it
            cut2 = None                     # stage 2's cutoff (model units) for a start that ties stage 1
            if v.first is not None:
                keys, v1, b1 = STAGE1_KEYS[objective], (m.ObjVal if m.SolCount else None), (_bound(m) if cut is None else cut)
                meta.update({keys[0]: None if v1 is None else v1 * scale, keys[1]: None if b1 is None else b1 * scale, keys[2]: status,
                             keys[3]: _mipgap(m) if v1 is not None else None, "stage1_wall_s": time.perf_counter() - t0})
                if v1 is not None:
                    tie = stage2_cutoff is not None and v1 * scale >= stage2_cutoff[0] - max(1e-6 * scale, 1e-6 * abs(stage2_cutoff[0]))
                    cut2 = float(stage2_cutoff[1]) / scale if tie else None
                    status2 = _lexicographic(m, v.first <= v1 + max(1e-6, 1e-6 * abs(v1)), "lexicographic", v.total,
                                             GRB.INFINITY if cut2 is None else cut2, time_limit, m.getAttr("X", m.getVars()))
                    meta["stage2_status"] = status2 = "cutoff" if tie and status2 == "infeasible" else status2
                    status = status if status != "optimal" else status2
            if m.SolCount == 0:
                # stage 2 under the tie cutoff drops its start (worse than the cutoff), so it can end without a plan: its
                # bound is Gurobi's when it stopped (at or above the cutoff), the cutoff when it was cut off
                s2 = meta.get("stage2_status")
                b = ((_bound(m) if cut is None else cut) if v.first is None
                     else _bound(m) if s2 == "time_limit" else cut2 if s2 == "cutoff" else None)
                return _empty(lens, status, time.perf_counter() - t0, meta, None if b is None else b * scale)
            value, b, gap_rel, X = m.ObjVal, _bound(m), _mipgap(m), None
            tb = None if tie_break_year is None else int(tie_break_year)
            if tb is not None and v.first is None and ix.contracts_in_year.get(tb) and status in ("optimal", "time_limit"):
                X = m.getAttr("X", m.getVars())
                if any(round(X[v.n[i].index]) > 0.5 for i in ix.plants_in_year[tb]):   # no plant, no contract to choose
                    for i in ix.plants_in_year[tb]:
                        v.n[i].LB = v.n[i].UB = float(round(X[v.n[i].index]))
                    cj = ix.contracts_in_year[tb]
                    arr = ix.contracts.segment_id.map(data.segments.set_index("segment_id").arrival_year).to_numpy(float)
                    top = float(arr[cj].max()) + 1.0
                    meta["tie_break_status"] = tie = _lexicographic(
                        m, v.priced >= value - max(1e-9, 1e-9 * abs(value)), "tie_value",
                        gp.quicksum((top - arr[j]) * v.x[j] for j in cj), GRB.INFINITY, time_limit, X)
                    if m.SolCount and tie in ("optimal", "time_limit"):
                        X, value = m.getAttr("X", m.getVars()), v.priced.getValue()   # else keep the NPV stage's plan
            get = (lambda vs: [X[w.index] for w in vs]) if X is not None else (lambda vs: m.getAttr("X", vs))
            nv = np.round(np.array(get([v.n[i] for i in range(len(ix.plants))]), dtype=float))
            # clip contracts and merchant sales to the rounded plants, so no tolerance sliver survives into the ledgers
            xv, uv = clip_to_plants(nv, get([v.x[j] for j in range(len(ix.contracts))]), get([v.u[i] for i in range(len(ix.plants))]),
                                    ix.rowp, ix.hair, ix.out, ix.share, ix.pmode, tol=LEDGER_TOL_MW)
            built, signed, sold, learning, cohorts, meta["idle_plants"] = _ledgers(data, ix, nv, xv, uv, scale)
            npv = {int(y): float(c) for y, c in zip(cohorts.year, cohorts.npv_pv_usd)} if len(cohorts) else {}
            meta["ledger_npv_usd"] = float(sum(npv.values()))
            ts = data.criterion.sunset_year
            if lens == "public_min_support":
                meta["window_start"] = next((int(s) for s in v.starts if v.z[s].X > 0.5), None)
                meta["presunset_support_usd"] = sum(max(0.0, -c) for y, c in npv.items() if ts is not None and y <= ts)
                if objective in GAP_BY_YEAR_KEYS:   # losses below the solver tolerance (1e-6 scale USD) are noise
                    meta[GAP_BY_YEAR_KEYS[objective]] = {y: -c for y, c in npv.items() if (ts is None or y > ts) and c < -1e-6 * scale}
            return Solution(lens, status, value * scale, None if b is None else b * scale, gap_rel, time.perf_counter() - t0,
                            built, signed, sold, learning, cohorts, meta)


def _better(a: Solution, b: Solution, objective: str, tol) -> bool:
    """Lexicographic comparison of two window starts: lower stage-1 value first (two-stage objectives), then higher NPV;
    differences within the solver tolerance keep the earlier start."""
    if objective in STAGE1_KEYS:
        k = STAGE1_KEYS[objective][0]
        va, vb = a.meta[k], b.meta[k]
        if abs(va - vb) > tol(vb):
            return va < vb
    return a.objective_usd > b.objective_usd + tol(b.objective_usd)


def _aggregate(statuses: list[str], unresolved: list[str]) -> str:
    if statuses and all(s == "infeasible" for s in statuses):
        return "infeasible"
    if not unresolved:
        return "optimal"
    return "time_limit" if all(s == "time_limit" for s in unresolved) else next(s for s in unresolved if s != "time_limit")


def solve_public_min_support(data: ModelData, *, objective: str = "npv", workers: int = 1, **solver_kw) -> Solution:
    """Lens public_min_support solved exactly by decomposing the floating criterion window: one sub-MILP per window start
    (``z`` fixed), each with a Gurobi cutoff at the best start so far (npv: its NPV; two-stage objectives: its stage-1
    value plus the tolerance, so ties reach stage 2, where a tie must beat the best NPV). Starts run latest first: later
    windows have more learning behind them, so they tend to be feasible and good, and their cutoff prunes the earlier,
    harder starts. ``workers`` > 1 solves every start at once in that many spawned processes (clamped so that workers x
    threads <= physical cores), without cutoffs because no start knows the others' values: the same answer, each start
    solved in full. Use it for a single run; inside a process fan-out over runs keep 1. Each start and stage has the
    solver's time limit.

    The best start wins: npv the highest NPV; two-stage objectives the lowest stage-1 value, then the highest NPV (ties
    within the tolerance keep the start solved first). Status: infeasible when every start is infeasible; optimal when
    no start can still beat the best (each is optimal, infeasible, cut off, or stopped with a bound that cannot); else
    the unresolved status (time_limit); meta["unresolved_starts"] lists the starts that could still beat the best.
    For npv, bound_usd is the largest bound of the starts that are not infeasible or cut off. For the two-stage
    objectives, bound_usd and mip_gap are the chosen start's stage-2 values, and the stage-1 meta keys hold the best
    stage-1 value, the smallest stage-1 bound of the starts not infeasible or cut off (0 for a start without one: every
    stage-1 objective is a sum of nonnegative variables), the stage-1 status and their relative gap. The stage-1 status
    is optimal when no unresolved start's stage-1 bound lies more than the tolerance below the best value: a start that
    can only tie stage 1 may still win stage 2, which the overall status reflects. ``meta["window_starts"]`` keeps each
    start's status, values, bounds and wall time; ``meta["window_start"]`` and the other meta keys are the chosen
    start's."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, not {objective!r}")
    starts = window_starts(data)
    if not starts:
        raise ValueError("no criterion window fits after the sunset year in the order horizon")
    t0 = time.perf_counter()
    scale = float(solver_kw.get("scale", 1e6))
    tol = lambda v: max(1e-6 * scale, 1e-6 * abs(v))  # noqa: E731
    keys = STAGE1_KEYS.get(objective)
    kw = dict(solver_kw, lens="public_min_support", objective=objective)
    order, best, runs = sorted(starts, reverse=True), None, {}
    n = isolver.check_parallelism(min(int(workers), len(starts)), int(solver_kw.get("threads", 1)), strict=False)[0]
    if n > 1:
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as pool:
            futures = {s: pool.submit(solve_platform, data, window_start=s, **kw) for s in order}
            runs = {s: f.result() for s, f in futures.items()}
    for s in order:
        if n == 1:
            cut, tie = None, None
            if best is not None and keys is None:
                cut = best.objective_usd
            elif best is not None:            # a start that only ties stage 1 must beat the best NPV in stage 2
                cut, tie = best.meta[keys[0]] + tol(best.meta[keys[0]]), (best.meta[keys[0]], best.objective_usd)
            runs[s] = solve_platform(data, window_start=s, cutoff=cut, stage2_cutoff=tie, **kw)
        sol = runs[s]
        if sol.objective_usd is not None and (best is None or _better(sol, best, objective, tol)):
            best = sol
    recs = {s: dict(status=r.status, objective_usd=r.objective_usd, bound_usd=r.bound_usd, wall_s=r.wall_s,
                    **({k: r.meta.get(k) for k in keys[:3]} if keys else {})) for s, r in sorted(runs.items())}
    live = [r for r in recs.values() if r["status"] not in ("infeasible", "cutoff")]
    if keys is None:
        def could_beat(r):
            return best is None or r["bound_usd"] is None or r["bound_usd"] > best.objective_usd + tol(best.objective_usd)
        bounds = [r["bound_usd"] for r in live]
        bound = max(bounds) if bounds and all(b is not None for b in bounds) else None
    else:
        v1 = None if best is None else best.meta[keys[0]]

        def could_beat(r):        # overall (stage 2 included): a start that can tie stage 1 may still win on NPV
            return v1 is None or r[keys[1]] is None or r[keys[1]] <= v1 + tol(v1)

        def lb1(r):               # stage-1 objectives are sums of variables >= 0, so 0 bounds every start
            return 0.0 if r[keys[1]] is None else max(0.0, r[keys[1]])

        def could_improve(r):     # stage 1 only: a start that can only tie cannot lower the stage-1 value
            return v1 is None or lb1(r) < v1 - tol(v1)
        lbs = [lb1(r) for r in recs.values() if r[keys[2]] not in ("infeasible", "cutoff")]
        lb = min(lbs) if lbs else None
        status1 = _aggregate([r[keys[2]] for r in recs.values()],
                             [r[keys[2]] for r in recs.values() if r[keys[2]] not in RESOLVED and could_improve(r)])
    undecided = [s for s, r in recs.items() if r["status"] not in RESOLVED and could_beat(r)]
    status = _aggregate([r["status"] for r in recs.values()], [recs[s]["status"] for s in undecided])
    wall = time.perf_counter() - t0
    if best is None:
        sol = _empty("public_min_support", status, wall, runs[starts[-1]].meta, bound if keys is None else None)
    else:
        sol = best
        sol.status, sol.wall_s = status, wall
        if keys is None:
            sol.bound_usd, sol.mip_gap = bound, _relgap(sol.objective_usd, bound)
    if keys is not None:
        sol.meta.update({keys[0]: v1, keys[1]: lb, keys[2]: status1, keys[3]: _relgap(v1, lb)})
    sol.meta.update(decomposed=True, window_workers=n, window_starts=recs, unresolved_starts=[int(s) for s in undecided])
    return sol

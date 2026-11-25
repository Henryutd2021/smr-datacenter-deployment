"""Gurobi-only solving for Pyomo models, gurobipy models and the planner's matrix engine.

``solve_pyomo`` solves a Pyomo model, ``solve`` an existing gurobipy model and
``solve_matrix`` the planner window's matrix engine (a model_backend
MatrixBackend) in process with gurobipy. Gurobi is the only solver: when it is
not installed, has no licence or rejects the model, these raise RuntimeError;
there is no fallback to another solver. Gap and time limits are set only when
supplied by the caller. Numerical methods and feasibility/integrality
tolerances are left at Gurobi's defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import isfinite

import numpy as np
from pyomo.core.base.var import VarData
from pyomo.environ import Objective, SolverFactory, Var, minimize
from pyomo.environ import value as pyomo_value
from pyomo.opt import SolutionStatus, SolverStatus, TerminationCondition

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:  # pragma: no cover
    gp = None
    GRB = None

_GUROBI_STATE: dict[str, bool | str] = {}

#: Window-solve settings used when ``model.solver`` omits a key. They equal the national settings in
#: config/integrated/base.yaml (a test keeps the two identical), so a configuration that leaves a key
#: out solves exactly like the production configuration instead of with looser or less robust settings.
PLANNER_SOLVER_DEFAULTS = {
    "name": "gurobi",
    "io": "lp",
    "threads": 0,
    "mip_gap": 1e-6,
    "mip_gap_abs_usd": 1e7,
    "time_limit_s": 3600,
    "license_min_days_remaining": 7,
}


def planner_solver_settings(configured: dict | None) -> dict:
    """``model.solver`` with every omitted window-solve key filled from ``PLANNER_SOLVER_DEFAULTS``."""
    return {**PLANNER_SOLVER_DEFAULTS, **(configured or {})}


def physical_cores() -> int:
    try:
        with open("/proc/cpuinfo") as fh:
            cores = {(m.get("physical id"), m.get("core id")) for m in _cpu_blocks(fh.read())}
        if cores:
            return len(cores)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def available_memory_gb() -> float:
    """Host/cgroup headroom in GiB; zero when memory cannot be established."""
    from .resources import available_memory_gb as effective_memory

    return effective_memory()


def _cpu_blocks(text: str) -> list[dict]:
    out = []
    for block in text.strip().split("\n\n"):
        d = {}
        for line in block.split("\n"):
            if ":" in line:
                k, v = line.split(":", 1)
                d[k.strip()] = v.strip()
        if d:
            out.append(d)
    return out


def gurobi_available(force: bool = False) -> bool:
    """True when gurobipy imports and a licensed environment can optimise a trivial model."""
    if gp is None:
        _GUROBI_STATE.update(available=False, reason="gurobipy not importable")
        return False
    if not force and "available" in _GUROBI_STATE:
        return bool(_GUROBI_STATE["available"])
    try:
        with gp.Env(params={"OutputFlag": 0, "Threads": 1}) as env, gp.Model("licence_probe", env=env) as model:
            x = model.addVar(lb=0.0, ub=1.0, obj=1.0, vtype=GRB.INTEGER)
            model.setObjective(x, GRB.MAXIMIZE)
            model.optimize()
            if model.Status != GRB.OPTIMAL or abs(x.X - 1.0) >= 1e-9:
                raise RuntimeError(f"Gurobi availability probe failed with status {model.Status}")
    except Exception as exc:
        if not _gurobi_unavailable_error(exc):
            raise
        _GUROBI_STATE.update(available=False, reason=f"{type(exc).__name__}: {exc}")
        return False
    _GUROBI_STATE.update(available=True, reason="ok")
    return True


def _gurobi_unavailable_error(exc: Exception) -> bool:
    return isinstance(exc, (ImportError, ModuleNotFoundError)) or (
        gp is not None
        and isinstance(exc, gp.GurobiError)
        and exc.errno in {GRB.Error.NO_LICENSE, GRB.Error.SIZE_LIMIT_EXCEEDED}
    )


def gurobi_reason() -> str:
    gurobi_available()
    return str(_GUROBI_STATE.get("reason", ""))


def _require_gurobi(name: str = "gurobi") -> None:
    """Raise unless ``name`` is ``gurobi`` and a licensed Gurobi is available: there is no other solver."""
    if name != "gurobi":
        raise ValueError(f"solver.name {name!r} is not supported; Gurobi is the only solver")
    if not gurobi_available():
        raise RuntimeError(f"Gurobi unavailable ({gurobi_reason()}); Gurobi is the only solver, there is no fallback")


def _license_file_paths() -> tuple[str | None, str]:
    return os.environ.get("GRB_LICENSE_FILE"), os.path.expanduser("~/gurobi.lic")


def license_expiration() -> str | None:
    """Expiry date (ISO ``YYYY-MM-DD``) of the Gurobi licence file, or None when it cannot be read.

    Reads ``GRB_LICENSE_FILE`` or ``~/gurobi.lic``; a licence without an EXPIRATION line (e.g. a WLS
    token file) returns None. This is a static check of the file, not a query of the licence server."""
    for path in _license_file_paths():
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path) as fh:
                for line in fh:
                    if line.strip().upper().startswith("EXPIRATION="):
                        return line.strip().split("=", 1)[1].strip() or None
        except OSError:
            continue
    return None


_LICENSE_HORIZON_CHECKED: dict[float, tuple[tuple, tuple[str | None, float | None]]] = {}


def _license_horizon_state() -> tuple:
    """Date and file identity/metadata only; licence contents never enter the cache key."""
    from datetime import date

    files = []
    for path in _license_file_paths():
        try:
            stat = os.stat(path) if path else None
        except OSError:
            stat = None
        files.append((path, None if stat is None else (
            stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            stat.st_mode, stat.st_uid, stat.st_gid,
        )))
    return date.today(), tuple(files)


def ensure_license_horizon(min_days: float) -> tuple[str | None, float | None]:
    """Reuse a horizon check only while the date and candidate licence files are unchanged.

    Every window calls this helper. Renewal, replacement, creation/removal, a different
    GRB_LICENSE_FILE, or crossing midnight therefore triggers the existing static check.
    Missing/unknown expiry retains ``check_license_horizon``'s behavior.
    """
    key = float(min_days)
    state = _license_horizon_state()
    cached = _LICENSE_HORIZON_CHECKED.get(key)
    if cached is None or cached[0] != state:
        _LICENSE_HORIZON_CHECKED[key] = state, check_license_horizon(key)
    return _LICENSE_HORIZON_CHECKED[key][1]


def check_license_horizon(min_days: float) -> tuple[str | None, float | None]:
    """Days until the Gurobi licence expires; raises when fewer than ``min_days`` remain.

    Returns ``(expiration, days_left)``; ``(None, None)`` when no expiry is recorded. Runs that take
    weeks must not start on a licence that ends before they finish and then fail part-way."""
    from datetime import date

    expiration = license_expiration()
    if expiration is None:
        return None, None
    try:
        days_left = (date.fromisoformat(expiration) - date.today()).days
    except ValueError:
        return expiration, None
    if days_left < float(min_days):
        raise RuntimeError(f"Gurobi licence expires on {expiration} ({days_left} days left), less than the "
                           f"required {min_days} days; renew it or lower solver.license_min_days_remaining")
    return expiration, float(days_left)


@dataclass
class SolveResult:
    backend: str
    status: str
    objective: float | None
    n_solutions: int
    mip_gap: float | None
    values: dict[str, float] = field(default_factory=dict)


def _save_result(model, result: SolveResult) -> SolveResult:
    model._solve_result = result
    return result


def solve_pyomo(
    model, *, mip_gap: float | None = None, time_limit: float | None = None,
    threads: int | None = None, solver_io: str = "python", mip_gap_abs: float | None = None,
    name: str = "gurobi", gurobi_params: dict | None = None,
) -> SolveResult:
    """Solve a Pyomo model with Gurobi, loading only a valid incumbent.

    ``n_solutions == 0`` means no incumbent; nonfixed values are then cleared
    to prevent stale reads. Read loaded Pyomo variables normally, or use
    ``value(var, result=result)`` for an explicit snapshot. A time limit can
    still return a feasible incumbent. Gurobi is the only solver: ``name`` must
    be ``gurobi``, and a missing or unlicensed Gurobi raises RuntimeError. A
    small licence probe cannot prove a size-limited licence supports this
    model, so NO_LICENSE/SIZE_LIMIT_EXCEEDED on the actual solve also raise
    RuntimeError; such failures do not globally mark Gurobi unavailable.
    ``solver_io`` selects the Gurobi transport: ``python`` (gurobi_direct, in
    memory) or ``lp`` (LP file with full double precision). The direct transport
    segfaulted on the 22 M-variable national model; the LP
    transport solved it to the same objective and is the national default.
    ``mip_gap_abs`` is the absolute gap in the model's objective units (the
    planner scales its objective to millions of dollars).
    ``gurobi_params`` are extra Gurobi options (e.g. ``{"Method": 2}``) forwarded
    verbatim, set before ``mip_gap``/``time_limit``/``threads``/``mip_gap_abs``
    so those four still win on a name clash.
    """
    model._solve_result = None
    _require_gurobi(name)
    try:
        result = _solve_pyomo_backend(
            model, mip_gap=mip_gap, time_limit=time_limit, threads=threads, solver_io=solver_io,
            mip_gap_abs=mip_gap_abs, gurobi_params=gurobi_params,
        )
    except Exception as exc:
        if not _gurobi_unavailable_error(exc):
            raise
        raise RuntimeError(f"Gurobi rejected the solve ({exc}); Gurobi is the only solver, there is no fallback") from exc
    return _save_result(model, result)


def _solve_pyomo_backend(model, *, mip_gap, time_limit, threads, solver_io="python", mip_gap_abs=None,
                         gurobi_params=None):
    if solver_io == "lp":
        kwargs = {"solver_io": "lp"}
    elif solver_io == "python":
        kwargs = {"solver_io": "python", "manage_env": True}
    else:
        raise ValueError(f"unknown Gurobi solver_io {solver_io!r}; expected 'python' or 'lp'")
    solver = SolverFactory("gurobi", **kwargs)
    try:
        if not solver.available(exception_flag=False):
            raise RuntimeError(f"Pyomo's Gurobi interface (solver_io={solver_io!r}) is unavailable; "
                               "Gurobi is the only solver, there is no fallback")
        # Set first so the four standard options below win on a name clash (e.g. an explicit
        # threads= always beats a stray Threads in gurobi_params).
        for opt_name, opt_value in (gurobi_params or {}).items():
            solver.options[opt_name] = opt_value
        for name, setting in zip(("MIPGap", "TimeLimit", "Threads", "MIPGapAbs"), (mip_gap, time_limit, threads, mip_gap_abs)):
            if setting is not None:
                solver.options[name] = int(setting) if name == "Threads" else float(setting)
        results = solver.solve(model, load_solutions=False)
        return _pyomo_result(model, "gurobi", results)
    finally:
        close = getattr(solver, "close", None)
        if close is not None:
            close()


def _pyomo_result(model, backend, results) -> SolveResult:
    termination = results.solver.termination_condition
    status = {
        TerminationCondition.optimal: "optimal",
        TerminationCondition.maxTimeLimit: "time_limit",
        TerminationCondition.infeasible: "infeasible",
        TerminationCondition.infeasibleOrUnbounded: "inf_or_unbd",
        TerminationCondition.unbounded: "unbounded",
    }.get(termination, str(termination))
    valid_statuses = {
        SolutionStatus.optimal, SolutionStatus.feasible,
        SolutionStatus.bestSoFar, SolutionStatus.stoppedByLimit,
    }
    # Gurobi's Pyomo plugin can return an empty solution record without an
    # incumbent. A termination condition or a preinitialised value is not proof.
    has_incumbent = (
        status not in {"infeasible", "inf_or_unbd", "unbounded"}
        and results.solver.status != SolverStatus.error
        and len(results.solution) > 0
        and results.solution(0).status in valid_statuses
        and (bool(results.solution(0).variable) or results.problem.number_of_solutions == 1)
    )
    variables = list(model.component_data_objects(Var, active=True))
    if not has_incumbent:
        for var in variables:
            if not var.fixed:
                var.set_value(None)
        return SolveResult(backend, status, None, 0, None)
    results_count = len(results.solution)
    model.solutions.load_from(results)
    values = {
        var.name: float(var.value) for var in variables
        if var.value is not None and (var.fixed or not var.stale)
    }
    objective = next(model.component_data_objects(Objective, active=True), None)
    obj = float(pyomo_value(objective)) if objective is not None else None
    if (obj is not None and not isfinite(obj)) or any(not isfinite(v) for v in values.values()):
        raise ValueError("Solver returned a nonfinite incumbent")
    gap = None
    if obj is not None and any(var.is_integer() and not var.fixed for var in variables):
        bound = results.problem.lower_bound if objective.sense == minimize else results.problem.upper_bound
        if bound is not None and isfinite(float(bound)):
            difference = abs(obj - float(bound))
            gap = difference / abs(obj) if obj else (0.0 if difference == 0 else float("inf"))
    return SolveResult(backend, status, obj, results_count, gap, values)


def _gurobi_status(model) -> str:
    """The SolveResult status of an optimised gurobipy model (``solve`` and ``solve_matrix``): the name of the five
    statuses the callers act on, else Gurobi's numeric status code as a string."""
    return {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit", GRB.INFEASIBLE: "infeasible", GRB.INF_OR_UNBD: "inf_or_unbd",
            GRB.UNBOUNDED: "unbounded"}.get(model.Status, str(model.Status))


def solve_matrix(
    backend, *, mip_gap: float | None = None, time_limit: float | None = None, threads: int | None = None,
    mip_gap_abs: float | None = None, name: str = "gurobi", gurobi_params: dict | None = None,
) -> SolveResult:
    """Solve a ``model_backend.MatrixBackend`` (the planner's matrix engine) in process with gurobipy.

    ``name`` must be ``gurobi`` (anything else is a ValueError), and an unavailable or licence-rejecting Gurobi
    raises RuntimeError: Gurobi is the only solver. The model is built by ``backend.build_gurobi`` in its own
    environment with Gurobi's log off, as
    the pyomo engine's solves run without output (``gurobi_params={"OutputFlag": 1}`` shows it); ``gurobi_params``
    are set first and verbatim, then ``MIPGap``, ``TimeLimit``, ``Threads`` and ``MIPGapAbs`` when given, so those
    four win on a name clash, as in ``solve_pyomo``. The status mapping is ``solve``'s. Any previously loaded
    solution is dropped before the solve; with an incumbent (``SolCount > 0``, also at a time limit) its values are
    loaded into the backend, where ``backend.value()`` reads them (``values`` stays empty), the objective is
    Gurobi's ``ObjVal`` in model units and ``mip_gap`` is ``MIPGap`` for a MIP, None for an LP. Without one,
    ``n_solutions == 0`` and nothing is loaded. The gurobipy model and its environment are disposed before
    returning, so the next window's memory is free. The licence horizon is the caller's check
    (``ensure_license_horizon``), as for ``solve_pyomo``.
    """
    backend.clear_solution()
    _require_gurobi(name)
    env = model = None
    try:
        env = gp.Env(params={"OutputFlag": 0})
        model = backend.build_gurobi(env=env)
        for opt_name, opt_value in (gurobi_params or {}).items():
            model.setParam(opt_name, opt_value)
        for opt_name, setting in (("MIPGap", mip_gap), ("TimeLimit", time_limit), ("Threads", threads),
                                  ("MIPGapAbs", mip_gap_abs)):
            if setting is not None:
                model.setParam(opt_name, int(setting) if opt_name == "Threads" else float(setting))
        model.optimize()
        status = _gurobi_status(model)
        if not model.SolCount:
            return SolveResult("gurobi", status, None, 0, None)
        backend.load_solution(np.asarray(model.X, dtype=np.float64))
        return SolveResult("gurobi", status, float(model.ObjVal), int(model.SolCount),
                           float(model.MIPGap) if model.IsMIP else None)
    except Exception as exc:
        if not _gurobi_unavailable_error(exc):
            raise
        raise RuntimeError(f"Gurobi rejected the matrix-engine solve ({exc}); Gurobi is the only solver, "
                           "there is no fallback") from exc
    finally:
        if model is not None:
            model.dispose()
        if env is not None:
            env.dispose()


def solve(model, *, mip_gap: float | None = None, time_limit: float | None = None, threads: int | None = None) -> SolveResult:
    """Optimise a gurobipy model; an unavailable or licence-rejecting Gurobi raises RuntimeError."""
    model._solve_result = None
    _require_gurobi()
    try:
        if mip_gap is not None:
            model.Params.MIPGap = float(mip_gap)
        if time_limit is not None:
            model.Params.TimeLimit = float(time_limit)
        if threads is not None:
            model.Params.Threads = int(threads)
        model.optimize()
    except Exception as exc:
        if not _gurobi_unavailable_error(exc):
            raise
        raise RuntimeError(f"Gurobi rejected the solve ({exc}); Gurobi is the only solver, there is no fallback") from exc
    status = _gurobi_status(model)
    obj = float(model.ObjVal) if model.SolCount else None
    gap = float(model.MIPGap) if (model.SolCount and model.IsMIP) else None
    values = {var.VarName: float(var.X) for var in model.getVars()} if model.SolCount else {}
    return _save_result(model, SolveResult("gurobi", status, obj, int(model.SolCount), gap, values))


def value(var, model=None, *, result: SolveResult | None = None) -> float:
    """Read a variable, optionally through an explicit model/result snapshot.

    Gurobi variables do not expose their owning model; pass ``model=model`` or
    ``result=result`` to read the recorded result. A missing mapped value is an
    error, never an implicit zero. Native Gurobi and loaded Pyomo values work directly.
    """
    is_pyomo = isinstance(var, VarData)
    if is_pyomo and model is None:
        model = var.model()
    name = var.name if is_pyomo else var.VarName
    if result is None and model is not None and hasattr(model, "_solve_result"):
        result = model._solve_result
        if result is None:
            raise ValueError("No current solver result or valid incumbent")
    if result is not None:
        if result.n_solutions == 0:
            raise ValueError("Solver returned no valid incumbent solution")
        return float(result.values[name])
    return float(pyomo_value(var)) if is_pyomo else float(var.X)


def check_parallelism(workers: int, threads_per_worker: int, *, strict: bool = True) -> tuple[int, int]:
    """Workers x threads must not exceed the physical cores (no oversubscription); clamp or raise."""
    cores = physical_cores()
    workers, threads = max(int(workers), 1), max(int(threads_per_worker), 1)
    if workers * threads > cores:
        if strict:
            raise ValueError(f"workers ({workers}) x threads ({threads}) = {workers * threads} exceeds the {cores} physical cores")
        workers = max(1, cores // threads)
    return workers, threads


def size_fan_out(workers: int, *, memory_gb_per_worker: float | None = None, threads: int | None = None,
                 memory_fraction: float = 0.8, reserve_gb: float = 0.0,
                 memory_limit_gb: float | None = None, solves_per_worker: int = 1) -> tuple[int, int]:
    """Size a process fan-out: workers x concurrent solves x threads <= physical cores and
    the aggregate estimate fits both the host/cgroup fraction and absolute reserve.

    Estimates are provisional admission budgets, not measured peak guarantees.
    ``threads=None`` gives every concurrent solve an equal share of the physical cores.
    ``memory_gb_per_worker`` covers the whole run including any counterfactual child.
    Unknown or insufficient memory refuses admission when an estimate is supplied.
    """
    from .resources import current_guard, memory_budget, process_tree_rss_gb

    cores = physical_cores()
    for label, count in (("workers", workers), ("threads", threads), ("solves_per_worker", solves_per_worker)):
        if count is not None and (isinstance(count, bool) or not isfinite(float(count)) or float(count) <= 0 or not float(count).is_integer()):
            raise ValueError(f"{label} must be a positive integer")
    workers = int(workers)
    solves_per_worker = int(solves_per_worker)
    if solves_per_worker > cores or (threads is not None and threads * solves_per_worker > cores):
        raise ValueError(f"concurrent solves ({solves_per_worker}) x threads ({threads or 1}) exceed physical cores ({cores})")
    memory_budget(1, fraction=memory_fraction, reserve_gb=reserve_gb)
    guard = current_guard()
    if memory_limit_gb is None and guard is not None:
        memory_limit_gb = guard.limit
    if memory_limit_gb is not None:
        memory_limit_gb = float(memory_limit_gb)
        if not isfinite(memory_limit_gb) or memory_limit_gb <= 0:
            raise ValueError("memory_limit_gb must be finite and positive")
    if memory_gb_per_worker is not None:
        estimate = float(memory_gb_per_worker)
        if not isfinite(estimate) or estimate <= 0:
            raise ValueError("memory_gb_per_worker must be finite and positive")
        budget = memory_budget(available_memory_gb(), fraction=memory_fraction, reserve_gb=reserve_gb)
        if memory_limit_gb is not None:
            budget = min(budget, max(0.0, memory_limit_gb - process_tree_rss_gb()))
        by_memory = int(budget // estimate)
        if by_memory < 1:
            raise ValueError(f"insufficient memory: one worker needs {estimate:.2f} GiB, safe budget is {budget:.2f} GiB")
        workers = min(workers, by_memory)
    if threads is None:
        workers = min(workers, cores // solves_per_worker)
        return workers, max(1, cores // (workers * solves_per_worker))
    return min(workers, cores // (int(threads) * solves_per_worker)), int(threads)


def concurrent_window_solves(model: dict) -> int:
    """Conservative admission count; separable runs may use fewer solves after certification."""
    return 2 if (model.get("parallel_counterfactual", False)
                 and model.get("smr_allowed", True)
                 and model.get("supply_paths", {}).get("enabled", False)) else 1


def suppress_core_dumps() -> None:
    """Keep a crashing 100+ GB model process from dumping core to the disk; inherited by spawned workers.

    RLIMIT_CORE = 1 is the kernel's sentinel that also aborts core dumps piped to apport (a segfault of the
    national model can otherwise leave a 100+ GB core file and tens of GB in /var/crash).
    """
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    limit = 1 if hard == resource.RLIM_INFINITY or hard >= 1 else hard
    resource.setrlimit(resource.RLIMIT_CORE, (limit, hard))

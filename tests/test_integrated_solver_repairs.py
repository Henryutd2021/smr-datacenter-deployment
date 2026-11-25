"""Gurobi-only solving, portable modelling, and incumbent extraction regressions."""

import json
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.core.expr.symbol_map import SymbolMap
from pyomo.opt import SolutionStatus, SolverResults, SolverStatus, TerminationCondition

from smr_dc_learning.integrated import solver as sv


def tiny_model():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, 5))
    model.y = pyo.Var(domain=pyo.NonNegativeReals, bounds=(0, 5))
    model.demand = pyo.Constraint(expr=model.x + model.y >= 2)
    model.obj = pyo.Objective(expr=model.x + 3 * model.y + 7)
    return model


def portable_solve(model, **kwargs):
    assert hasattr(sv, "solve_pyomo"), "V15 requires a portable Pyomo solve entry"
    return sv.solve_pyomo(model, **kwargs)


def assert_tiny_solution(model, result):
    assert result.status == "optimal"
    assert result.n_solutions >= 1
    assert result.objective == pytest.approx(9)
    assert pyo.value(model.x) == pytest.approx(2)
    assert pyo.value(model.y) == pytest.approx(0)
    assert sv.value(model.x, result=result) == pytest.approx(2)
    assert sv.value(model.x, model=model) == pytest.approx(2)
    assert sv.value(model.x) == pytest.approx(2)
    assert result.mip_gap == pytest.approx(0)


def test_real_gurobi_solve_and_native_model_parity(gurobi):
    model = tiny_model()
    result = portable_solve(model, threads=1)
    assert result.backend == "gurobi"
    assert_tiny_solution(model, result)
    with sv.gp.Env(params={"OutputFlag": 0}) as env, sv.gp.Model(env=env) as native:
        x = native.addVar(vtype=sv.GRB.INTEGER, lb=0, ub=5, name="x")
        y = native.addVar(lb=0, ub=5, name="y")
        native.addConstr(x + y >= 2)
        native.setObjective(x + 3 * y + 7)
        native_result = sv.solve(native, threads=1)
        assert native_result.backend == "gurobi"
        assert native_result.objective == pytest.approx(result.objective)
        assert sv.value(x) == pytest.approx(2)
        assert sv.value(x, result=native_result) == pytest.approx(2)


@pytest.mark.parametrize("missing", ["installation", "license"])
def test_pyomo_raises_when_gurobi_is_unavailable(monkeypatch, missing):
    if missing == "installation":
        monkeypatch.setattr(sv, "gp", None)
        monkeypatch.setattr(sv, "GRB", None)
        monkeypatch.setattr(sv, "_GUROBI_STATE", {})
    else:
        monkeypatch.setattr(sv, "gurobi_available", lambda: False)
    factories = inject_backend(monkeypatch, PyomoBackend())
    with pytest.raises(RuntimeError, match="Gurobi unavailable"):
        portable_solve(tiny_model(), threads=1, mip_gap=0.001, time_limit=30)
    assert factories == []


def pyomo_reply(model, termination, incumbent):
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = termination
    if incumbent:
        solution = result.solution.add()
        solution.status = (
            SolutionStatus.optimal
            if termination == TerminationCondition.optimal
            else SolutionStatus.stoppedByLimit
        )
        solution.variable = {"x": {"Value": 2.0}, "y": {"Value": 0.0}}
        symbols = SymbolMap()
        symbols.addSymbol(model.x, "x")
        symbols.addSymbol(model.y, "y")
        result._smap = symbols
        result.problem.lower_bound = 8.0
        result.problem.upper_bound = 9.0
    return result


class PyomoBackend:
    def __init__(self, *, error=None, available=True, termination=None, incumbent=True):
        self.error = error
        self.is_available = available
        self.termination = termination or TerminationCondition.optimal
        self.incumbent = incumbent
        self.options = {}
        self.calls = []
        self.closed = False

    def available(self, exception_flag=True):
        return self.is_available

    def solve(self, model, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        assert kwargs["load_solutions"] is False
        return pyomo_reply(model, self.termination, self.incumbent)

    def close(self):
        self.closed = True


def inject_backend(monkeypatch, gurobi):
    factories = []

    def factory(name, **kwargs):
        factories.append(name)
        assert name == "gurobi"
        return gurobi

    monkeypatch.setattr(sv, "SolverFactory", factory, raising=False)
    return factories


@pytest.mark.parametrize("requested", [False, True])
def test_only_caller_gap_time_and_threads_reach_gurobi(monkeypatch, requested):
    monkeypatch.setattr(sv, "gurobi_available", lambda: True)
    gurobi = PyomoBackend()
    factories = inject_backend(monkeypatch, gurobi)
    kwargs = {"mip_gap": 0.031, "time_limit": 11, "threads": 2} if requested else {}
    result = portable_solve(tiny_model(), **kwargs)
    assert gurobi.options == ({"MIPGap": 0.031, "TimeLimit": 11.0, "Threads": 2} if requested else {})
    assert factories == ["gurobi"]
    assert result.objective == pytest.approx(9)


@pytest.mark.parametrize("code", [10009, 10010])
def test_model_specific_license_failure_raises_without_poisoning_probe(monkeypatch, code):
    gp = pytest.importorskip("gurobipy")
    monkeypatch.setattr(sv, "gurobi_available", lambda: True)
    gurobi = PyomoBackend(error=gp.GurobiError(code, "Injected license limitation"))
    factories = inject_backend(monkeypatch, gurobi)
    with pytest.raises(RuntimeError, match="Gurobi rejected the solve"):
        portable_solve(tiny_model(), threads=1)
    assert factories == ["gurobi"]
    assert gurobi.closed
    assert sv.gurobi_available()


def test_pyomo_adapter_unavailable_after_probe_raises(monkeypatch):
    monkeypatch.setattr(sv, "gurobi_available", lambda: True)
    gurobi = PyomoBackend(available=False)
    factories = inject_backend(monkeypatch, gurobi)
    with pytest.raises(RuntimeError, match="Gurobi interface .* is unavailable"):
        portable_solve(tiny_model())
    assert factories == ["gurobi"]
    assert gurobi.closed


@pytest.mark.parametrize("error", [ValueError("invalid model"), RuntimeError("numerical failure")])
def test_non_license_solver_exceptions_propagate_unchanged(monkeypatch, error):
    monkeypatch.setattr(sv, "gurobi_available", lambda: True)
    factories = inject_backend(monkeypatch, PyomoBackend(error=error))
    with pytest.raises(type(error), match=str(error)):
        portable_solve(tiny_model())
    assert factories == ["gurobi"]


@pytest.mark.parametrize(
    ("termination", "incumbent", "status"),
    [
        (TerminationCondition.infeasible, False, "infeasible"),
        (TerminationCondition.maxTimeLimit, False, "time_limit"),
        (TerminationCondition.maxTimeLimit, True, "time_limit"),
    ],
)
def test_pyomo_status_and_valid_incumbent(monkeypatch, termination, incumbent, status):
    monkeypatch.setattr(sv, "gurobi_available", lambda: True)
    backend = PyomoBackend(termination=termination, incumbent=incumbent)
    factories = inject_backend(monkeypatch, backend)
    model = tiny_model()
    model.x.set_value(4)
    result = portable_solve(model)
    assert factories == ["gurobi"]
    assert result.status == status
    assert result.n_solutions == int(incumbent)
    if incumbent:
        assert result.objective == pytest.approx(9)
        assert result.mip_gap == pytest.approx(1 / 9)
        assert sv.value(model.x, result=result) == pytest.approx(2)
    else:
        assert result.objective is None
        assert result.mip_gap is None
        assert model.x.value is None
        with pytest.raises(ValueError, match=r"(?i)(incumbent|solution)"):
            sv.value(model.x, model=model)


def test_real_pyomo_infeasible_resolve_clears_previous_incumbent(gurobi):
    model = tiny_model()
    first = portable_solve(model, threads=1)
    assert first.n_solutions >= 1
    model.impossible = pyo.Constraint(expr=model.x + model.y <= 1)
    result = portable_solve(model, threads=1)
    assert result.backend == first.backend
    assert result.status == "infeasible"
    assert result.n_solutions == 0
    assert result.objective is None
    assert model.x.value is None
    with pytest.raises(ValueError, match=r"(?i)(incumbent|solution)"):
        sv.value(model.x, result=result)


def test_explicit_mapping_never_substitutes_zero_for_missing_variable():
    var = SimpleNamespace(VarName="absent", X=99.0)
    result = sv.SolveResult("gurobi", "optimal", 9.0, 1, None, {"other": 2.0})
    with pytest.raises(KeyError):
        sv.value(var, result=result)


@pytest.fixture
def native_model():
    if not sv.gurobi_available():
        pytest.skip("The compatibility test needs a constructible Gurobi model")
    with sv.gp.Env(params={"OutputFlag": 0}) as env, sv.gp.Model(env=env) as model:
        x = model.addVar(lb=0, ub=5, name="x", vtype=sv.GRB.INTEGER)
        model.addConstr(x >= 2)
        model.setObjective(x + 7)
        model.update()
        yield model, x


def test_real_native_solve_reads_values_with_explicit_mapping(native_model):
    model, x = native_model
    result = sv.solve(model, threads=1)
    assert result.backend == "gurobi"
    assert result.objective == pytest.approx(9)
    assert sv.value(x, result=result) == pytest.approx(2)
    assert sv.value(x, model=model) == pytest.approx(2)


@pytest.mark.parametrize("code", [10009, 10010])
def test_native_license_exception_raises(monkeypatch, code):
    gp = pytest.importorskip("gurobipy")
    monkeypatch.setattr(sv, "gurobi_available", lambda: True)

    def fail():
        raise gp.GurobiError(code, "Injected unavailable license")

    model = SimpleNamespace(Params=SimpleNamespace(), optimize=fail)
    with pytest.raises(RuntimeError, match="Gurobi rejected the solve"):
        sv.solve(model, threads=2)


def test_missing_gurobipy_import_in_fresh_process_raises():
    script = textwrap.dedent("""
        import importlib.abc
        import sys

        class NoGurobi(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "gurobipy" or fullname.startswith("gurobipy."):
                    raise ModuleNotFoundError("Injected missing gurobipy installation")

        sys.meta_path.insert(0, NoGurobi())
        import pyomo.environ as pyo
        from smr_dc_learning.integrated import solver
        assert solver.gp is None
        model = pyo.ConcreteModel()
        model.x = pyo.Var(domain=pyo.NonNegativeIntegers)
        model.c = pyo.Constraint(expr=model.x >= 2)
        model.obj = pyo.Objective(expr=model.x + 7)
        try:
            solver.solve_pyomo(model, threads=1)
        except RuntimeError as exc:
            print(exc)
        else:
            raise SystemExit("solved without Gurobi")
    """)
    process = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "Gurobi unavailable (gurobipy not importable)" in process.stdout


@pytest.mark.parametrize("code", [10009, 10010, 10003])
def test_probe_cleans_up_and_only_license_errors_mark_unavailable(monkeypatch, code):
    gp = pytest.importorskip("gurobipy")
    closed = []

    @contextmanager
    def environment(**kwargs):
        try:
            yield object()
        finally:
            closed.append("environment")

    def fail():
        raise gp.GurobiError(code, "Injected probe error")

    @contextmanager
    def probe_model(*args, **kwargs):
        try:
            yield SimpleNamespace(
                addVar=lambda **kwargs: object(),
                setObjective=lambda *args: None,
                optimize=fail,
            )
        finally:
            closed.append("model")

    monkeypatch.setattr(sv, "_GUROBI_STATE", {})
    monkeypatch.setattr(
        sv, "gp", SimpleNamespace(Env=environment, Model=probe_model, GurobiError=gp.GurobiError)
    )
    if code == 10003:
        with pytest.raises(gp.GurobiError):
            sv.gurobi_available(force=True)
        assert "available" not in sv._GUROBI_STATE
    else:
        assert not sv.gurobi_available(force=True)
        assert "Injected probe error" in sv.gurobi_reason()
    assert closed == ["model", "environment"]


def test_real_pyomo_lp_maximization_and_result_snapshot(gurobi):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 2))
    model.obj = pyo.Objective(expr=2 * model.x - 7, sense=pyo.maximize)
    first = portable_solve(model, threads=1)
    assert first.objective == pytest.approx(-3)
    assert first.mip_gap is None
    model.x.setub(4)
    second = portable_solve(model, threads=1)
    assert second.objective == pytest.approx(1)
    assert sv.value(model.x, result=first) == pytest.approx(2)
    assert sv.value(model.x, result=second) == pytest.approx(4)
    assert sv.value(model.x, model=model) == pytest.approx(4)


def test_planner_solver_defaults_equal_the_national_configuration():
    """A configuration that omits a window-solve key must solve like the production configuration."""
    from pathlib import Path

    import yaml

    configured = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/integrated/base.yaml").read_text())["model"]["solver"]
    assert {key: configured[key] for key in sv.PLANNER_SOLVER_DEFAULTS} == sv.PLANNER_SOLVER_DEFAULTS
    assert sv.planner_solver_settings({"threads": 4})["io"] == "lp"
    assert sv.planner_solver_settings(None) == sv.PLANNER_SOLVER_DEFAULTS


def test_gurobi_params_are_forwarded_as_solver_options(monkeypatch):
    from smr_dc_learning.integrated import solver as sv
    seen = {}

    class FakeSolver:
        def __init__(self): self.options = {}
        def available(self, exception_flag=False): return True
        def solve(self, model, load_solutions=False):
            seen.update(self.options); raise RuntimeError("stop after options")
        def close(self): pass

    monkeypatch.setattr(sv, "SolverFactory", lambda *a, **k: FakeSolver())
    import pyomo.environ as pe
    m = pe.ConcreteModel(); m.x = pe.Var(); m.o = pe.Objective(expr=m.x)
    with pytest.raises(RuntimeError):
        sv._solve_pyomo_backend(m, mip_gap=None, time_limit=None, threads=4, solver_io="lp",
                                mip_gap_abs=None, gurobi_params={"Method": 2, "Threads": 99})
    assert seen["Method"] == 2 and seen["Threads"] == 4      # explicit settings win over gurobi_params


# ---------------------------------------------------------------------------------------------------------------
# solve_matrix: the matrix engine's in-process gurobipy solve (Gurobi only)
# ---------------------------------------------------------------------------------------------------------------
def matrix_model(integer):
    """min a + 3b + 2c + 7 s.t. a + b + c >= 2, a - c <= 1, 0 <= a, b, c <= 5: the LP optimum
    a = 1.5, c = 0.5 (9.5) and the integer optimum a = c = 1 (10) are both unique."""
    from smr_dc_learning.integrated import model_backend as mb

    m = mb.MatrixBackend("three")
    x = m.var("x", ["a", "b", "c"], ub=5.0, vtype="I" if integer else "C")
    m.add(x["a"] + x["b"] + x["c"] >= 2.0)
    m.add(x["a"] - x["c"] <= 1.0)
    m.objective(x["a"] + 3.0 * x["b"] + 2.0 * x["c"] + 7.0)
    return m, x


@pytest.fixture
def gurobi():
    if not sv.gurobi_available():
        pytest.skip("the matrix engine solves with Gurobi only")


@pytest.mark.parametrize("integer,objective,solution", [(False, 9.5, [1.5, 0.0, 0.5]), (True, 10.0, [1.0, 0.0, 1.0])])
def test_solve_matrix_optimises_in_process_and_loads_the_solution(gurobi, integer, objective, solution):
    m, x = matrix_model(integer)
    result = sv.solve_matrix(m, threads=1, mip_gap=1e-9, time_limit=30)
    assert (result.backend, result.status, result.values) == ("gurobi", "optimal", {})
    assert result.n_solutions >= 1
    assert result.objective == pytest.approx(objective)
    assert [m.value(x[k]) for k in "abc"] == pytest.approx(solution)       # loaded into the backend
    assert m.max_violation() <= 1e-9
    if integer:
        assert isinstance(result.mip_gap, float) and 0.0 <= result.mip_gap <= 1e-9
    else:
        assert result.mip_gap is None                                        # an LP has no MIP gap


def test_solve_matrix_without_incumbent_loads_nothing_and_drops_the_previous_solution(gurobi):
    m, x = matrix_model(False)
    assert sv.solve_matrix(m, threads=1).n_solutions >= 1
    m.add(x["a"] + x["b"] + x["c"] <= 1.0)                                    # contradicts a + b + c >= 2
    result = sv.solve_matrix(m, threads=1)
    assert (result.status, result.n_solutions, result.objective, result.mip_gap) == ("infeasible", 0, None, None)
    with pytest.raises(RuntimeError, match="no solution loaded"):
        m.value(x["a"])                                                      # never the first solve's values


class RecordingGurobiModel:
    """Stands in for the gurobipy model a MatrixBackend builds: records parameters and disposal and plays a
    given outcome; ObjVal, MIPGap and X raise without an incumbent, as gurobipy's attributes do."""

    def __init__(self, status, sol_count, *, is_mip=True, error=None):
        self.Status, self.SolCount, self.IsMIP = status, sol_count, int(is_mip)
        self.error, self.calls, self.disposed = error, [], False

    def setParam(self, name, value):
        self.calls.append((name, value))

    def optimize(self):
        self.calls.append("optimize")
        if self.error is not None:
            raise self.error

    def _incumbent(self, value):
        if not self.SolCount:
            raise AttributeError("Unable to retrieve attribute: no incumbent")
        return value

    ObjVal = property(lambda self: self._incumbent(9.0))
    MIPGap = property(lambda self: self._incumbent(0.25))
    X = property(lambda self: self._incumbent([2.0, 0.0, 1.0]))

    def dispose(self):
        self.disposed = True


class RecordingMatrixBackend:
    def __init__(self, model):
        self.model, self.envs, self.loaded, self.cleared = model, [], [], 0

    def build_gurobi(self, env=None):
        self.envs.append(env)
        return self.model

    def load_solution(self, x):
        self.loaded.append(x)

    def clear_solution(self):
        self.cleared += 1


def test_solve_matrix_sets_gurobi_params_first_then_the_four_explicit_settings(gurobi):
    model = RecordingGurobiModel(sv.GRB.OPTIMAL, 1)
    backend = RecordingMatrixBackend(model)
    result = sv.solve_matrix(backend, mip_gap=1e-6, time_limit=11, threads=2, mip_gap_abs=10,
                             gurobi_params={"Method": 2, "Threads": 99, "MIPGap": 0.5})
    assert model.calls == [("Method", 2), ("Threads", 99), ("MIPGap", 0.5),                   # verbatim, first
                           ("MIPGap", 1e-6), ("TimeLimit", 11.0), ("Threads", 2), ("MIPGapAbs", 10.0),
                           "optimize"]                                                        # explicit ones win
    assert [type(value) for _, value in model.calls[3:7]] == [float, float, int, float]
    assert (result.backend, result.status, result.objective, result.n_solutions, result.mip_gap) == (
        "gurobi", "optimal", 9.0, 1, 0.25)
    assert result.values == {} and model.disposed and backend.cleared == 1
    assert isinstance(backend.loaded[0], np.ndarray) and backend.loaded[0].tolist() == [2.0, 0.0, 1.0]
    assert isinstance(backend.envs[0], sv.gp.Env)                             # its own quiet environment
    with pytest.raises(sv.gp.GurobiError):
        sv.gp.Model(env=backend.envs[0])                                      # ... disposed after the solve
    bare = RecordingGurobiModel(sv.GRB.OPTIMAL, 1)
    sv.solve_matrix(RecordingMatrixBackend(bare))
    assert bare.calls == ["optimize"]                                         # nothing set that was not given


@pytest.mark.parametrize("code,count,status", [
    ("OPTIMAL", 1, "optimal"), ("TIME_LIMIT", 1, "time_limit"), ("TIME_LIMIT", 0, "time_limit"),
    ("INFEASIBLE", 0, "infeasible"), ("INF_OR_UNBD", 0, "inf_or_unbd"), ("UNBOUNDED", 0, "unbounded"),
    ("INTERRUPTED", 0, "11")])
def test_solve_matrix_maps_status_like_solve_and_loads_only_an_incumbent(gurobi, code, count, status):
    model = RecordingGurobiModel(getattr(sv.GRB, code), count, is_mip=False)
    backend = RecordingMatrixBackend(model)
    result = sv.solve_matrix(backend)
    assert (result.status, result.n_solutions) == (status, count) and model.disposed
    native = SimpleNamespace(Params=SimpleNamespace(), optimize=lambda: None, Status=getattr(sv.GRB, code),
                             SolCount=0, IsMIP=0)
    assert sv.solve(native).status == status                                  # the same mapping as solve()
    if count:
        assert (result.objective, result.mip_gap, len(backend.loaded)) == (9.0, None, 1)
    else:
        assert (result.objective, result.mip_gap, backend.loaded) == (None, None, [])


@pytest.mark.parametrize("missing", ["installation", "license"])
def test_solve_matrix_raises_when_gurobi_is_unavailable(monkeypatch, missing):
    if missing == "installation":
        monkeypatch.setattr(sv, "gp", None)
        monkeypatch.setattr(sv, "GRB", None)
        monkeypatch.setattr(sv, "_GUROBI_STATE", {})
    else:
        monkeypatch.setattr(sv, "gurobi_available", lambda: False)
    backend = RecordingMatrixBackend(RecordingGurobiModel(2, 1))
    with pytest.raises(RuntimeError, match="Gurobi unavailable"):
        sv.solve_matrix(backend)
    assert backend.envs == [] and backend.cleared == 1                        # stale solution is cleared before validation
    with pytest.raises(ValueError, match="Gurobi is the only solver"):
        sv.solve_matrix(backend, name="appsi_highs")
    assert backend.cleared == 2


@pytest.mark.parametrize("error,raised", [(10009, RuntimeError), (10010, RuntimeError), (None, ValueError)])
def test_solve_matrix_licence_rejection_raises_and_other_errors_propagate(gurobi, error, raised):
    injected = ValueError("numerical failure") if error is None else sv.gp.GurobiError(error, "Injected license limitation")
    model = RecordingGurobiModel(sv.GRB.OPTIMAL, 1, error=injected)
    with pytest.raises(raised, match="rejected" if raised is RuntimeError else "numerical failure"):
        sv.solve_matrix(RecordingMatrixBackend(model))
    assert model.disposed

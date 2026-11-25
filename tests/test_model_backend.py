"""Model backend (speed-up Phase 2): Lin, the gurobipy matrix backend and the Pyomo backend."""
import math
import random
import time

import numpy as np
import pyomo.environ as pe
import pytest

from smr_dc_learning.integrated import model_backend as mb

BACKENDS = (mb.MatrixBackend, mb.PyomoBackend)


def _build(backend):
    x = backend.var("x", ["a", "b"], lb=0.0, ub=10.0)
    n = backend.var("n", [1], vtype="I", ub=5)
    backend.add(x["a"] + 2.0 * x["b"] <= 8.0)
    backend.add(x["a"] - x["b"] >= -1.0)
    backend.add(n[1] == x["a"] + 0.5 * x["b"])
    backend.objective(-(3.0 * x["a"] + 2.0 * x["b"]) + 0.1 * n[1])
    return x, n


def test_matrix_and_pyomo_backends_build_the_same_canonical_model():
    m, p = mb.MatrixBackend("t"), mb.PyomoBackend("t")
    _build(m)
    _build(p)
    assert mb.canonical_equal(m, p)
    assert m.nvariables() == p.nvariables() == 3 and m.nconstraints() == p.nconstraints() == 3


def test_matrix_backend_solves_with_gurobi_and_values_expressions():
    gp = pytest.importorskip("gurobipy")
    m = mb.MatrixBackend("t")
    x, n = _build(m)
    model = m.build_gurobi()
    model.Params.OutputFlag = 0
    model.optimize()
    m.load_solution(model.X)
    assert model.Status == gp.GRB.OPTIMAL
    assert model.ObjVal == pytest.approx(-15.5)     # the unique optimum a = 4, b = 2, n = 5
    assert [m.value(x["a"]), m.value(x["b"]), m.value(n[1])] == pytest.approx([4.0, 2.0, 5.0])
    assert m.value(x["a"] + 2.0 * x["b"]) == pytest.approx(8.0)
    assert float(m.value(n[1])).is_integer()
    assert 0.0 <= m.max_violation() <= 1e-6


def test_fixed_and_bounded_variables_and_constant_relations():
    m = mb.MatrixBackend("t")
    x = m.var("x", ["a"], ub=3.0)
    x.fix("a", 1.5)
    assert m.lower_bound(x["a"]) == m.upper_bound(x["a"]) == 1.5
    rel = (2.0 <= 3.0)      # plain floats compare to a bool exactly as in batch_window.add
    assert isinstance(rel, bool)
    with pytest.raises(TypeError):
        m.add(rel)          # booleans are not relations: the caller decides (batch_window.add / le)


def test_lin_arithmetic_sum_division_negation_and_products():
    m = mb.MatrixBackend("t")
    x = m.var("x", ["a", "b", "c"])
    total = sum(2.0 * x[k] for k in x)                  # 0 + Lin through __radd__
    assert isinstance(total, mb.Lin)
    assert total.terms == {0: 2.0, 1: 2.0, 2: 2.0} and total.const == 0.0
    e = -(x["a"] - 3.0) / 4.0 + 1.0 - x["a"]            # negation, division, a repeated column
    assert e.terms == {0: -1.25} and e.const == pytest.approx(1.75)
    assert (5.0 - x["b"]).terms == {1: -1.0} and (5.0 - x["b"]).const == 5.0
    assert (np.float64(2.0) * x["c"]).terms == {2: 2.0}  # numpy scalars defer to Lin
    with pytest.raises(TypeError):
        _ = x["a"] * x["b"]                             # never a product of two expressions
    rel = x["a"] == x["b"]
    assert isinstance(rel, mb.LinRel) and rel.sense == "=="
    with pytest.raises(TypeError):
        bool(rel)                                       # a relation is not a truth value
    with pytest.raises(TypeError):
        hash(x["a"])                                    # __eq__ builds relations: unhashable


def test_expressions_keep_their_value_when_storage_is_shared():
    m = mb.MatrixBackend("t")
    x = m.var("x", ["a", "b", "c"])
    h = x["a"] + x["b"]
    first = h + x["c"]              # may extend h's term storage in place
    second = h - x["c"]             # must not see first's term
    shifted = h + 3.0
    again = shifted + x["a"]
    assert h.terms == {0: 1.0, 1: 1.0} and h.const == 0.0
    assert first.terms == {0: 1.0, 1: 1.0, 2: 1.0}
    assert second.terms == {0: 1.0, 1: 1.0, 2: -1.0}
    assert again.terms == {0: 2.0, 1: 1.0} and again.const == 3.0
    assert (first + first).terms == {0: 2.0, 1: 2.0, 2: 2.0}
    assert (first - first).terms == {}
    assert (h + second).terms == {0: 2.0, 1: 2.0, 2: -1.0}


def test_view_returns_copies_of_only_the_expressions_own_terms():
    m = mb.MatrixBackend("t")
    x = m.var("x", ["a", "b"])
    h = x["a"] + 2.0 * x["b"] + 1.0
    longer = h + x["a"]                 # appends to the lists that h shares
    cols, coefs, const = h.view()
    assert (cols, coefs, const) == ([0, 1], [1.0, 2.0], 1.0)
    cols.append(9)                      # a copy: changing it reaches neither h nor longer
    assert h.view() == ([0, 1], [1.0, 2.0], 1.0)
    assert longer.view() == ([0, 1, 0], [1.0, 2.0, 1.0], 1.0)


def test_random_expression_sequences_match_a_dict_reference():
    def plus(a, b, sign=1.0):
        terms = dict(a[0])
        for col, coef in b[0].items():
            terms[col] = terms.get(col, 0.0) + sign * coef
        return terms, a[1] + sign * b[1]

    def scaled(a, c):
        return {col: coef * c for col, coef in a[0].items()}, a[1] * c

    m = mb.MatrixBackend("t")
    x = m.var("x", range(6))
    operations = (   # (a, ra, b, rb, c, k) -> (Lin, reference); values are exact binary fractions
        lambda a, ra, b, rb, c, k: (a + b, plus(ra, rb)),
        lambda a, ra, b, rb, c, k: (a - b, plus(ra, rb, -1.0)),
        lambda a, ra, b, rb, c, k: (a + c, plus(ra, ({}, c))),
        lambda a, ra, b, rb, c, k: (c - a, plus(({}, c), ra, -1.0)),
        lambda a, ra, b, rb, c, k: (a * c, scaled(ra, c)),
        lambda a, ra, b, rb, c, k: (-a, scaled(ra, -1.0)),
        lambda a, ra, b, rb, c, k: (a + x[k], plus(ra, ({k: 1.0}, 0.0))),
        lambda a, ra, b, rb, c, k: (sum([a, b, a]), plus(plus(ra, rb), ra)),
    )
    rng = random.Random(20260924)
    for _ in range(60):
        pool = [(x[k], ({k: 1.0}, 0.0)) for k in range(3)]     # (Lin, reference (terms, const))
        for _ in range(40):
            (a, ra), (b, rb) = rng.choice(pool), rng.choice(pool)
            c, k = rng.choice([0.0, 1.0, -2.5, 0.5, 3]), rng.randrange(6)
            pool.append(rng.choice(operations)(a, ra, b, rb, c, k))
            for lin, (terms, const) in pool:   # no later operation may change an earlier one
                assert lin.terms == pytest.approx({col: v for col, v in terms.items() if v})
                assert lin.const == pytest.approx(const)


def _relations(backend):
    x = backend.var("x", ["a", "b", "c"])
    backend.add(3.0 <= x["a"])  # noqa: SIM300  (float <= Lin: Python calls Lin.__ge__)
    backend.add(np.float64(4.0) >= x["a"] + np.float64(0.5) * x["b"])  # numpy on both sides
    backend.add(sum(w * x[k] for w, k in ((1.0, "a"), (2.0, "b"))) / 4.0 <= 2.0)
    backend.add(-x["a"] == -1.5 * x["b"] + 0.25)
    backend.add(x["a"] + 1.0 >= x["b"] - 2.0)                         # variables on both sides
    backend.add(x["a"] - x["a"] + 0.0 * x["b"] + x["c"] + 2.0 <= 5.0)  # zero coefficients vanish
    backend.objective((x["a"] + 3.0 * x["b"] + 7.0) / 2.0)
    return x


def test_reflected_comparisons_numpy_scalars_and_constants_match_pyomo():
    m, p = mb.MatrixBackend("t"), mb.PyomoBackend("t")
    _relations(m)
    _relations(p)
    rows, objective, _columns = m.canonical()
    assert mb.canonical_equal(m, p) and m.nconstraints() == p.nconstraints()
    assert (((0, -1.0),), "<=", -3.0) in rows       # 3 <= a, oriented as -a <= -3
    assert (((2, 1.0),), "<=", 3.0) in rows         # the constant moved to the right-hand side
    assert objective == ("min", ((0, 0.5), (1, 1.5)), 3.5)


@pytest.mark.parametrize("cls", BACKENDS)
def test_constant_zero_keeps_a_failing_constant_comparison_as_a_row(cls):
    b = cls("t")
    x = b.var("x", ["a"])
    lhs, rhs = 3.0, 2.0
    assert (lhs <= rhs) is False                    # what batch_window.le sees
    b.add((b.constant_zero() + lhs) <= rhs)
    b.add(x["a"] <= 1.0)
    rows, objective, _columns = b.canonical()
    assert rows == [((), "<=", -1.0), (((0, 1.0),), "<=", 1.0)] and objective is None
    assert b.nconstraints() == 2


def test_constant_zero_is_an_empty_lin_or_the_fixed_zero_param():
    zero = mb.MatrixBackend("t").constant_zero()
    assert isinstance(zero, mb.Lin) and zero.terms == {} and zero.const == 0.0
    p = mb.PyomoBackend("t")
    assert p.constant_zero() is p.model.FixedZero and p.value(p.model.FixedZero) == 0.0
    assert p.model.FixedZero.mutable


def test_constant_rows_are_judged_with_the_solver_tolerance():
    gp = pytest.importorskip("gurobipy")
    for excess, status in ((1e-9, gp.GRB.OPTIMAL), (1.0, gp.GRB.INFEASIBLE)):
        m = mb.MatrixBackend("t")
        x = m.var("x", ["a"], ub=1.0)
        m.add(m.constant_zero() + excess <= 0.0)
        m.objective(-x["a"])
        model = m.build_gurobi()
        model.Params.OutputFlag = 0
        model.optimize()
        assert model.Status == status


def _bounded(backend):
    x = backend.var("x", ["a", "b", "c"], ub=4.0)
    on = backend.var("on", [("s", 1)], vtype="B")
    k = backend.scalar("k", vtype="I", ub=7)
    x.fix("a", 1.5)
    x.setub("b", 2.5)
    x.setlb("c", 0.5)
    backend.add(x["a"] + x["b"] + 2.0 * x["c"] <= 9.0 * on[("s", 1)] + k)
    backend.objective(x["a"] - k)
    return x, on, k


@pytest.mark.parametrize("cls", BACKENDS)
def test_bounds_and_fixings(cls):
    b = cls("t")
    x, on, k = _bounded(b)
    variables = (x["a"], x["b"], x["c"], on[("s", 1)], k)
    bounds = [(b.lower_bound(v), b.upper_bound(v)) for v in variables]
    assert bounds == [(1.5, 1.5), (0.0, 2.5), (0.5, 4.0), (0.0, 1.0), (0.0, 7.0)]
    with pytest.raises(ValueError):
        b.var("neg", ["a"], lb=-1.0)    # every domain is nonnegative, as in today's model


def test_var_applies_lower_and_upper_bounds_together_on_both_engines():
    engines = (mb.MatrixBackend("m"), mb.PyomoBackend("p"))
    for b in engines:
        x = b.var("x", ["a", "b"], lb=0.5, ub=4.0)
        k = b.scalar("k", lb=0.5, ub=4.0, vtype="I")
        bounds = [(b.lower_bound(v), b.upper_bound(v)) for v in (x["a"], x["b"], k)]
        assert bounds == [(0.5, 4.0)] * 3
        b.add(x["a"] + x["b"] + k <= 6.0)
    # the Pyomo elements themselves (values() is one-shot: a second pass over it once set nothing)
    assert [(v.lb, v.ub) for v in engines[1].model.x.values()] == [(0.5, 4.0)] * 2
    assert mb.canonical_equal(*engines)


def test_fixed_columns_bounds_and_types_match_pyomo():
    m, p = mb.MatrixBackend("t"), mb.PyomoBackend("t")
    _bounded(m)
    _bounded(p)
    rows, objective, columns = m.canonical()
    assert mb.canonical_equal(m, p)
    # the fixed x[a] = 1.5 moves to the right-hand side and into the objective constant
    assert rows == [(((1, 1.0), (2, 2.0), (3, -9.0), (4, -1.0)), "<=", -1.5)]
    assert objective == ("min", ((4, -1.0),), 1.5)
    assert columns == [("C", 0.0, 4.0, 1.5), ("C", 0.0, 2.5, None), ("C", 0.5, 4.0, None),
                       ("B", 0.0, 1.0, None), ("I", 0.0, 7.0, None)]


def test_build_gurobi_carries_merged_rows_bounds_types_and_fixings():
    pytest.importorskip("gurobipy")
    m = mb.MatrixBackend("t")
    _bounded(m)
    y = m.var("y", ["a", "b", "c"])
    m.add(y["a"] - y["a"] + 0.0 * y["b"] + 2.0 * y["c"] + y["c"] + 2.0 <= 5.0)
    model = m.build_gurobi()
    variables, rows = model.getVars(), model.getConstrs()
    assert [(v.LB, v.UB, v.VType, v.Obj) for v in variables[:5]] == [
        (1.5, 1.5, "C", 1.0), (0.0, 2.5, "C", 0.0), (0.5, 4.0, "C", 0.0), (0.0, 1.0, "B", 0.0),
        (0.0, 7.0, "I", -1.0)]
    last = model.getRow(rows[-1])       # merged, zeros dropped, the constant moved right
    assert (last.size(), last.getVar(0).index, last.getCoeff(0)) == (1, 7, 3.0)
    assert (rows[-1].Sense, rows[-1].RHS) == ("<", 3.0)
    assert (model.NumVars, model.NumConstrs, model.NumNZs, model.ObjCon) == (8, 2, 6, 0.0)


def test_build_gurobi_disposes_partial_model_if_row_insertion_fails(monkeypatch):
    gp = pytest.importorskip("gurobipy")
    m = mb.MatrixBackend("failure")
    x = m.var("x", [0])
    m.add(x[0] <= 1)

    class BrokenModel:
        disposed = False

        def addMVar(self, *args, **kwargs):
            return object()

        def addMConstr(self, *args, **kwargs):
            raise ValueError("injected row failure")

        def dispose(self):
            self.disposed = True

    partial = BrokenModel()
    monkeypatch.setattr(gp, "Model", lambda *args, **kwargs: partial)
    with pytest.raises(ValueError, match="injected row failure"):
        m.build_gurobi()
    assert partial.disposed


@pytest.mark.parametrize("cls", BACKENDS)
def test_var_blocks_iterate_their_keys_in_creation_order(cls):
    b = cls("t")
    keys = [("s", "d", 2030, "e1"), ("s", "d", 2030, "e2"), ("t", "d", 2031, "e1")]
    h = b.var("H", keys)
    assert list(h.keys()) == keys and list(h) == keys and len(h) == 3
    assert ("s", "d", 2030, "e2") in h and ("s", "d", 2029, "e1") not in h


@pytest.mark.parametrize("cls", BACKENDS)
def test_component_count_names_scalars_like_the_pyomo_model(cls):
    b = cls("t")
    for name in ("N", "On", "H", "B", "X"):
        b.var(name, [])
    assert b.ncomponents() == 7         # five blocks, the ConstraintList c, the Param FixedZero
    b.scalar(f"Active_{b.ncomponents()}", vtype="I")
    assert b.ncomponents() == 8
    with pytest.raises(RuntimeError):
        b.scalar("Active_7")            # a component name is used once, as in Pyomo


def test_value_and_max_violation_agree_between_backends_at_the_same_point():
    m, p = mb.MatrixBackend("t"), mb.PyomoBackend("t")
    xm, nm = _build(m)
    xp, n_p = _build(p)
    m.load_solution(np.array([5.0, 2.0, 4.0]))     # a + 2b = 9 > 8; n = 4 < a + b/2 = 6
    xp["a"].value, xp["b"].value, n_p[1].value = 5.0, 2.0, 4.0
    assert m.max_violation() == p.max_violation() == pytest.approx(2.0)
    assert m.value(xm["a"] + 2.0 * xm["b"] - 1.0) == 8.0
    assert p.value(xp["a"] + 2.0 * xp["b"] - 1.0) == 8.0
    assert m.value(nm[1]) == 4.0 and m.value(3) == 3.0


def test_non_finite_bounds_fail_before_the_solve_in_both_engines(tmp_path):
    nan = float("nan")
    invalid = (lambda v: v <= nan, lambda v: v >= nan, lambda v: v == nan,
               lambda v: v <= -math.inf, lambda v: v >= math.inf, lambda v: v == math.inf)
    for make in invalid:
        m = mb.MatrixBackend("m")
        with pytest.raises(ValueError, match="invalid non-finite"):
            m.add(make(m.var("x", ["a"])["a"]))     # the matrix engine: when the row is added
        p = mb.PyomoBackend("p")
        p.add(make(p.var("x", ["a"])["a"]))         # Pyomo stores the bound, then rejects it
        with pytest.raises(ValueError, match="invalid non-finite"):   # when its LP writer reads it
            p.model.write(str(tmp_path / "t.lp"), io_options={"symbolic_solver_labels": True})
        with pytest.raises(ValueError, match="invalid non-finite"):
            p.canonical()
    for make in (lambda v: v <= math.inf, lambda v: v >= -math.inf):   # vacuous: both keep them
        engines = (mb.MatrixBackend("m"), mb.PyomoBackend("p"))
        for b in engines:
            b.add(make(b.var("x", ["a"])["a"]))
        assert mb.canonical_equal(*engines) and [b.nconstraints() for b in engines] == [1, 1]


def test_matrix_rows_reject_non_finite_coefficients_and_store_nothing_on_failure():
    m = mb.MatrixBackend("t")
    x = m.var("x", ["a", "b"])
    for bad in (float("nan") * x["a"] <= 1.0,               # one term
                math.inf * x["a"] + x["b"] <= 1.0,          # distinct columns
                x["b"] - math.inf * x["b"] + math.inf * x["b"] <= 1.0,   # merges to NaN
                x["a"] <= float("nan")):
        with pytest.raises(ValueError):
            m.add(bad)
    m.add(x["b"] <= 1.0)                # row 0: no triplet of a rejected row may attach to it
    assert m.canonical()[0] == [(((1, 1.0),), "<=", 1.0)] and m.nconstraints() == 1
    m.add(x["a"] <= 5.0)
    m.load_solution(np.array([1.0, 3.0]))
    assert m.max_violation() == 2.0     # x[b] = 3 > 1
    m._rhs[1] = float("nan")            # the fmax guard (add() stores no NaN; max(0, nan) is 0)
    assert m.max_violation() == 2.0
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            m.load_solution(np.array([bad, 0.0]))


def test_matrix_objective_rejects_non_finite_coefficients_and_constant_before_registration():
    m = mb.MatrixBackend("t")
    x = m.var("x", [0])
    with pytest.raises(ValueError, match="non-finite objective"):
        m.objective(np.nan * x[0])
    with pytest.raises(ValueError, match="non-finite objective"):
        m.objective(x[0] + np.inf)
    m.objective(x[0] + 1.)
    assert m.canonical()[1] == ("min", ((0, 1.0),), 1.0)


def test_matrix_build_rejects_overflowed_objective_aggregation():
    pytest.importorskip("gurobipy")
    m = mb.MatrixBackend("t")
    x = m.var("x", [0])
    m.objective(1e308 * x[0] + 1e308 * x[0])
    with pytest.raises(ValueError, match="non-finite objective"):
        m.build_gurobi()


def test_value_of_long_and_constant_expressions():
    m = mb.MatrixBackend("t")
    x = m.var("x", range(200))
    assert m.value(m.constant_zero() + 2.5) == 2.5         # no terms: no solution needed
    m.load_solution(np.arange(200, dtype=float))
    long = sum((i % 7) * x[i] for i in range(200)) + 3.0   # more than 64 terms: the numpy path
    assert m.value(long) == pytest.approx(sum((i % 7) * i for i in range(200)) + 3.0)
    assert m.value(long - long + x[9]) == pytest.approx(9.0)


def test_objective_constant_and_sense_reach_gurobi():
    gp = pytest.importorskip("gurobipy")
    for sense, expected in (("min", 3.5), ("max", 6.5)):
        m = mb.MatrixBackend("t")
        x = m.var("x", ["a"], ub=2.0)
        objective = (3.0 * x["a"] + 7.0) / 2.0
        m.objective(objective, sense=sense)
        model = m.build_gurobi()
        model.Params.OutputFlag = 0
        model.optimize()
        m.load_solution(model.X)
        assert model.Status == gp.GRB.OPTIMAL
        assert model.ObjVal == pytest.approx(expected)
        assert m.value(objective) == pytest.approx(expected)


def test_sum_and_repeated_addition_scale_linearly():
    m = mb.MatrixBackend("t")
    n = 100_000
    x = m.var("x", range(n))
    start = time.perf_counter()
    total = sum(1.5 * x[i] for i in range(n))
    acc = 0.0
    for i in range(n):
        acc += x[i] * 2.0 + 1.0         # the annual[y] += ... pattern of the objective
    m.add(total + acc <= 1.0)
    elapsed = time.perf_counter() - start
    assert elapsed < 30.0               # ~0.5 s; copying the terms on every + would take minutes
    rows, _objective, _columns = m.canonical()
    assert rows == [(tuple((i, 3.5) for i in range(n)), "<=", 1.0 - n)]


def _window(backend):
    """A miniature window written once against the backend interface, as the port writes it."""
    keys = [("s", "d", 2030), ("s", "d", 2031)]
    n = backend.var("N", keys, vtype="I")
    on = backend.var("On", keys, vtype="B")
    x = backend.var("X", keys)
    for k in keys:
        backend.add(n[k] <= 4 * on[k])
        backend.add(x[k] + 0.0 <= 300.0 * n[k])
    x.fix(keys[1], 0.0)
    active = backend.scalar(f"Active_{backend.ncomponents()}", vtype="I")
    backend.add(active <= n[keys[0]])
    backend.add((backend.constant_zero() + 3.0) <= 2.0)
    grid = backend.var("Grid", [("c1", 2030)])
    grid.setub(("c1", 2030), 55.0)
    backend.add(grid["c1", 2030] + sum(x[k] for k in keys) == 100.0)
    backend.objective((sum(7.0 * n[k] for k in keys) + 1000.0 * grid["c1", 2030] + 5.0) / 1e6)


def test_pyomo_backend_writes_the_lp_file_of_the_direct_pyomo_model(tmp_path):
    keys = [("s", "d", 2030), ("s", "d", 2031)]
    m = pe.ConcreteModel(name="batch_main_2030")      # today's construction in batch_window.py
    m.N = pe.Var(keys, domain=pe.NonNegativeIntegers)
    m.On = pe.Var(keys, domain=pe.Binary)
    m.X = pe.Var(keys, domain=pe.NonNegativeReals)
    m.c = pe.ConstraintList()
    m.FixedZero = pe.Param(initialize=0.0, mutable=True)
    for k in keys:
        m.c.add(m.N[k] <= 4 * m.On[k])
        m.c.add(m.X[k] + 0.0 <= 300.0 * m.N[k])
    m.X[keys[1]].fix(0.0)
    active = pe.Var(domain=pe.NonNegativeIntegers)
    m.add_component(f"Active_{len(m.component_map())}", active)
    m.c.add(active <= m.N[keys[0]])
    m.c.add((m.FixedZero + 3.0) <= 2.0)
    m.Grid = pe.Var([("c1", 2030)], domain=pe.NonNegativeReals)
    m.Grid["c1", 2030].setub(55.0)
    m.c.add(m.Grid["c1", 2030] + sum(m.X[k] for k in keys) == 100.0)
    cost = sum(7.0 * m.N[k] for k in keys) + 1000.0 * m.Grid["c1", 2030] + 5.0
    m.obj = pe.Objective(expr=cost / 1e6, sense=pe.minimize)
    p = mb.PyomoBackend("batch_main_2030")
    _window(p)
    direct, backend = tmp_path / "direct.lp", tmp_path / "backend.lp"
    m.write(str(direct), io_options={"symbolic_solver_labels": True})
    p.model.write(str(backend), io_options={"symbolic_solver_labels": True})
    assert direct.read_bytes() == backend.read_bytes()
    assert "Active_5" in backend.read_text()
    matrix = mb.MatrixBackend("batch_main_2030")
    _window(matrix)
    assert mb.canonical_equal(matrix, p)
    assert (matrix.nvariables(), matrix.nconstraints()) == (p.nvariables(), p.nconstraints())
    assert (matrix.nvariables(), matrix.nconstraints()) == (8, 7)


def _discounted(backend, coefficient):
    x = backend.var("x", ["a", "b"])
    backend.add(coefficient * x["a"] - x["b"] <= 1.0)
    backend.objective(coefficient * x["a"] + x["b"])


def test_canonical_equal_accepts_a_different_floating_point_order():
    # batch_window's objective shape, a cost summed over 25 discounted years before or after / SCALE
    # (df_y = 1.07**-(y + 1), cost = 8760 * 301.62), gave these two floats: 5 ulps apart, across a
    # 12-digit rounding boundary. Hard-coded: recomputing them depends on the platform's pow().
    merged_first, divided_first = 30.790994922049983, 30.79099492205
    a, b = mb.MatrixBackend("a"), mb.MatrixBackend("b")
    _discounted(a, merged_first)
    _discounted(b, divided_first)
    assert a.canonical() != b.canonical()           # == on canonical() calls them different
    assert mb.canonical_equal(a, b)
    assert mb.canonical_equal(a.canonical(raw=True), b.canonical(raw=True))
    discounts = [1.07 ** -(y + 1) for y in range(25)]
    cost = 8760.0 * 301.62
    engines = []
    for backend in (mb.MatrixBackend("m"), mb.PyomoBackend("p")):   # each sums in its own order
        x = backend.var("x", ["a"])
        backend.objective(sum(df * cost * x["a"] for df in discounts) / 1e6 + 5.0)
        engines.append(backend)
    assert mb.canonical_equal(*engines)


def test_canonical_equal_compares_unrounded_values():
    near, far = 0.10000000000149999, 0.1000000000015  # one ulp apart; mantissa just above 1
    a, b = mb.MatrixBackend("a"), mb.MatrixBackend("b")
    _discounted(a, near)
    _discounted(b, far)
    # rounded to 12 digits they become 0.100000000001 vs 0.100000000002, 1e-11 apart: beyond rel_tol
    assert not mb.canonical_equal(a.canonical(), b.canonical())
    assert mb.canonical_equal(a, b)                 # backends: compared in their raw form
    assert mb.canonical_equal(a.canonical(raw=True), b.canonical(raw=True))
    assert a.canonical(raw=True)[1] == ("min", ((0, near), (1, 1.0)), 0.0)


def test_canonical_equal_treats_cancellation_residues_as_zero():
    residue = 0.1 + 0.2 - 0.3           # 5.55e-17 where another summation order gives exactly 0
    a, b = mb.MatrixBackend("a"), mb.MatrixBackend("b")
    for backend, r in ((a, residue), (b, 0.0)):
        x = backend.var("x", ["a", "b", "c"])
        backend.add(r * x["a"] - x["b"] + x["c"] == 1.0)   # the residue flips the orientation
        backend.add(x["b"] + r <= 0.0)                      # a residue right-hand side
        backend.objective(x["c"] + r * x["a"] + r)
    assert a.canonical() != b.canonical()
    assert mb.canonical_equal(a, b)


def test_canonical_equal_rejects_real_differences():
    def model(coef=2.0, rhs=8.0, const=1.0, sense="<=", vtype="C", fix=None, extra=False):
        b = mb.MatrixBackend("t")
        x = b.var("x", ["a", "b"], vtype=vtype)
        if fix is not None:
            x.fix("b", fix)
        body = coef * x["a"] + x["b"]
        b.add(body <= rhs if sense == "<=" else body == rhs)
        if extra:
            b.add(x["a"] <= 100.0)
        b.objective(x["a"] + const)
        return b

    base = model()
    assert mb.canonical_equal(base, model())
    changes = (model(coef=2.0 * (1 + 1e-9)), model(rhs=8.0 * (1 + 1e-9)), model(const=1.0 + 1e-9),
               model(sense="=="), model(vtype="I"), model(fix=0.0), model(extra=True))
    for changed in changes:
        assert not mb.canonical_equal(base, changed)
        assert not mb.canonical_equal(changed, base)

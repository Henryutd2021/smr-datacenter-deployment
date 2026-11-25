"""Two interchangeable builders for the linear planning-window model (speed-up Phase 2).

The window model (``BatchWindow``, ``BridgeWindow``, ``CohortAllocation``, ``ModuleCosts``) is written once
against the small interface below and built by one of two engines:

* ``MatrixBackend``: expressions are ``Lin`` objects over integer column indices; ``add`` appends each row to
  flat coefficient arrays, and ``build_gurobi`` hands the whole model to gurobipy in one ``addMVar`` and one
  ``addMConstr`` call (no Pyomo objects, no LP file).
* ``PyomoBackend``: the Pyomo construction the window uses today (Var blocks with NonNegativeReals /
  NonNegativeIntegers / Binary domains, one ConstraintList ``c``, the mutable Param ``FixedZero``, the
  Objective ``obj``), so the pyomo engine keeps writing byte-identical LP files.

``canonical()`` returns either engine's model in one name-free form, and ``canonical_equal`` compares two such
forms with a floating-point tolerance, so tests can prove that both engines build the same rows, objective and
columns.
"""
from __future__ import annotations

import math
import numbers
from array import array
from collections import defaultdict

import numpy as np
import pyomo.environ as pe

INF = float("inf")
_SENSE_CODE = {"<=": ord("<"), ">=": ord(">"), "==": ord("=")}
_SENSE_NAME = {code: sense for sense, code in _SENSE_CODE.items()}
_BINARY = ord("B")
_DOMAINS = {"C": pe.NonNegativeReals, "I": pe.NonNegativeIntegers, "B": pe.Binary}
_new = object.__new__


def _number(value):
    """``float(value)`` for a real number (Python or numpy scalar), None for anything else."""
    cls = value.__class__
    if cls is float or cls is int or isinstance(value, numbers.Real):
        return float(value)
    return None


def _lin(cols, coefs, n, const):
    """A Lin viewing the first ``n`` entries of the (possibly shared) term lists."""
    e = _new(Lin)
    e._cols, e._coefs, e._n, e.const = cols, coefs, n, const
    return e


def _sig(x):
    """12 significant digits (relative: coefficients span 1e-7..1e7); -0.0 becomes 0.0."""
    return float(f"{x:.12g}") + 0.0


def _plain(x):
    """The unrounded value of canonical(raw=True); -0.0 becomes 0.0."""
    return x + 0.0


def _lower(lb):
    lb = 0.0 if lb is None else float(lb)
    if lb < 0.0:
        raise ValueError(f"lower bound {lb} < 0: every window variable is nonnegative (Pyomo domain bound 0)")
    return lb


def _upper(ub):
    return INF if ub is None else float(ub)


def _vtype(vtype):
    if vtype not in _DOMAINS:
        raise ValueError(f"vtype must be 'C', 'I' or 'B', got {vtype!r}")
    return vtype


def _canonical_row(pairs, sense, rhs, fixed, value=_sig):
    """(terms, sense, rhs) in one orientation for comparisons: fixed columns move to the right-hand side,
    '>=' rows are negated to '<=', an equality is negated when its first coefficient is negative (or, with
    no terms, when its right-hand side is), zero coefficients vanish, values pass through ``value`` (_sig
    keeps 12 significant digits, _plain keeps them all)."""
    terms = {}
    for col, coef in pairs:
        if col in fixed:
            rhs -= coef * fixed[col]
        else:
            terms[col] = terms.get(col, 0.0) + coef
    items = sorted((col, coef) for col, coef in terms.items() if coef)
    if sense == ">=" or (sense == "==" and (items[0][1] < 0.0 if items else rhs < 0.0)):
        items = [(col, -coef) for col, coef in items]
        rhs = -rhs
        sense = "<=" if sense == ">=" else sense
    return tuple((col, value(coef)) for col, coef in items), sense, value(rhs)


def _comparable(canonical, abs_tol):
    """A canonical() form grouped for canonical_equal: rows keyed by (column tuple, sense) with their values
    (coefficients, then rhs), after dropping cancellation residues (|coef| <= abs_tol) and re-orienting equalities."""
    rows, objective, columns = canonical
    grouped = defaultdict(list)
    for terms, sense, rhs in rows:
        kept = [(col, coef) for col, coef in terms if abs(coef) > abs_tol]
        if sense == "==" and (kept[0][1] < 0.0 if kept else rhs < 0.0):
            kept, rhs = [(col, -coef) for col, coef in kept], -rhs
        grouped[tuple(col for col, _ in kept), sense].append((*(coef for _, coef in kept), rhs))
    if objective is not None:
        sense, terms, const = objective
        kept = [(col, coef) for col, coef in terms if abs(coef) > abs_tol]
        objective = (sense, tuple(col for col, _ in kept), (*(coef for _, coef in kept), const))
    return len(rows), grouped, objective, columns


def canonical_equal(a, b, rel_tol=1e-11, abs_tol=1e-12) -> bool:
    """Whether two models are the same up to floating-point order: the comparison the structural tests use.

    ``a`` and ``b`` are backends (MatrixBackend or PyomoBackend), whose unrounded ``canonical(raw=True)`` forms
    are compared, or canonical tuples, which are compared as given: pass ``canonical(raw=True)`` tuples, because
    the default 12-digit rounding can put two values one ulp apart a whole unit of the 12th digit apart (1e-11
    relative when the mantissa is close to a power of ten), beyond rel_tol. Structure is compared exactly: the
    number of rows, each row's column tuple and sense (rows are matched by these, never by sorting on values),
    the objective's sense and columns, and each column's vtype and whether it is fixed. Every float (coefficient,
    right-hand side, objective constant, bound, fixed value) is compared with
    ``math.isclose(rel_tol=rel_tol, abs_tol=abs_tol)``. A coefficient with |c| <= abs_tol counts as absent: it is a
    cancellation residue that the other engine may have summed to an exact zero. An equality is re-oriented once
    such a residue is dropped. ``canonical() == canonical()`` is no substitute: rounding is not a tolerance.
    """
    def close(x, y):
        return math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)

    def form(model):
        return model.canonical(raw=True) if hasattr(model, "canonical") else model

    nrows_a, rows_a, objective_a, columns_a = _comparable(form(a), abs_tol)
    nrows_b, rows_b, objective_b, columns_b = _comparable(form(b), abs_tol)
    if nrows_a != nrows_b or rows_a.keys() != rows_b.keys():
        return False
    for key, values_a in rows_a.items():
        remaining = sorted(rows_b[key])        # sorted only to try the likely partner first
        if len(values_a) != len(remaining):
            return False
        for values in sorted(values_a):
            match = next((i for i, other in enumerate(remaining) if all(map(close, values, other))), None)
            if match is None:
                return False
            del remaining[match]
    if (objective_a is None) != (objective_b is None) or (objective_a is not None and (
            objective_a[:2] != objective_b[:2] or not all(map(close, objective_a[2], objective_b[2])))):
        return False
    return len(columns_a) == len(columns_b) and all(
        vtype_a == vtype_b and (fixed_a is None) == (fixed_b is None) and close(lb_a, lb_b) and close(ub_a, ub_b)
        and (fixed_a is None or close(fixed_a, fixed_b))
        for (vtype_a, lb_a, ub_a, fixed_a), (vtype_b, lb_b, ub_b, fixed_b) in zip(columns_a, columns_b))


class Lin:
    """Affine expression ``const + Σ coef·x[col]`` over the columns of a MatrixBackend.

    Supports ``+``/``-`` with Lin or numbers (either side), ``*``/``/`` by numbers, unary minus, ``sum()``,
    and ``<=``/``>=``/``==`` with Lin or numbers on either side, which return a LinRel. ``Lin * Lin`` raises
    TypeError. Operators return new expressions and an existing Lin never changes value, but terms live in
    two parallel lists that several expressions may share: each Lin views their first ``_n`` entries, and
    ``a + b`` appends b's terms in place when ``a`` still ends the lists (Pyomo's trick for linear sums), so
    ``sum()`` and ``+=`` accumulation cost O(terms added) instead of O(terms so far). A repeated column stays
    repeated until ``terms``, MatrixBackend.add or MatrixBackend.objective merge it.

    Rule for any code that reads terms: nothing may read ``_cols``/``_coefs`` past ``_n``, because later
    expressions append their own terms to the same lists. Read through ``view()`` (or ``terms``); only Lin's own
    operators and MatrixBackend.add index the lists directly, always bounded by ``_n``.
    """

    __slots__ = ("_coefs", "_cols", "_n", "const")
    __hash__ = None          # __eq__ builds a relation, as in Pyomo
    __array_ufunc__ = None   # numpy scalars defer to Lin's reflected operators (np.float64 * Lin, np.float64 <= Lin)

    def __init__(self, terms: dict[int, float] | None = None, const: float = 0.0):
        terms = terms or {}
        self._cols = [int(col) for col in terms]
        self._coefs = [float(coef) for coef in terms.values()]
        self._n = len(self._cols)
        self.const = float(const)

    def view(self) -> tuple[list[int], list[float], float]:
        """``(columns, coefficients, constant)`` of this expression: fresh copies of the first ``_n`` entries of
        the shared term lists, in order, with repeated columns not merged (e.g. for vectorised row families)."""
        n = self._n
        return self._cols[:n], self._coefs[:n], self.const

    @property
    def terms(self) -> dict[int, float]:
        """Column -> coefficient with repeated columns merged and zero coefficients dropped."""
        merged = {}
        for col, coef in zip(*self.view()[:2]):
            merged[col] = merged.get(col, 0.0) + coef
        return {col: coef for col, coef in merged.items() if coef}

    def _extend(self, other, negate, const):
        """self ± other: append other's terms to self's lists while self ends them, else to a copy of self's."""
        cols, coefs, n, m = self._cols, self._coefs, self._n, other._n
        if n != len(cols):
            cols, coefs = cols[:n], coefs[:n]
        if m == 1:
            coef = other._coefs[0]
            cols.append(other._cols[0])
            coefs.append(-coef if negate else coef)
        elif m:
            src_cols, src_coefs = other._cols, other._coefs
            if m != len(src_cols) or src_cols is cols:
                src_cols, src_coefs = src_cols[:m], src_coefs[:m]
            cols.extend(src_cols)
            coefs.extend([-coef for coef in src_coefs] if negate else src_coefs)
        return _lin(cols, coefs, n + m, const)

    def __add__(self, other):
        if other.__class__ is Lin:
            return self._extend(other, False, self.const + other.const)
        c = _number(other)
        return NotImplemented if c is None else _lin(self._cols, self._coefs, self._n, self.const + c)

    def __radd__(self, other):
        c = _number(other)
        return NotImplemented if c is None else _lin(self._cols, self._coefs, self._n, c + self.const)

    def __sub__(self, other):
        if other.__class__ is Lin:
            return self._extend(other, True, self.const - other.const)
        c = _number(other)
        return NotImplemented if c is None else _lin(self._cols, self._coefs, self._n, self.const - c)

    def __rsub__(self, other):
        c = _number(other)
        if c is None:
            return NotImplemented
        n = self._n
        return _lin(self._cols[:n], [-coef for coef in self._coefs[:n]], n, c - self.const)

    def __neg__(self):
        n = self._n
        return _lin(self._cols[:n], [-coef for coef in self._coefs[:n]], n, -self.const)

    def __pos__(self):
        return self

    def __mul__(self, other):
        c = _number(other)
        if c is None:
            if other.__class__ is Lin:
                raise TypeError("the product of two linear expressions is not linear")
            return NotImplemented
        n = self._n
        return _lin(self._cols[:n], [coef * c for coef in self._coefs[:n]], n, self.const * c)

    __rmul__ = __mul__

    def __truediv__(self, other):
        c = _number(other)
        if c is None:
            if other.__class__ is Lin:
                raise TypeError("division by a linear expression is not linear")
            return NotImplemented
        n = self._n
        return _lin(self._cols[:n], [coef / c for coef in self._coefs[:n]], n, self.const / c)

    def __le__(self, other):
        body = self.__sub__(other)
        return body if body is NotImplemented else LinRel(body, "<=")

    def __ge__(self, other):
        body = self.__sub__(other)
        return body if body is NotImplemented else LinRel(body, ">=")

    def __eq__(self, other):
        body = self.__sub__(other)
        return body if body is NotImplemented else LinRel(body, "==")

    def __repr__(self):
        shown = self.terms if self._n <= 8 else f"<{self._n} terms>"
        return f"Lin({shown}, const={self.const!r})"


class LinRel:
    """The relation ``body <sense> 0`` (sense "<=", ">=" or "==") built by comparing a Lin; the input of
    MatrixBackend.add. It has no truth value: a comparison Python can decide is a bool, never a LinRel."""

    __slots__ = ("body", "sense")

    def __init__(self, body: Lin, sense: str):
        if body.__class__ is not Lin:
            raise TypeError(f"a LinRel body is a Lin, not {type(body).__name__}")
        if sense not in _SENSE_CODE:
            raise ValueError(f"sense must be one of {tuple(_SENSE_CODE)}, got {sense!r}")
        self.body, self.sense = body, sense

    def __bool__(self):
        raise TypeError("a relation between linear expressions has no truth value; pass it to add()")

    def __repr__(self):
        return f"LinRel({self.body!r} {self.sense} 0)"


class VarBlock:
    """Indexed variables of a MatrixBackend, the counterpart of an indexed ``pe.Var``.

    ``block[key]`` is a one-term Lin; ``fix``/``setub``/``setlb`` act on that key's column like
    ``VarData.fix/setub/setlb``; ``keys()``, iteration, ``len`` and ``in`` follow the creation order."""

    __slots__ = ("_backend", "_cols", "name")

    def __init__(self, backend: MatrixBackend, name: str, cols: dict):
        self._backend, self.name, self._cols = backend, name, cols

    def __getitem__(self, key):
        return _lin([self._cols[key]], [1.0], 1, 0.0)

    def fix(self, key, value):
        self._backend._fixed[self._cols[key]] = float(value)

    def setub(self, key, ub):
        self._backend._ub[self._cols[key]] = _upper(ub)

    def setlb(self, key, lb):
        self._backend._lb[self._cols[key]] = _lower(lb)

    def keys(self):
        return self._cols.keys()

    def __iter__(self):
        return iter(self._cols)

    def __contains__(self, key):
        return key in self._cols

    def __len__(self):
        return len(self._cols)


class MatrixBackend:
    """The window model as coefficient arrays for gurobipy (the matrix engine).

    Columns are numbered in creation order; their lower/upper bounds and types grow in flat arrays, and
    ``fix`` records a value that the model applies as lb = ub (a fixed column stays a column, as a fixed
    Pyomo Var stays a Var). ``add`` appends one row as (row, col, coef) triplets plus a sense and a
    right-hand side: the body's constant moves to the right-hand side, repeated columns merge, zero
    coefficients are dropped, and a relation without terms is kept as an empty row, which the solver then
    judges with its feasibility tolerance (the FixedZero rows of batch_window.le). Storage is ``array``-based
    because a national window has ~10 million rows; nothing is converted to numpy before ``build_gurobi``.
    """

    def __init__(self, name: str):
        self.name = str(name)
        self._lb, self._ub, self._vtype, self._fixed = array("d"), array("d"), bytearray(), {}
        self._row, self._col, self._coef = array("q"), array("q"), array("d")
        self._sense, self._rhs = bytearray(), array("d")
        self._objective = None
        self._x = None
        self._names = {"c", "FixedZero"}   # the components PyomoBackend creates up front: same ncomponents()

    def _register(self, name):
        if name in self._names:
            raise RuntimeError(f"model {self.name!r} already has a component named {name!r}")
        self._names.add(name)

    def ncomponents(self) -> int:
        """Number of named components, counted as ``len(model.component_map())`` of the Pyomo engine
        (today's ``Active_{n}`` variable names are built from it)."""
        return len(self._names)

    def var(self, name, keys, *, lb=0.0, ub=INF, vtype="C") -> VarBlock:
        """A block of columns, one per distinct key in the given order (vtype "C", "I" or "B")."""
        lb, ub, code = _lower(lb), _upper(ub), ord(_vtype(vtype))
        keys = list(dict.fromkeys(keys))
        self._register(name)
        start, n = len(self._lb), len(keys)
        self._lb += array("d", [lb]) * n
        self._ub += array("d", [ub]) * n
        self._vtype += bytes([code]) * n
        return VarBlock(self, name, dict(zip(keys, range(start, start + n))))

    def scalar(self, name, *, lb=0.0, ub=INF, vtype="C") -> Lin:
        """A single named column (the ``Active_*``/``Factory_*`` variables), returned as a one-term Lin."""
        lb, ub, code = _lower(lb), _upper(ub), ord(_vtype(vtype))
        self._register(name)
        col = len(self._lb)
        self._lb.append(lb)
        self._ub.append(ub)
        self._vtype.append(code)
        return _lin([col], [1.0], 1, 0.0)

    def constant_zero(self) -> Lin:
        """An expression without terms: ``constant_zero() + a <= b`` is a row even when a and b are numbers."""
        return Lin()

    def add(self, rel: LinRel) -> None:
        """Append the row ``rel`` (see the class docstring for what is stored).

        Rejected with a ValueError, before anything is stored: a NaN or infinite coefficient, a NaN right-hand
        side, and an infinite right-hand side on the binding side (``x <= -inf``, ``x >= inf``, ``x == ±inf``).
        The pyomo engine stores such a bound at add() but raises the same ValueError ("invalid non-finite ...
        bound") when its LP writer, has_lb()/has_ub() or the record_dispatch audit reads it, so both engines fail
        before a solve. The vacuous ``x <= inf`` and ``x >= -inf`` are kept, as Pyomo keeps them."""
        if rel.__class__ is not LinRel:
            raise TypeError(f"add() takes a LinRel, not {type(rel).__name__}: a comparison Python already decided "
                            "(a bool) is handled by the caller, as batch_window.add and le do")
        body, sense = rel.body, rel.sense
        n, cols, coefs = body._n, body._cols, body._coefs
        if n == 1:
            kept, values = ((cols[0],), (coefs[0],)) if coefs[0] else ((), ())
        elif n:
            if n != len(cols):
                cols, coefs = cols[:n], coefs[:n]
            if len(set(cols)) == n and 0.0 not in coefs:   # the common row: nothing to merge or drop
                kept, values = cols, coefs
            else:
                merged = {}
                get = merged.get
                for col, coef in zip(cols, coefs):
                    merged[col] = get(col, 0.0) + coef
                kept = [col for col, coef in merged.items() if coef]
                values = [merged[col] for col in kept]
        else:
            kept = values = ()
        rhs = 0.0 - body.const
        if not math.isfinite(rhs) and not ((sense == "<=" and rhs == INF) or (sense == ">=" and rhs == -INF)):
            raise ValueError(f"invalid non-finite right-hand side {rhs} for a '{sense}' row (the pyomo engine "
                             "raises the same error when its LP writer reads this bound)")
        if not math.isfinite(sum(values)) and not all(map(math.isfinite, values)):
            raise ValueError(f"a row has a NaN or infinite coefficient: {list(values)}")
        row = len(self._rhs)
        if len(kept) == 1:
            self._row.append(row)
            self._col.append(kept[0])
            self._coef.append(values[0])
        elif kept:
            self._row += array("q", [row]) * len(kept)
            self._col.extend(kept)
            self._coef.extend(values)
        self._sense.append(_SENSE_CODE[sense])
        self._rhs.append(rhs)

    def _rows_array(self, columns, coefficients, sense, rhs):
        """Append equal-width row arrays after validating the entire batch."""
        if sense not in _SENSE_CODE:
            raise ValueError(f"unknown row sense {sense!r}")
        columns = np.asarray(columns, dtype=np.int64)
        coefficients = np.asarray(coefficients, dtype=np.float64)
        if columns.ndim != 2 or coefficients.shape != columns.shape:
            raise ValueError("row columns and coefficients must have the same two-dimensional shape")
        count, width = columns.shape
        bounds = np.broadcast_to(np.asarray(rhs, dtype=np.float64), (count,))
        if np.any((columns < 0) | (columns >= self.nvariables())):
            raise ValueError("row refers to a column outside this model")
        if not np.isfinite(coefficients).all():
            raise ValueError("a row has a NaN or infinite coefficient")
        if np.any(~np.isfinite(bounds) & ~((sense == "<=") & (bounds == INF))
                  & ~((sense == ">=") & (bounds == -INF))):
            raise ValueError("invalid non-finite right-hand side in vector rows")
        present = coefficients != 0.0
        rows = np.broadcast_to(np.arange(len(self._rhs), len(self._rhs) + count, dtype=np.int64)[:, None],
                               (count, width))[present]
        self._row.frombytes(np.ascontiguousarray(rows).tobytes())
        self._col.frombytes(np.ascontiguousarray(columns[present]).tobytes())
        self._coef.frombytes(np.ascontiguousarray(coefficients[present]).tobytes())
        self._sense.extend(bytes([_SENSE_CODE[sense]]) * count)
        self._rhs.frombytes(np.ascontiguousarray(bounds).tobytes())

    def rows_pairwise(self, cols_a, cols_b, coef_b, sense, rhs):
        """Append rows ``x[a] + sum(coef_b * x[b]) {sense} rhs`` in one numpy operation.

        A one-dimensional ``cols_b`` is one secondary column per row. A two-dimensional one permits the
        active-capacity recurrence's two secondary columns (retirement and previous active capacity).
        Scalars and length-matched arrays of coefficients and right-hand sides are accepted.
        """
        first = np.asarray(cols_a, dtype=np.int64)
        secondary = np.asarray(cols_b, dtype=np.int64)
        if first.ndim != 1 or secondary.ndim not in (1, 2) or secondary.shape[0] != len(first):
            raise ValueError("pairwise row columns must have the same row count")
        if secondary.ndim == 1:
            secondary = secondary[:, None]
        other_coef = np.asarray(coef_b, dtype=np.float64)
        if other_coef.ndim == 1 and secondary.shape[1] == 1 and len(other_coef) == len(first):
            other_coef = other_coef[:, None]
        other_coef = np.broadcast_to(other_coef, secondary.shape)
        columns = np.column_stack((first, secondary))
        coefficients = np.column_stack((np.ones(len(first)), other_coef))
        self._rows_array(columns, coefficients, sense, rhs)

    def rows_bounded(self, cols, coef, sense, rhs):
        """Append rows ``coef * x[col] {sense} rhs`` with scalar or per-row coefficients and bounds."""
        columns = np.asarray(cols, dtype=np.int64)
        if columns.ndim != 1:
            raise ValueError("bounded row columns must be one-dimensional")
        values = np.broadcast_to(np.asarray(coef, dtype=np.float64), (len(columns),))
        self._rows_array(columns[:, None], values[:, None], sense, rhs)

    def objective(self, expr: Lin | float, sense="min") -> None:
        """Set the objective (the component ``obj``); its constant becomes the gurobipy ObjCon."""
        if sense not in ("min", "max"):
            raise ValueError(f"objective sense must be 'min' or 'max', got {sense!r}")
        if expr.__class__ is Lin:
            cols, coefs, const = expr.view()
        else:
            cols, coefs, const = [], [], _number(expr)
            if const is None:
                raise TypeError(f"objective() takes a Lin or a number, not {type(expr).__name__}")
        if not math.isfinite(const) or not all(map(math.isfinite, coefs)):
            raise ValueError("non-finite objective coefficient or constant")
        self._register("obj")
        self._objective = (cols, coefs, const, sense)

    def nvariables(self) -> int:
        return len(self._lb)

    def nconstraints(self) -> int:
        return len(self._rhs)

    def _column(self, expr):
        terms = expr.terms if expr.__class__ is Lin else {}
        if len(terms) != 1 or expr.const != 0.0 or next(iter(terms.values())) != 1.0:
            raise ValueError(f"expected a single variable (block[key] or a scalar), got {expr!r}")
        return next(iter(terms))

    def lower_bound(self, expr: Lin) -> float:
        """The variable's lower bound, or its value when fixed."""
        col = self._column(expr)
        return self._fixed[col] if col in self._fixed else self._lb[col]

    def upper_bound(self, expr: Lin) -> float:
        """The variable's upper bound (at most 1 for a binary), or its value when fixed."""
        col = self._column(expr)
        if col in self._fixed:
            return self._fixed[col]
        return min(self._ub[col], 1.0) if self._vtype[col] == _BINARY else self._ub[col]

    def _matrix(self):
        from scipy import sparse

        return sparse.csr_matrix((np.array(self._coef, dtype=np.float64),
                                  (np.array(self._row, dtype=np.int64), np.array(self._col, dtype=np.int64))),
                                 shape=(len(self._rhs), len(self._lb)))

    def build_gurobi(self, env=None):
        """The model as a gurobipy.Model (one addMVar, one addMConstr on a CSR matrix); the caller solves it."""
        import gurobipy as gp

        n = len(self._lb)
        lb, ub = np.array(self._lb, dtype=np.float64), np.array(self._ub, dtype=np.float64)
        vtype = np.frombuffer(bytes(self._vtype), dtype="S1").astype("U1")
        binary = vtype == "B"
        ub[binary] = np.minimum(ub[binary], 1.0)
        if self._fixed:
            fixed = np.fromiter(self._fixed.keys(), dtype=np.int64, count=len(self._fixed))
            lb[fixed] = ub[fixed] = np.fromiter(self._fixed.values(), dtype=np.float64, count=len(self._fixed))
        cols, coefs, const, sense = self._objective or ([], [], 0.0, "min")
        obj = np.bincount(np.array(cols, dtype=np.int64), weights=np.array(coefs, dtype=np.float64), minlength=n)
        if not np.isfinite(obj).all():
            raise ValueError("non-finite objective coefficient after aggregation")
        model = gp.Model(self.name, env=env)
        try:
            x = model.addMVar(n, lb=lb, ub=ub, obj=obj, vtype=vtype)
            if len(self._rhs):
                senses = np.frombuffer(bytes(self._sense), dtype="S1").astype("U1")
                model.addMConstr(self._matrix(), x, senses, np.array(self._rhs, dtype=np.float64))
            model.ModelSense = gp.GRB.MINIMIZE if sense == "min" else gp.GRB.MAXIMIZE
            model.ObjCon = const
            model.update()
        except BaseException:
            model.dispose()
            raise
        return model

    def load_solution(self, x) -> None:
        """The solved column values (e.g. ``model.X``) that value() and max_violation() read; they must be finite."""
        x = np.array(x, dtype=np.float64)
        if x.shape != (len(self._lb),):
            raise ValueError(f"solution has shape {x.shape}, the model has {len(self._lb)} columns")
        if not np.isfinite(x).all():
            raise ValueError(f"solution has {int((~np.isfinite(x)).sum())} NaN or infinite values; a solver never returns them")
        self._x = x

    def clear_solution(self) -> None:
        """Forget the loaded solution (solver.solve_matrix calls this before every solve): until the next
        load_solution(), value() and max_violation() raise instead of reading a stale solution."""
        self._x = None

    def _solution(self):
        if self._x is None:
            raise RuntimeError("no solution loaded: call load_solution() after the solve")
        return self._x

    def value(self, expr: Lin | float) -> float:
        """``const + Σ coef·x[col]`` at the loaded solution (a number is returned as a float)."""
        if expr.__class__ is Lin:
            cols, coefs, total = expr.view()
            if not cols:
                return total
            x = self._solution()
            if len(cols) > 64:
                return float(total + np.dot(np.array(coefs, dtype=np.float64), x[np.array(cols, dtype=np.int64)]))
            for col, coef in zip(cols, coefs):
                total += coef * x.item(col)
            return total
        value = _number(expr)
        if value is None:
            raise TypeError(f"value() takes a Lin or a number, not {type(expr).__name__}")
        return value

    def max_violation(self) -> float:
        """Largest amount by which a row is violated at the loaded solution (0 when all rows hold). No row's
        check can be NaN: add() rejects NaN coefficients and right-hand sides, and load_solution() rejects
        non-finite values. The maximum still uses ``np.fmax`` (a NaN would be skipped, as the Pyomo engine's
        ``max()`` loop skips it) so that a NaN could never turn the result into ``max(0.0, nan) == 0.0`` and hide
        the other rows' violations."""
        x = self._solution()
        if not len(self._rhs):
            return 0.0
        excess = self._matrix() @ x - np.array(self._rhs, dtype=np.float64)
        sense = np.frombuffer(bytes(self._sense), dtype=np.uint8)
        violation = np.where(sense == ord("<"), excess, np.where(sense == ord(">"), -excess, np.abs(excess)))
        return float(np.fmax.reduce(violation, initial=0.0))

    def canonical(self, raw: bool = False):
        """(rows, objective, columns) without names, for reading and debugging models (small models only).

        rows: sorted ``(((col, coef), ...), sense, rhs)`` in the orientation of ``_canonical_row`` (sense
        "<=" or "=="); objective: ``(sense, ((col, coef), ...), constant)`` or None; columns: one
        ``(vtype, lb, ub, fixed value or None)`` per column in creation order. Fixed columns are folded into
        right-hand sides and the objective constant, as Pyomo's generate_standard_repn folds fixed Vars.
        Values keep 12 significant digits for reading; ``raw=True`` keeps them unrounded. Tests compare two
        models with ``canonical_equal`` (which reads the raw form), never with ``==`` on these tuples: rounding
        is not a tolerance.
        """
        value = _plain if raw else _sig
        by_row = [[] for _ in range(len(self._rhs))]
        for row, col, coef in zip(self._row, self._col, self._coef):
            by_row[row].append((col, coef))
        fixed = self._fixed
        rows = sorted(_canonical_row(pairs, _SENSE_NAME[code], rhs, fixed, value)
                      for pairs, code, rhs in zip(by_row, self._sense, self._rhs))
        objective = None
        if self._objective is not None:
            cols, coefs, const, sense = self._objective
            merged = {}
            for col, coef in zip(cols, coefs):
                merged[col] = merged.get(col, 0.0) + coef
            terms = []
            for col, coef in merged.items():
                if col in fixed:
                    const += coef * fixed[col]
                elif coef:
                    terms.append((col, value(coef)))
            objective = (sense, tuple(sorted(terms)), value(const))
        columns = []
        for col, code in enumerate(self._vtype):
            ub = min(self._ub[col], 1.0) if code == _BINARY else self._ub[col]
            fixed_value = fixed.get(col)
            columns.append((chr(code), value(self._lb[col]), value(ub),
                            None if fixed_value is None else value(fixed_value)))
        return rows, objective, columns


class PyomoVarBlock:
    """An indexed ``pe.Var`` behind the VarBlock interface; ``block[key]`` is the Pyomo VarData itself."""

    __slots__ = ("name", "var")

    def __init__(self, name: str, var):
        self.name, self.var = name, var

    def __getitem__(self, key):
        return self.var[key]

    def fix(self, key, value):
        self.var[key].fix(value)

    def setub(self, key, ub):
        self.var[key].setub(ub)

    def setlb(self, key, lb):
        _lower(lb)
        self.var[key].setlb(lb)

    def keys(self):
        return self.var.keys()

    def __iter__(self):
        return iter(self.var.keys())

    def __contains__(self, key):
        return key in self.var

    def __len__(self):
        return len(self.var)


class PyomoBackend:
    """The window model as the Pyomo ConcreteModel of today's code (the pyomo engine, solved through
    solver.solve_pyomo and its LP file). Each call creates exactly the construct batch_window.py creates:
    ``var`` a ``pe.Var(keys, domain=...)`` registered under ``name`` (bounds other than the domain's applied
    per element with setlb/setub), ``scalar`` an ``add_component(name, pe.Var(domain=...))``, ``add`` an entry
    of the ConstraintList ``c``, ``objective`` the minimised Objective ``obj``; ``c`` and the mutable Param
    ``FixedZero`` exist from the start (declaration order does not change the written LP file)."""

    def __init__(self, name: str):
        self.model = pe.ConcreteModel(name=name)
        self.model.c = pe.ConstraintList()
        self.model.FixedZero = pe.Param(initialize=0.0, mutable=True)
        self._components = []   # Var components in creation order: canonical() numbers their VarData from it

    @staticmethod
    def _bounds(variables, lb, ub):
        """Bounds other than the domain's (lb 0, no ub), element by element as today's code sets them, in ONE
        pass: ``IndexedComponent.values()`` is a one-shot iterator, so a second loop over it would see nothing."""
        set_lb, set_ub = lb is not None and lb != 0.0, ub is not None and ub != INF
        if not (set_lb or set_ub):
            return
        for vardata in variables:
            if set_lb:
                vardata.setlb(lb)
            if set_ub:
                vardata.setub(ub)

    def ncomponents(self) -> int:
        """``len(model.component_map())``, the counter in today's ``Active_{n}`` variable names."""
        return len(self.model.component_map())

    def var(self, name, keys, *, lb=0.0, ub=INF, vtype="C") -> PyomoVarBlock:
        domain = _DOMAINS[_vtype(vtype)]
        _lower(lb)
        block = pe.Var(keys, domain=domain)
        self.model.add_component(name, block)
        self._components.append(block)
        self._bounds(block.values(), lb, ub)
        return PyomoVarBlock(name, block)

    def scalar(self, name, *, lb=0.0, ub=INF, vtype="C"):
        domain = _DOMAINS[_vtype(vtype)]
        _lower(lb)
        variable = pe.Var(domain=domain)
        self.model.add_component(name, variable)
        self._components.append(variable)
        self._bounds([variable], lb, ub)
        return variable

    def constant_zero(self):
        """The mutable Param ``FixedZero`` (value 0) that keeps a failing constant comparison symbolic."""
        return self.model.FixedZero

    def add(self, rel) -> None:
        if isinstance(rel, (bool, np.bool_)):
            raise TypeError("add() takes a Pyomo relation, not a bool: a comparison Python already decided is "
                            "handled by the caller, as batch_window.add and le do")
        self.model.c.add(rel)

    def objective(self, expr, sense="min") -> None:
        if sense not in ("min", "max"):
            raise ValueError(f"objective sense must be 'min' or 'max', got {sense!r}")
        self.model.obj = pe.Objective(expr=expr, sense=pe.minimize if sense == "min" else pe.maximize)

    def nvariables(self) -> int:
        return self.model.nvariables()

    def nconstraints(self) -> int:
        return self.model.nconstraints()

    @staticmethod
    def _variable(expr):
        if not getattr(expr, "is_variable_type", lambda: False)():
            raise ValueError(f"expected a single variable (block[key] or a scalar), got {expr!r}")
        return expr

    def lower_bound(self, expr) -> float:
        """The variable's lower bound, or its value when fixed."""
        v = self._variable(expr)
        return float(v.value) if v.fixed else (-INF if v.lb is None else float(v.lb))

    def upper_bound(self, expr) -> float:
        """The variable's upper bound, or its value when fixed."""
        v = self._variable(expr)
        return float(v.value) if v.fixed else (INF if v.ub is None else float(v.ub))

    def value(self, expr):
        return pe.value(expr)

    def build_gurobi(self, env=None):
        raise NotImplementedError("the pyomo engine is solved through solver.solve_pyomo")

    def load_solution(self, x) -> None:
        raise NotImplementedError("the pyomo engine loads its solution through solver.solve_pyomo")

    def max_violation(self) -> float:
        """The constraint audit of BatchWindow.record_dispatch: largest bound violation of any active row."""
        maximum = 0.0
        for constraint in self.model.component_data_objects(pe.Constraint, active=True):
            body = pe.value(constraint.body)
            if constraint.has_lb():
                maximum = max(maximum, pe.value(constraint.lower) - body)
            if constraint.has_ub():
                maximum = max(maximum, body - pe.value(constraint.upper))
        return maximum

    def canonical(self, raw: bool = False):
        """MatrixBackend.canonical() of the same model, read from Pyomo through generate_standard_repn (compare
        two models with ``canonical_equal``). The id(VarData) -> column map is built here, on demand, so the
        production pyomo engine never pays for it."""
        from pyomo.repn import generate_standard_repn

        value = _plain if raw else _sig
        variables = [vardata for component in self._components for vardata in component.values()]
        column = {id(vardata): i for i, vardata in enumerate(variables)}

        def index(vardata):
            try:
                return column[id(vardata)]
            except KeyError:
                raise ValueError(f"variable {vardata.name} was not created through the backend") from None

        rows = []
        for constraint in self.model.component_data_objects(pe.Constraint, active=True):
            repn = generate_standard_repn(constraint.body, compute_values=True, quadratic=False)
            if repn.nonlinear_expr is not None:
                raise ValueError(f"constraint {constraint.name} is not linear")
            pairs = [(index(v), float(coef)) for v, coef in zip(repn.linear_vars, repn.linear_coefs)]
            constraint.has_lb()     # Pyomo's own bound check, as its LP writer runs it: a ValueError for a NaN
            constraint.has_ub()     # or binding infinite bound, which MatrixBackend.add rejects as well
            lower = None if constraint.lower is None else pe.value(constraint.lower)
            upper = None if constraint.upper is None else pe.value(constraint.upper)
            if constraint.equality:
                sense, bound = "==", upper
            elif lower is None and upper is not None:
                sense, bound = "<=", upper
            elif upper is None and lower is not None:
                sense, bound = ">=", lower
            else:
                raise ValueError(f"constraint {constraint.name} is ranged or has no bound")
            rows.append(_canonical_row(pairs, sense, float(bound) - float(repn.constant), {}, value))
        rows.sort()
        objective = None
        obj = self.model.component("obj")
        if obj is not None:
            repn = generate_standard_repn(obj.expr, compute_values=True, quadratic=False)
            terms = sorted((index(v), value(float(coef)))
                           for v, coef in zip(repn.linear_vars, repn.linear_coefs) if coef)
            objective = ("min" if obj.sense == pe.minimize else "max", tuple(terms), value(float(repn.constant)))
        columns = []
        for v in variables:
            vtype = "B" if v.is_binary() else "I" if v.is_integer() else "C"
            columns.append((vtype, value(-INF if v.lb is None else float(v.lb)), value(INF if v.ub is None else float(v.ub)),
                            value(float(v.value)) if v.fixed else None))
        return rows, objective, columns

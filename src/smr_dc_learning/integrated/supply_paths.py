"""Evidence cohorts, annual outside prices, and committed bridge assets.

``supply_cohorts`` describes existing load only. Required columns are cluster_id,
cohort_id, load_mw, available_from_year, contract_end_year, current_supply,
exit_cost_usd_per_kw, conversion_cost_usd_per_kw, evidence_status. A missing
contract_end_year requires contract_case (open/locked/turnover), either on the
row or as existing_load_turnover.unknown_contract_case. Turnover also requires
turnover_years; this is an explicitly structural release date, not an observation.
contract_end_year is the first year free to switch. Each MW can convert once;
its assignment and conversion charge are frozen when the SMR order executes.
base_load_year optionally identifies the stock reference year; cohort shares
scale with annual existing stock, while SMR contract MW remain fixed. The default
comes from existing_load_turnover.base_load_year or the first demand-panel year.

``outside_price_paths`` has region and/or cluster_id, option_id, year,
price_usd_per_mwh. Cluster paths take precedence over regional paths. The default
price_basis=base_energy_delivery excludes option adders and carbon; a grid path
also supplies the base for grid-priced alternatives. delivered_variable means
the option adder is already included, but carbon is still added separately.
Interpolation is linear; extrapolation requires the explicit setting
supply_paths.price_path_extrapolation=hold_last (otherwise missing years fail).
An option present in the table must cover every participating region.

Asset capacity and annual build budgets use nameplate MW. Dispatch and usable
capacity use nameplate times firm_capacity_fraction. Grid technologies share
cluster/kind build budgets and receiving-node active-capacity limits. National
build budgets are annual gross orders, distinct from optional active-MW limits.
New investment and exit cash flows occur at the start of a year, operating costs
at its end. An early lease exit pays remaining lease obligations; residual value
is a fraction of unamortized purchase capital, never of sunk incumbent capital.
Annual capacity adequacy is the same approximation used by BatchWindow, not an
hourly reliability claim. All parameter values are assumptions until sourced.
Full-lifetime assessment retains annual bridge vintages and sparse active-year
variables; this exact formulation can still be large for thousands of nodes.

Physical PPA payments have a volume-linked lifecycle ceiling as well as the
aggregate buyer budget. Baseline annual ownership and energy cash is allocated
per MW of residual load (peak residual load for pre-service/idle years). This
is an explicit proportional cost-allocation rule, not an observed tariff.
The full assessment's per-MW budget includes bridge capital, fixed O&M, leases,
exits and terminal obligations; service value is added and switching and tail
payments deducted. The shared budget still limits total actual buyer spending.
"""
from __future__ import annotations

import math
from numbers import Real
import warnings
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from smr_dc_learning.integrated.model_backend import MatrixBackend
from smr_dc_learning.integrated.params import OutsideOption

HOURS = 8760.0
NEW = "__new__"
#: initial_capacity_basis values: the incumbent grid connection equals the start-year demand, or the largest demand
#: up to and including the first year a new connection could be online (so that growth before any new asset can be
#: built is not forced into unserved energy by construction).
INITIAL_CAPACITY_BASES = ("start_year_demand_no_smr_counterfactual", "demand_through_first_connection_year_no_smr_counterfactual")


class UnsuppliedOutsideOptionWarning(RuntimeWarning):
    """An outside option of the model configuration has no supply-path technology and is never offered."""


#: capacity_allocation methods for the national annual build budgets (runner distributes them per cluster).
CAPACITY_ALLOCATIONS = ("national_2050_demand_shares", "national_demand_growth_shares", "national_level_growth_blend")


def budget_allocation_weights(demand: pd.DataFrame, method: str, *, start_year: int, reference_year: int,
                              basis: str = "demand_expected_mw", level_weight: float | None = None) -> pd.Series:
    """Per-cluster shares (summing to one) of the national annual build budgets.

    ``national_2050_demand_shares`` uses each cluster's demand level in ``reference_year``. A cluster that is
    already served at model start then receives budget in proportion to its stock rather than to what it must
    still connect, while a fast-growing cluster is starved. ``national_demand_growth_shares`` uses the demand
    increase from ``start_year`` to ``reference_year`` (negative changes count as zero); when nothing grows it
    falls back to level shares. ``national_level_growth_blend`` combines these
    separately normalized shares using the explicit ``level_weight`` in [0, 1].
    The weight is a structural scenario choice, not an empirical calibration."""
    if method not in CAPACITY_ALLOCATIONS:
        raise ValueError(f"unknown supply_paths.capacity_allocation {method!r}; choose from {CAPACITY_ALLOCATIONS}")
    if method == "national_level_growth_blend":
        if (isinstance(level_weight, bool) or not isinstance(level_weight, Real)
                or not math.isfinite(level_weight) or not 0 <= level_weight <= 1):
            raise ValueError("supply_paths.capacity_allocation_level_weight must be an explicit finite number in [0, 1]")
        level = budget_allocation_weights(demand, "national_2050_demand_shares", start_year=start_year,
                                          reference_year=reference_year, basis=basis)
        growth = budget_allocation_weights(demand, "national_demand_growth_shares", start_year=start_year,
                                           reference_year=reference_year, basis=basis)
        if level_weight == 0:
            return growth
        if level_weight == 1 or level.equals(growth):
            return level
        return float(level_weight) * level + (1. - float(level_weight)) * growth
    if level_weight is not None:
        raise ValueError("supply_paths.capacity_allocation_level_weight is only used by national_level_growth_blend")
    level = demand[demand.year == int(reference_year)].set_index("cluster_id")[basis].astype(float)
    if method == "national_2050_demand_shares" or level.empty:
        weights = level
    else:
        start = demand[demand.year == int(start_year)].set_index("cluster_id")[basis].astype(float)
        weights = (level - start.reindex(level.index).fillna(0.0)).clip(lower=0.0)
        if weights.sum() <= 0:
            weights = level
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("budget allocation requires positive demand in the reference year")
    return weights / total


@dataclass(frozen=True)
class Cohort:
    cluster_id: str
    cohort_id: str
    load_mw: float
    available_from_year: int
    unlock_year: int
    current_supply: str
    exit_cost_usd_per_kw: float
    conversion_cost_usd_per_kw: float
    evidence_status: str
    contract_case: str
    base_load_year: int

    @property
    def switching_usd_per_mw(self):
        return 1000. * (self.exit_cost_usd_per_kw + self.conversion_cost_usd_per_kw)


class SupplyInputs:
    def __init__(self, data):
        self.data, self.p = data, data.params
        self.cfg = self.p.cfg.get("supply_paths", {})
        self._initial_cache = {}
        self.cohorts = {c: [] for c in data.clusters}
        self.base_stock = {}
        self.prices = {}
        frame = data.outside_price_paths
        if frame is not None and len(frame):
            required = {"option_id", "year", "price_usd_per_mwh"}
            if not required <= set(frame):
                raise ValueError(f"outside_price_paths missing columns: {sorted(required - set(frame))}")
            grouped = {}
            for row in frame.to_dict("records"):
                scope = "cluster_id" if pd.notna(row.get("cluster_id")) else "region"
                if not pd.notna(row.get(scope)):
                    raise ValueError("outside price row requires cluster_id or region")
                key = (scope, str(row[scope]), str(row["option_id"]))
                grouped.setdefault(key, []).append(row)
            for key, rows in grouped.items():
                group = pd.DataFrame(rows)
                if group.year.duplicated().any():
                    raise ValueError(f"outside_price_paths duplicate scope/option/year: {key}")
                group = group.sort_values("year")
                values = group[["year", "price_usd_per_mwh"]].to_numpy(dtype=float)
                if not np.isfinite(values).all() or (values[:, 1] < 0).any():
                    raise ValueError("outside_price_paths requires finite nonnegative prices")
                basis = set(group.price_basis.fillna("base_energy_delivery")) if "price_basis" in group else {"base_energy_delivery"}
                if len(basis) != 1 or not basis <= {"base_energy_delivery", "delivered_variable"}:
                    raise ValueError(f"outside price path requires one valid price_basis: {key}")
                self.prices[key] = (values[:, 0], values[:, 1], next(iter(basis)))
        # Per-run memo: options, reference prices, path prices and connection years depend only on their arguments
        # and on constants of the run (cluster attributes, price paths, parameters, technologies), so each key is
        # computed once with unchanged arithmetic. Parameters must not be changed after construction.
        # They include the WTP/objective settings (cfg["wtp"], objective, wtp_scale) that ModelData's memo reads too.
        self.attrs = {c: dict(row) for c, row in data.cluster_attr.iterrows()}   # plain dicts: no pandas .loc per call
        self._options = {}          # (cluster, year) -> list[OutsideOption]
        self._reference = {}        # (cluster, year, option_id) -> OutsideOption
        self._path_price = {}       # (cluster, option, year, grid_fallback) -> (price, basis) | None
        self._connection_year = {}  # (cluster, technology) -> int
        self.technologies = self.cfg.get("technologies", {}) if self.p.supply_paths_enabled else {}
        if self.p.supply_paths_enabled and not self.technologies:
            raise ValueError("enabled supply_paths requires explicit technologies and capacity limits")
        # With supply paths, only the technology table is offered: an outside option without a technology entry
        # (gas_ccs in the base configuration) never appears. Record and warn instead of failing silently.
        self.unsupplied_outside_options = sorted(set(self.p.cfg.get("outside_options", {})) - set(self.technologies)) if self.technologies else []
        if self.unsupplied_outside_options:
            warnings.warn(f"model.outside_options {self.unsupplied_outside_options} have no supply_paths technology entry and are never "
                          "offered; add a technology or remove the option", UnsuppliedOutsideOptionWarning, stacklevel=2)
        for name, tech in self.technologies.items():
            required = {"kind", "available_from_year", "connection_start_year", "lead_years", "lifetime_years",
                        "max_new_capacity_mw", "capex_usd_per_kw", "lease_usd_per_kw_yr", "fixed_om_usd_per_kw_yr",
                        "variable_om_usd_per_mwh", "fuel_usd_per_mwh", "early_exit_cost_usd_per_kw",
                        "retirement_cost_usd_per_kw", "residual_value_fraction", "firm_capacity_fraction"}
            if not required <= set(tech):
                raise ValueError(f"bridge technology {name} missing {sorted(required - set(tech))}")
            if tech["kind"] not in ("grid", "onsite") or int(tech["lifetime_years"]) < 1:
                raise ValueError(f"invalid bridge technology {name}")
            for field in required - {"kind"}:
                value = float(tech[field])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid bridge {field}: {name}")
            if not 0 < float(tech["firm_capacity_fraction"]) <= 1 or not 0 <= float(tech["residual_value_fraction"]) <= 1:
                raise ValueError(f"invalid bridge capacity/residual fraction: {name}")
        if self.p.cohort_conversion:
            self._cohorts(data.supply_cohorts)

    def _cohorts(self, frame):
        required = {"cluster_id", "cohort_id", "load_mw", "available_from_year", "contract_end_year",
                    "current_supply", "exit_cost_usd_per_kw", "conversion_cost_usd_per_kw", "evidence_status"}
        if frame is None or frame.empty:
            if any(v > 1e-6 for v in self.data.D_exist.values()):
                raise ValueError("cohort conversion requires supply_cohorts covering existing demand")
            return
        if not required <= set(frame):
            raise ValueError(f"supply_cohorts missing columns: {sorted(required - set(frame))}")
        if frame.duplicated(["cluster_id", "cohort_id"]).any():
            raise ValueError("duplicate supply cohort")
        cfg = self.p.cfg.get("existing_load_turnover", {})
        for row in frame.to_dict("records"):
            c = row["cluster_id"]
            if c not in self.cohorts:
                continue
            for field in ("load_mw", "exit_cost_usd_per_kw", "conversion_cost_usd_per_kw", "available_from_year"):
                if not pd.notna(row[field]) or not math.isfinite(float(row[field])) or float(row[field]) < 0:
                    raise ValueError(f"invalid or missing cohort {field}")
            for field in ("cohort_id", "evidence_status", "current_supply"):
                if pd.isna(row[field]) or not str(row[field]).strip():
                    raise ValueError(f"missing cohort {field}")
            if str(row["cohort_id"]) == NEW:
                raise ValueError(f"cohort_id {NEW} is reserved for new demand")
            available = int(row["available_from_year"])
            case = "evidence"
            if pd.notna(row["contract_end_year"]):
                unlock = max(available, int(row["contract_end_year"]))
            else:
                case = row.get("contract_case")
                if case is None or pd.isna(case):
                    case = cfg.get("unknown_contract_case")
                if case not in ("open", "locked", "turnover"):
                    raise ValueError("unknown contract date requires explicit structural open/locked/turnover contract_case")
                if case == "turnover":
                    years = row.get("turnover_years", cfg.get("turnover_years"))
                    if years is None or not pd.notna(years) or float(years) <= 0:
                        raise ValueError("structural turnover requires positive turnover_years")
                    unlock = max(available, self.p.start_year) + int(years)
                else:
                    unlock = available if case == "open" else 10**9
            q = Cohort(c, str(row["cohort_id"]), float(row["load_mw"]), available, unlock,
                       str(row["current_supply"]), float(row["exit_cost_usd_per_kw"]),
                       float(row["conversion_cost_usd_per_kw"]), str(row["evidence_status"]), str(case),
                       int(row.get("base_load_year", cfg.get("base_load_year", self.data.panel.year.min()))))
            self.cohorts[c].append(q)
        for c in self.data.clusters:
            cohorts = self.cohorts[c]
            years = {q.base_load_year for q in cohorts}
            if len(years) > 1:
                raise ValueError(f"cohorts in {c} must use one base_load_year")
            year = next(iter(years), int(self.data.panel.year.min()))
            stock = self.data.panel.loc[(self.data.panel.cluster_id == c) & (self.data.panel.year == year), "demand_existing_mw"]
            if len(stock) != 1:
                raise ValueError(f"cohort base_load_year {year} missing from demand panel: {c}")
            self.base_stock[c] = float(stock.iloc[0])
            total = sum(q.load_mw for q in cohorts)
            if abs(total - self.base_stock[c]) > 1e-5:
                raise ValueError(f"supply cohorts must reconcile base-year existing demand: {c}, {year}: {total} != {self.base_stock[c]}")

    def cohort_load(self, q, year):
        base = self.base_stock[q.cluster_id]
        return q.load_mw * self.data.D_exist[q.cluster_id, year] / base if base > 0 else 0.

    def path_price(self, c, option, year, *, grid_fallback=False):
        key = (c, option, year, grid_fallback)
        if key not in self._path_price:
            self._path_price[key] = self._path_price_uncached(c, option, year, grid_fallback=grid_fallback)
        return self._path_price[key]

    def _path_price_uncached(self, c, option, year, *, grid_fallback=False):
        attr = self.attrs[c]
        region = str(attr.get("region", attr["iso"]))
        candidates = [("cluster_id", c, option), ("region", region, option)]
        if grid_fallback and option != "grid":
            candidates += [("cluster_id", c, "grid"), ("region", region, "grid")]
        key = next((k for k in candidates if k in self.prices), None)
        if key is None:
            if any(k[2] == option for k in self.prices):
                raise ValueError(f"outside_price_paths lacks region {region} for {option}")
            return None
        years, prices, basis = self.prices[key]
        if key[2] != option and basis != "base_energy_delivery":
            raise ValueError("a delivered_variable grid price cannot supply another option's base")
        if (year < years[0] or year > years[-1]) and self.cfg.get("price_path_extrapolation") != "hold_last":
            raise ValueError(f"outside price year {year} outside supplied path {key}; specify extrapolation")
        return float(np.interp(year, years, prices)) * self.p.outside_scale, basis

    def options(self, c, year):
        key = (c, year)
        if key not in self._options:
            self._options[key] = self._options_uncached(c, year)
        return self._options[key]

    def _options_uncached(self, c, year):
        attr = self.attrs[c]
        legacy = {o.option_id: o for o in self.p.outside_options(
            float(attr["outside_price_usd_per_mwh"]), str(attr["clean_firm_requirement"]), str(attr["state"]))}
        if not self.technologies:
            result = []
            for name, o in legacy.items():
                path = self.path_price(c, name, year, grid_fallback=True)
                if path is not None:
                    carbon = self.p.policy.carbon_price_usd_per_t * o.emission_t_per_mwh
                    adder = o.price_usd_per_mwh - float(attr["outside_price_usd_per_mwh"]) * self.p.outside_scale - carbon
                    o = replace(o, price_usd_per_mwh=path[0] + (adder if path[1] == "base_energy_delivery" else 0.) + carbon)
                result.append(o)
            return result
        result = []
        for name, tech in self.technologies.items():
            old = legacy.get(name)
            clean = bool(tech.get("clean_firm", old.clean_firm if old else False))
            if str(attr["clean_firm_requirement"]) == "required" and not clean:
                continue
            emissions = float(tech.get("emission_t_per_mwh", old.emission_t_per_mwh if old else 0.))
            path_value = self.path_price(c, name, year, grid_fallback=tech["kind"] == "grid")
            path = path_value[0] if path_value else None
            if path is None:
                path = (old.price_usd_per_mwh - self.p.policy.carbon_price_usd_per_t * old.emission_t_per_mwh
                        if tech["kind"] == "grid" and old else
                        float(attr["outside_price_usd_per_mwh"]) * self.p.outside_scale if tech["kind"] == "grid" else 0.)
                path += float(tech["variable_om_usd_per_mwh"]) + float(tech["fuel_usd_per_mwh"])
            elif path_value[1] == "base_energy_delivery":
                if old and tech["kind"] == "grid":
                    path += old.price_usd_per_mwh - float(attr["outside_price_usd_per_mwh"]) * self.p.outside_scale - self.p.policy.carbon_price_usd_per_t * old.emission_t_per_mwh
                path += float(tech["variable_om_usd_per_mwh"]) + float(tech["fuel_usd_per_mwh"])
            available = self.new_connection_year(c, name)
            if self.initial_capacity(c, name) > 0:
                available = self.p.start_year
            result.append(OutsideOption(name, path + self.p.policy.carbon_price_usd_per_t * emissions, clean, available, emissions))
        return result

    def objective_price(self, c, option):
        value = self.data.clean_service_value(c) if option.clean_firm and self.p.objective == "resource_net_of_service_value" else 0.0
        return option.price_usd_per_mwh - value

    def reference(self, c, year, option_id=None):
        key = (c, year, option_id)
        if key not in self._reference:
            self._reference[key] = self._reference_uncached(c, year, option_id)
        return self._reference[key]

    def _reference_uncached(self, c, year, option_id=None):
        opts = self.options(c, year)
        if option_id is not None:
            opts = [o for o in opts if o.option_id == option_id]
        if not opts:
            raise ValueError(f"no admissible outside supply for {c}: {option_id}")
        available = [o for o in opts if o.available_from_year <= year]
        return min(available or opts, key=lambda o: self.objective_price(c, o))

    def setting(self, c, technology, key, default=0.):
        tech = self.technologies[technology]
        return (tech.get(key + "_by_cluster") or {}).get(c, tech.get(key, default))

    def initial_capacity(self, c, name):
        tech = self.technologies[name]
        explicit = tech.get("existing_capacity_mw_by_cluster") or {}
        if c in explicit:
            return float(explicit[c])
        basis = self.cfg.get("initial_capacity_basis")
        if basis is not None and basis not in INITIAL_CAPACITY_BASES and basis != "explicit_cluster_capacity":
            raise ValueError(f"unknown supply_paths.initial_capacity_basis {basis!r}; choose from {INITIAL_CAPACITY_BASES}")
        if basis in INITIAL_CAPACITY_BASES:
            technology = (self.cfg.get("initial_capacity_technology_by_cluster") or {}).get(
                c, self.cfg.get("initial_capacity_technology", "grid"))
            if name != technology:
                return 0.
            key = (c, name)
            if key in self._initial_cache:
                return self._initial_cache[key]
            last = self.p.start_year
            if basis == "demand_through_first_connection_year_no_smr_counterfactual":
                # The incumbent connection is assumed to have been sized (or queued) for the load that arrives
                # before any new connection ordered at model start can be energised. An explicit
                # initial_capacity_lead_years keeps that horizon fixed when a sensitivity changes lead times.
                fixed = self.cfg.get("initial_capacity_lead_years")
                last = max(last, self.p.start_year + int(fixed) if fixed is not None else self.new_connection_year(c, name))
            peak = max(self.data.D[c, y] for y in range(self.p.start_year, last + 1) if (c, y) in self.data.D)
            self._initial_cache[key] = peak / float(tech["firm_capacity_fraction"])
            return self._initial_cache[key]
        if tech.get("existing_capacity_from_cohorts", False):
            stock = sum(q.load_mw for q in self.cohorts[c] if q.current_supply == name and q.available_from_year <= self.p.start_year)
            return stock / float(tech["firm_capacity_fraction"])
        return float(tech.get("existing_capacity_mw", 0.))

    def initial_basis(self, c, name):
        if c in (self.technologies[name].get("existing_capacity_mw_by_cluster") or {}):
            return str(self.cfg.get("initial_capacity_basis", "explicit_cluster_capacity"))
        return str(self.cfg.get("initial_capacity_basis", "existing_cohort_stock" if
                   self.technologies[name].get("existing_capacity_from_cohorts") else "explicit_technology_capacity"))

    def new_kind_limit(self, c, kind, year):
        shared = (self.cfg.get("new_capacity_mw_by_cluster_by_kind") or {}).get(kind, {})
        if c in shared:
            return self.annual_limit(shared[c], year)
        techs = [name for name, tech in self.technologies.items() if tech["kind"] == kind]
        explicit = [self.setting(c, name, "max_new_capacity_mw") for name in techs
                    if c in (self.technologies[name].get("max_new_capacity_mw_by_cluster") or {})]
        return max((self.annual_limit(value, year) for value in explicit), default=0.) if explicit else max(
            (self.annual_limit(self.setting(c, name, "max_new_capacity_mw"), year) for name in techs), default=0.)

    @staticmethod
    def annual_limit(value, year):
        if isinstance(value, dict):
            schedule = sorted((int(y), float(v)) for y, v in value.items())
            value = next((v for y, v in reversed(schedule) if y <= year), 0.)
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("supply capacity limits must be finite and nonnegative")
        return value

    def receiving_node(self, c):
        row = self.attrs[c]
        node = row.get("receiving_node_id", row.get("grid_node_id", c))
        return str(node) if pd.notna(node) else c

    def new_connection_year(self, c, name):
        key = (c, name)
        if key not in self._connection_year:
            self._connection_year[key] = self._new_connection_year_uncached(c, name)
        return self._connection_year[key]

    def _new_connection_year_uncached(self, c, name):
        attr = self.attrs[c]
        old = next((o for o in self.p.outside_options(float(attr["outside_price_usd_per_mwh"]),
                    str(attr["clean_firm_requirement"]), str(attr["state"])) if o.option_id == name), None)
        return max(int(self.setting(c, name, "available_from_year")),
                   int(self.setting(c, name, "connection_start_year")) + int(self.technologies[name]["lead_years"]),
                   old.available_from_year if old else self.p.start_year)


class _RetireExpressions:
    """Algebraic retirement volumes without storing one expression per asset-year."""

    def __init__(self, build, active, active_years):
        self.build, self.active, self.active_years = build, active, active_years

    def __getitem__(self, key):
        aid, year = key
        years = self.active_years[aid]
        previous = self.active[aid, year - 1] if year - 1 in years else self.build[aid]
        return previous - self.active[aid, year] if year in years else previous


class BridgeWindow:
    """Asset vintages attached to the actual planner MILP, never a side optimizer."""

    vectorized_rows = True

    def __init__(self, window):
        self.w, self.data, self.p = window, window.data, window.p
        self.inputs = self.data.supply
        self.assets = {}
        self.fixed = set()
        self.operating = {(c, y): 0. for c in self.data.clusters for y in window.years}
        self.cash = dict(self.operating)
        self.terminal = dict(self.operating)
        self.buyer_terminal_adjustment = {c: 0. for c in self.data.clusters}
        self._build()

    def _build(self):
        w, m, inp = self.w, self.w.m, self.inputs
        bulk = isinstance(m, MatrixBackend) and self.vectorized_rows
        eliminate_retire = bool(self.p.cfg.get("reformulations", {}).get("retire_elimination", False))
        aggregate_dispatch = bool(self.p.cfg.get("reformulations", {}).get("aggregate_dispatch", False))
        active_cols, retire_cols, previous_cols = [], [], []
        dispatch_cols, dispatch_active_cols, firm_coefs = [], [], []

        def flush_bridge_rows():
            if not active_cols:
                return
            if eliminate_retire:
                m.rows_pairwise(active_cols, previous_cols, -1., "<=", 0.)
            else:
                m.rows_pairwise(active_cols, np.column_stack((retire_cols, previous_cols)), (1., -1.), "==", 0.)
            if dispatch_cols:
                m.rows_pairwise(dispatch_cols, dispatch_active_cols, firm_coefs, "<=", 0.)
            active_cols.clear()
            retire_cols.clear()
            previous_cols.clear()
            dispatch_cols.clear()
            dispatch_active_cols.clear()
            firm_coefs.clear()

        clusters = set(self.data.clusters)
        prior = {r["asset_id"]: r for r in w.co.records.bridge_investments if r["cluster_id"] in clusters}
        nodes = {c: inp.receiving_node(c) for c in self.data.clusters}
        for c in self.data.clusters:
            admissible = {o.option_id for o in inp.options(c, w.year)}
            for name, tech in inp.technologies.items():
                if name not in admissible:
                    continue
                existing = inp.initial_capacity(c, name)
                if existing > 0:
                    aid = f"incumbent:{c}:{name}"
                    prior.setdefault(aid, dict(asset_id=aid, cluster_id=c, technology=name, kind=tech["kind"],
                        year_started=self.p.start_year, year_available=self.p.start_year,
                        retire_year=self.p.start_year + int(tech.get("existing_remaining_lifetime_years", tech["lifetime_years"])),
                        mw=existing, sunk=True, capital_cost_usd=0., initial_capacity_basis=inp.initial_basis(c, name), **self._terms(tech)))
                new_available = inp.new_connection_year(c, name)
                for t in w.years:
                    if (t < int(inp.setting(c, name, "connection_start_year"))
                            or inp.annual_limit(inp.setting(c, name, "max_new_capacity_mw"), t) == 0):
                        continue
                    online = max(t + int(tech["lead_years"]), new_available)
                    if online > w.years[-1]:
                        continue
                    aid = f"bridge:{c}:{name}:{t}"
                    if aid in prior:
                        continue
                    self.assets[aid] = dict(asset_id=aid, cluster_id=c, technology=name, kind=tech["kind"],
                        year_started=t, year_available=online, retire_year=online + int(tech["lifetime_years"]),
                        sunk=False, **self._terms(tech))
        retired = {}
        for row in w.co.records.bridge_exits:
            if row["asset_id"] in prior:
                retired[row["asset_id"]] = retired.get(row["asset_id"], 0.) + row["mw"]
        for aid, row in prior.items():
            if row["retire_year"] < w.year:
                continue
            self.assets[aid] = dict(row, remaining_mw=max(row["mw"] - retired.get(aid, 0.), 0.))
            self.fixed.add(aid)
        self.build = m.var("BridgeBuild", list(self.assets))
        active_years = {a: range(max(w.year, r["year_available"]), min(w.years[-1] + 1, r["retire_year"]))
                        for a, r in self.assets.items()}
        exit_years = {a: range(max(w.year, r["year_available"]), min(w.years[-1], r["retire_year"]) + 1)
                      for a, r in self.assets.items()}
        retire_keys = [(a, y) for a, years in exit_years.items() for y in years]
        dispatch_keys = [(a, y) for a, years in active_years.items() for y in years]
        self.dispatch_by_year, self.exits_by_year = defaultdict(list), defaultdict(list)
        for aid, y in dispatch_keys:
            self.dispatch_by_year[y].append(aid)
        for aid, y in retire_keys:
            self.exits_by_year[y].append(aid)
        self.retire = None if eliminate_retire else m.var("BridgeRetire", retire_keys)
        dispatch_groups = (list(dict.fromkeys((self.assets[aid]["cluster_id"], self.assets[aid]["technology"], y)
                                                  for aid, y in dispatch_keys)) if aggregate_dispatch else [])
        self.dispatch = m.var("BridgeDispatch", dispatch_groups if aggregate_dispatch else dispatch_keys)
        self.active = m.var("BridgeActive", dispatch_keys)
        if eliminate_retire:
            self.retire = _RetireExpressions(self.build, self.active, active_years)
        self.capacity = {}
        self.dispatch_by_technology = defaultdict(list)
        group_capacity = defaultdict(list)
        self.energy_prices = {}
        self.option_clean = {}
        builds, national_builds = defaultdict(list), defaultdict(list)
        active_new, national_active, node_capacity = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in w.co.records.bridge_investments:
            if r["cluster_id"] in clusters and not r["sunk"] and r["year_started"] in w.years:
                builds[r["cluster_id"], r["kind"], r["year_started"]].append(r["mw"])
                national_builds[r["kind"], r["year_started"]].append(r["mw"])
        self.grid_capacity = dict(self.operating)
        self.onsite_capacity = dict(self.operating)
        self.grid = dict(self.operating)
        self.onsite = dict(self.operating)
        self.clean_dispatch = dict(self.operating)
        for aid, r in self.assets.items():
            c, name = r["cluster_id"], r["technology"]
            q = self.build[aid]
            if aid in self.fixed:
                self.build.fix(aid, r["remaining_mw"])
            else:
                self.build.setub(aid, inp.annual_limit(inp.setting(c, name, "max_new_capacity_mw"), r["year_started"]))
                self.cash[c, r["year_started"]] += q * 1000. * r["capex_usd_per_kw"]
                builds[c, r["kind"], r["year_started"]].append(q)
                national_builds[r["kind"], r["year_started"]].append(q)
            for y in exit_years[aid]:
                self.cash[c, y] += self.retire[aid, y] * self.exit_cost(r, y)
            previous = q
            previous_col = self.build._cols[aid] if bulk else None
            for y in active_years[aid]:
                active = self.active[aid, y]
                if bulk:
                    active_cols.append(self.active._cols[aid, y])
                    if not eliminate_retire:
                        retire_cols.append(self.retire._cols[aid, y])
                    previous_cols.append(previous_col)
                elif eliminate_retire:
                    w.add(active <= previous)
                else:
                    w.add(active == previous - self.retire[aid, y])
                previous = active
                if bulk:
                    previous_col = self.active._cols[aid, y]
                firm = active * r["firm_capacity_fraction"]
                self.capacity[aid, y] = active
                if not r["sunk"]:
                    active_new[c, r["kind"], y].append(active)
                    national_active[r["kind"], y].append(active)
                if r["kind"] == "grid":
                    node_capacity[nodes[c], y].append(firm)
                if aggregate_dispatch:
                    group_capacity[c, name, y].append(firm)
                else:
                    self.dispatch_by_technology[c, name, y].append(self.dispatch[aid, y])
                    if bulk:
                        dispatch_cols.append(self.dispatch._cols[aid, y])
                        dispatch_active_cols.append(self.active._cols[aid, y])
                        firm_coefs.append(-r["firm_capacity_fraction"])
                    else:
                        w.add(self.dispatch[aid, y] <= firm)
                caps = self.grid_capacity if r["kind"] == "grid" else self.onsite_capacity
                caps[c, y] += firm
                if not aggregate_dispatch:
                    dispatch = self.grid if r["kind"] == "grid" else self.onsite
                    dispatch[c, y] += self.dispatch[aid, y]
                    price_key = (c, name, y)
                    if price_key not in self.energy_prices:
                        for option in inp.options(c, y):
                            self.energy_prices[c, option.option_id, y] = option.price_usd_per_mwh
                            self.option_clean[c, option.option_id, y] = option.clean_firm
                    if self.option_clean[price_key]:
                        self.clean_dispatch[c, y] += self.dispatch[aid, y]
                    price = self.energy_prices[price_key]
                    self.operating[c, y] += HOURS * price * self.dispatch[aid, y]
                self.operating[c, y] += active * 1000. * (r["fixed_om_usd_per_kw_yr"] + r["lease_usd_per_kw_yr"])
                if bulk and len(active_cols) >= 100_000:
                    flush_bridge_rows()
            if not eliminate_retire and r["retire_year"] in exit_years[aid]:
                w.add(self.retire[aid, r["retire_year"]] == previous)
            # After the demand assessment ends, an idle asset still has holding or exit costs.
            last = w.years[-1]
            if (aid, last) in self.capacity:
                exit_year = min(range(last + 1, r["retire_year"] + 1),
                                key=lambda yy: self.terminal_cost(r, last, yy, self.p.social_rate))
                obligation = self.terminal_cost(r, last, exit_year, self.p.social_rate)
                self.terminal[c, last] += self.capacity[aid, last] * obligation
                self.operating[c, last] += self.capacity[aid, last] * obligation
                buyer_rate = self.p.buyer_discount_rate
                buyer_tail = self.terminal_cost(r, last, exit_year, buyer_rate)
                self.buyer_terminal_adjustment[c] += self.capacity[aid, last] * (buyer_tail - obligation) * (1. + buyer_rate) ** -(last - w.year + 1)
        if bulk:
            flush_bridge_rows()
        if aggregate_dispatch:
            for c, name, y in dispatch_groups:
                q = self.dispatch[c, name, y]
                w.add(q <= sum(group_capacity[c, name, y]))
                self.dispatch_by_technology[c, name, y].append(q)
                kind = inp.technologies[name]["kind"]
                (self.grid if kind == "grid" else self.onsite)[c, y] += q
                if (c, name, y) not in self.energy_prices:
                    for option in inp.options(c, y):
                        self.energy_prices[c, option.option_id, y] = option.price_usd_per_mwh
                        self.option_clean[c, option.option_id, y] = option.clean_firm
                if self.option_clean[c, name, y]:
                    self.clean_dispatch[c, y] += q
                self.operating[c, y] += HOURS * self.energy_prices[c, name, y] * q
        # Technology alternatives share a physical budget; national budgets are
        # invariant to the number of clusters produced by spatial aggregation.
        kinds = sorted({tech["kind"] for tech in inp.technologies.values()})
        groups = {}
        for c in self.data.clusters:
            groups.setdefault(nodes[c], []).append(c)
        national = inp.cfg.get("national_new_capacity_mw_by_kind") or {}
        active_national_limits = inp.cfg.get("national_active_new_capacity_mw_by_kind") or {}
        active_cluster_limits = inp.cfg.get("active_new_capacity_mw_by_cluster_by_kind") or {}
        node_limits = inp.cfg.get("grid_connection_capacity_mw_by_node") or {}
        node_default = {node: sum(inp.initial_capacity(c, name) * tech["firm_capacity_fraction"] for c in clusters
                                for name, tech in inp.technologies.items() if tech["kind"] == "grid")
                        + sum(inp.new_kind_limit(c, "grid", yy) for c in clusters for yy in range(self.p.start_year, w.year))
                        for node, clusters in groups.items()}
        for y in w.years:
            for kind in kinds:
                for c in self.data.clusters:
                    w.add(sum(builds[c, kind, y]) <= inp.new_kind_limit(c, kind, y))
                    limit = active_cluster_limits.get(kind, {}).get(c)
                    if limit is not None:
                        w.add(sum(active_new[c, kind, y]) <= inp.annual_limit(limit, y))
                if kind in national:
                    w.add(sum(national_builds[kind, y]) <= inp.annual_limit(national[kind], y))
                if kind in active_national_limits:
                    w.add(sum(national_active[kind, y]) <= inp.annual_limit(active_national_limits[kind], y))
            for node, clusters in groups.items():
                node_default[node] += sum(inp.new_kind_limit(c, "grid", y) for c in clusters)
                w.add(sum(node_capacity[node, y]) <= inp.annual_limit(node_limits.get(node, node_default[node]), y))

    @staticmethod
    def _terms(tech):
        result = {k: float(tech[k]) for k in ("capex_usd_per_kw", "lease_usd_per_kw_yr", "fixed_om_usd_per_kw_yr",
                  "early_exit_cost_usd_per_kw", "retirement_cost_usd_per_kw", "residual_value_fraction", "firm_capacity_fraction")}
        result.update({k: str(tech.get(k, "unspecified_assumption")) for k in
                       ("evidence_status", "capacity_evidence_status", "cost_evidence_status", "lead_time_evidence_status")})
        return result

    @staticmethod
    def exit_components(r, year):
        remaining = max(r["retire_year"] - year, 0)
        early = r["early_exit_cost_usd_per_kw"] if remaining else 0.
        lease = remaining * r["lease_usd_per_kw_yr"]
        residual = (r["capex_usd_per_kw"] * r["residual_value_fraction"] * remaining /
                    max(r["retire_year"] - r["year_available"], 1)) if not r["sunk"] else 0.
        return dict(early_exit_cost_usd=1000. * early, lease_buyout_usd=1000. * lease,
                    retirement_cost_usd=1000. * r["retirement_cost_usd_per_kw"], residual_value_usd=1000. * residual)

    @classmethod
    def exit_cost(cls, r, year):
        values = cls.exit_components(r, year)
        return values["early_exit_cost_usd"] + values["lease_buyout_usd"] + values["retirement_cost_usd"] - values["residual_value_usd"]

    @classmethod
    def terminal_cost(cls, r, last, exit_year, rate):
        n = exit_year - last - 1
        annuity = n if rate == 0 else (1. - (1. + rate) ** -n) / rate
        holding = 1000. * (r["fixed_om_usd_per_kw_yr"] + r["lease_usd_per_kw_yr"])
        return holding * annuity + cls.exit_cost(r, exit_year) * (1. + rate) ** -n

    def buyer_pv(self, c):
        rate = self.p.buyer_discount_rate
        return sum(self.cash[c, y] * (1. + rate) ** -(y - self.w.year)
                   + self.operating[c, y] * (1. + rate) ** -(y - self.w.year + 1) for y in self.w.years) + self.buyer_terminal_adjustment[c]

    def service_value(self, c, year):
        return HOURS * self.data.clean_service_value(c) * self.clean_dispatch[c, year]

    def buyer_service_pv(self, c):
        rate = self.p.buyer_discount_rate
        return sum(self.service_value(c, y) * (1. + rate) ** -(y - self.w.year + 1) for y in self.w.years)

    def record(self, years):
        w, records = self.w, self.w.co.records
        by_cluster_year = defaultdict(list)
        aggregate_dispatch = bool(self.p.cfg.get("reformulations", {}).get("aggregate_dispatch", False))
        remaining_dispatch = ({key: max(float(w.value(self.dispatch[key])), 0.) for key in self.dispatch}
                              if aggregate_dispatch else {})
        seen = {r["asset_id"] for r in records.bridge_investments}
        for aid, r in self.assets.items():
            mw = max(float(w.value(self.build[aid])), 0.)
            if aid not in seen and (r["sunk"] or r["year_started"] in years) and mw > 1e-6:
                records.bridge_investments.append(dict(r, mw=mw,
                    capital_cost_usd=0. if r["sunk"] else mw * 1000. * r["capex_usd_per_kw"]))
        for aid, y in ((asset, year) for year in years for asset in self.exits_by_year[year]):
            mw = max(float(w.value(self.retire[aid, y])), 0.)
            if y in years and mw > 1e-6:
                r = self.assets[aid]
                records.bridge_exits.append(dict(asset_id=aid, cluster_id=r["cluster_id"], technology=r["technology"],
                    kind=r["kind"], year=y, mw=mw, cost_usd=mw * self.exit_cost(r, y),
                    **{k: mw * v for k, v in self.exit_components(r, y).items()}))
        for aid, y in ((asset, year) for year in years for asset in self.dispatch_by_year[year]):
            r = self.assets[aid]
            capacity = max(float(w.value(self.capacity[aid, y])), 0.)
            if aggregate_dispatch:
                key = (r["cluster_id"], r["technology"], y)
                mw = min(remaining_dispatch[key], capacity * r["firm_capacity_fraction"])
                remaining_dispatch[key] -= mw
            else:
                mw = max(float(w.value(self.dispatch[aid, y])), 0.)
            if mw <= 1e-8 and capacity <= 1e-8:
                continue
            price = self.energy_prices[r["cluster_id"], r["technology"], y]
            row = dict(asset_id=aid, cluster_id=r["cluster_id"], technology=r["technology"],
                kind=r["kind"], year=y, mw=mw, capacity_mw=capacity, firm_capacity_mw=capacity * r["firm_capacity_fraction"],
                price=price, variable_cost_usd=mw * HOURS * price,
                fixed_om_cost_usd=capacity * 1000. * r["fixed_om_usd_per_kw_yr"],
                lease_cost_usd=capacity * 1000. * r["lease_usd_per_kw_yr"])
            records.bridge_dispatch.append(row)
            by_cluster_year[r["cluster_id"], y].append(row)
        return by_cluster_year


class CohortAllocation:
    """Flat contract volumes and payments, split by buyer supply cohort at order."""

    def __init__(self, w):
        self.w = w
        self.rows = {}
        self.by_edge = {}
        self.by_cohort = defaultdict(list)
        self.by_cluster = defaultdict(list)
        self.new_by_cluster = defaultdict(list)
        self.buyer_limits = {}
        self.switch_cash = {(c, y): 0. for c in w.data.clusters for y in w.years}
        for k, b in w.batches.items():
            for e in b.edges:
                a = w.ea[e]
                cohorts = [None] if a.asset == "financial" else [None] + w.data.supply.cohorts[a.cluster_id]
                edge_keys = []
                for q in cohorts:
                    if q is not None and b.starts[e] < q.unlock_year:
                        continue
                    qi = q.cohort_id if q else NEW
                    key = (*k, e, qi)
                    tenor_end = min(b.starts[e] + w.p.ppa_tenor_years, b.retire)
                    rate = w.p.buyer_discount_rate
                    buyer_weights = [(1. + rate) ** -(y - k[2] + 1) for y in range(b.starts[e], tenor_end)]
                    developer_weights = [(1. + b.spec.wacc) ** -(y - k[2] + 1) for y in range(b.starts[e], tenor_end)]
                    cap = w.level_price(a.cluster_id, range(b.starts[e], tenor_end), rate, buyer=True,
                                        financial=a.asset == "financial", option_id=q.current_supply if q else None)
                    switch = q.switching_usd_per_mw if q else 0.
                    tenor = HOURS * a.haircut * sum(developer_weights)
                    buyer_tenor = HOURS * a.haircut * sum(buyer_weights)
                    switch_pv = switch * a.haircut * (1. + rate) ** -(b.starts[e] - k[2])
                    effective_cap = cap - switch_pv / buyer_tenor if buyer_tenor else 0.
                    self.rows[key] = dict(cohort=q, cap=effective_cap, tenor=tenor,
                                          switching_usd_per_generated_mw=switch * a.haircut)
                    self.by_cluster[a.cluster_id].append(key)
                    if q:
                        self.by_cohort[a.cluster_id, q.cohort_id].append(key)
                    elif a.asset != "financial":
                        self.new_by_cluster[a.cluster_id].append(key)
                    edge_keys.append(key)
                self.by_edge[k, e] = edge_keys
        m = w.m
        self.cohort_h = m.var("CohortH", list(self.rows))
        self.payment = m.var("ContractPaymentPV", list(self.rows))
        for (k, e), keys in self.by_edge.items():
            w.add(sum(self.cohort_h[key] for key in keys) == w.H[(*k, e)])
        for key, row in self.rows.items():
            k, e = key[:3], key[3]
            q, payment = self.cohort_h[key], self.payment[key]
            if w.participation and (not w.p.supply_paths_enabled or w.ea[e].asset == "financial"):
                w.add(payment / 1e6 <= row["cap"] * row["tenor"] / 1e6 * q)
            elif not w.participation:
                w.add(payment / 1e6 == max(row["cap"], 0.) * row["tenor"] / 1e6 * q)
            self.switch_cash[w.ea[e].cluster_id, w.batches[k].starts[e]] += row["switching_usd_per_generated_mw"] * q
        for c, cohorts in w.data.supply.cohorts.items():
            for cohort in cohorts:
                keys = self.by_cohort[c, cohort.cohort_id]
                old = [contract for contract in w.cluster_old[c] if contract.cohort_id == cohort.cohort_id]
                assigned = sum(contract.volume_mwh_per_year / HOURS /
                               max(w.data.supply.cohort_load(cohort, contract.delivery_start_year), 1e-12) for contract in old)
                selected = sum(w.ea[key[3]].haircut * self.cohort_h[key] /
                               max(w.data.supply.cohort_load(cohort, w.batches[key[:3]].starts[key[3]]), 1e-12) for key in keys)
                # Frozen contracts alone reduce these sums to floats; le() leaves a failing constant to the solver.
                w.le(selected + assigned, 1.)
                for y in w.years:
                    active = sum(w.ea[key[3]].haircut * self.cohort_h[key] for key in keys
                                 if w.batches[key[:3]].starts[key[3]] <= y < w.batches[key[:3]].retire)
                    active += sum(contract.volume_mwh_per_year / HOURS for contract in old if w._old_active(contract, y))
                    w.le(active, w.data.supply.cohort_load(cohort, y))

    def limit_new(self, c, year, new_demand):
        w = self.w
        new = sum(w.ea[key[3]].haircut * self.cohort_h[key] for key in self.new_by_cluster[c]
                  if w.batches[key[:3]].starts[key[3]] <= year < w.batches[key[:3]].retire)
        new += sum(contract.volume_mwh_per_year / HOURS for contract in w.cluster_old[c]
                   if contract.load_kind == "new" and w._old_active(contract, year))
        w.le(new, new_demand)

    def revenue(self, k, e):
        return sum(self.payment[key] for key in self.by_edge[k, e])

    def outside_budget_per_mw(self, baseline, c):
        """Proportional full-lifecycle budget, without an arbitrary activation MW."""
        rate = self.w.p.buyer_discount_rate
        loads = {y: max(float(baseline.value(baseline.effective[c, y] - baseline.delivered[c, y])), 0.)
                 for y in self.w.years}
        peak = max(loads.values())
        if peak == 0:
            return 0.
        denominators = {y: load if load > 0 else peak for y, load in loads.items()}
        return sum((float(baseline.value(baseline.bridge.cash[c, y])) * (1. + rate) ** -(y - self.w.year)
                    + float(baseline.value(baseline.bridge.operating[c, y])) * (1. + rate) ** -(y - self.w.year + 1))
                   / denominators[y] for y in self.w.years) + float(baseline.value(
                       baseline.bridge.buyer_terminal_adjustment[c])) / denominators[self.w.years[-1]]

    def outside_service_per_mw(self, baseline, c, start, retire):
        """Clean utility displaced only during this contract's physical service years.

        Pre-COD and post-retirement outside service remains available in both
        cases; deducting it from a contract price ceiling would count a loss
        that the contract never causes.
        """
        rate = self.w.p.buyer_discount_rate
        loads = {y: max(float(baseline.value(baseline.effective[c, y] - baseline.delivered[c, y])), 0.)
                 for y in self.w.years}
        peak = max(loads.values())
        if peak == 0:
            return 0.
        return sum(float(baseline.value(baseline.bridge.service_value(c, y)))
                   / (loads[y] if loads[y] > 0 else peak) * (1. + rate) ** -(y - self.w.year + 1)
                   for y in range(start, retire))

    def add_bridge_buyer_limits(self, baseline):
        w = self.w
        for c in w.data.clusters:
            cost = w.bridge.buyer_pv(c) - w.bridge.buyer_service_pv(c)
            allowance = float(baseline.value(baseline.bridge.buyer_pv(c) - baseline.bridge.buyer_service_pv(c)))
            unit_budget = self.outside_budget_per_mw(baseline, c)
            service_by_period = {}
            for key in self.by_cluster[c]:
                row = self.rows[key]
                k, e = key[:3], key[3]
                a, b = w.ea[e], w.batches[k]
                if a.cluster_id != c or a.asset == "financial":
                    continue
                # Payment PV is measured at the developer's order-year WACC.
                # Translate the flat price to the buyer's rate and window origin.
                rate = w.p.buyer_discount_rate
                start, end = b.starts[e], min(b.starts[e] + w.p.ppa_tenor_years, b.retire)
                buyer_tenor = HOURS * a.haircut * sum((1. + rate) ** -(y - w.year + 1) for y in range(start, end))
                switch_unit = row["switching_usd_per_generated_mw"] * (1. + rate) ** -(start - w.year)
                tail_unit = HOURS * a.haircut * b.tail_prices[e] * sum((1. + rate) ** -(y - w.year + 1) for y in range(end, b.retire))
                service_unit = HOURS * a.haircut * sum(
                    (w.data.smr_service_value(c, y) + w.p.policy.clean_firm_premium_usd_per_mwh)
                    * (1. + rate) ** -(y - w.year + 1) for y in range(start, b.retire))
                period = (start, b.retire)
                if period not in service_by_period:
                    service_by_period[period] = self.outside_service_per_mw(baseline, c, *period)
                displaced_service = a.haircut * service_by_period[period]
                row["lifecycle_cap"] = (a.haircut * unit_budget + service_unit - displaced_service - switch_unit - tail_unit) / buyer_tenor
                w.add(self.payment[key] / 1e6 <= row["lifecycle_cap"] * row["tenor"] / 1e6 * self.cohort_h[key])
                cost += self.payment[key] * buyer_tenor / row["tenor"]
                cost += self.cohort_h[key] * (switch_unit + tail_unit)
                allowance += self.cohort_h[key] * service_unit
            w.add(cost / 1e6 <= allowance / 1e6)
            self.buyer_limits[c] = (cost, allowance)

    def contract_cap(self, key):
        """Marginal flat-price ceiling with other contracts held at the selected terms.

        With physical bridge assets, the cluster's actual outside-only lifecycle
        budget includes capital and fixed costs. A fuel-only price cap would
        incorrectly reject replacements that save those avoidable fixed costs.
        """
        w, row = self.w, self.rows[key]
        c = w.ea[key[3]].cluster_id
        if not w.p.supply_paths_enabled or not w.participation or w.ea[key[3]].asset == "financial":
            return row["cap"]
        cost, allowance = self.buyer_limits[c]
        mw = w.value(self.cohort_h[key])
        b = w.batches[key[:3]]
        start = b.starts[key[3]]
        end = min(start + w.p.ppa_tenor_years, b.retire)
        buyer_volume = HOURS * w.ea[key[3]].haircut * mw * sum(
            (1. + w.p.buyer_discount_rate) ** -(y - w.year + 1) for y in range(start, end))
        price = w.value(self.payment[key]) / (row["tenor"] * mw)
        return min(row["lifecycle_cap"], price + max(w.value(allowance - cost), 0.) / buyer_volume)

"""Learning cases, cost curves, design parameters, supply-chain caps and the orderbook-driven learning clock
of the national planner.

The component sets of the learning layer are the project's single SMR cost / learning parameterisation (INL GN-COA
component costs x the workbook's component learning rates, Harrison Eq. 5b, factory and site buckets). The learning
cases are the workbook's own tiers (none / low / base / high); the Monte Carlo priors add FOAK escalation and
learning-rate multipliers. ``LearningState`` counts national experience that advances only with executed firm
orders (``order`` clock) or commissioned modules (``cod`` clock): learning never flows back from unsigned demand or
from later, cheaper units (costs are frozen when an order is placed).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from smr_dc_learning.learning import aggregate, designs

LEARNING_CASES = ("none", "base", "low", "high")


def apply_learning_case(cs: aggregate.ComponentSet, case: str, *, factory_lr_multiplier: float = 1.0,
                        onsite_lr_multiplier: float = 1.0, foak_escalation: float = 0.0) -> aggregate.ComponentSet:
    """Workbook learning tier (``lr_low`` / ``lr_base`` / ``lr_high`` per component, ``none`` = no learning) with
    the Monte Carlo multipliers on the factory / onsite buckets and the FOAK escalation on every first-unit cost."""
    if case not in LEARNING_CASES:
        raise ValueError(f"unknown learning case {case!r}; choose from {LEARNING_CASES}")
    comps = []
    for c in cs.components:
        if case == "none":
            k = 1.0
        elif case in ("low", "high"):
            k = 1.0 - getattr(c, {"low": "lr_low", "high": "lr_high"}[case])
        else:
            k = c.k
        lr = 1.0 - k
        if lr > 0:
            lr = lr * (factory_lr_multiplier if c.bucket == "factory" else onsite_lr_multiplier)
            k = 1.0 - min(lr, 0.95)
        clock = c.clock
        if k < 1.0 and clock == "none":            # a tier that learns must learn on some clock
            clock = "factory" if c.bucket == "factory" else "site"
        # The factory clock also identifies the physical capital bucket. A
        # constant factory component still belongs to the factory, not onsite.
        if k == 1.0 and c.bucket != "factory":
            clock = "none"
        comps.append(replace(c, k=k, clock=clock, c1=c.c1 * (1.0 + foak_escalation)))
    return aggregate.ComponentSet(cs.design, cs.block_id, comps, cs.dollar_year, cs.unit,
                                  dict(cs.meta or {}, lr_case=case, foak_escalation=foak_escalation,
                                       factory_lr_multiplier=factory_lr_multiplier, onsite_lr_multiplier=onsite_lr_multiplier))


def build_component_sets(root: Path, design_keys: list[str], case: str, *, calibrate: bool = True, use_conditional: bool = False,
                         **case_kw) -> dict[str, aggregate.ComponentSet]:
    lr_wb = root / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx"
    inl_wb = root / "data/inputs/components/INL-RPT-24-77048-R1.xlsx"
    out = {}
    for key in design_keys:
        cs = designs.build_design_component_set(key, lr_wb, inl_wb, calibrate=calibrate, use_conditional=use_conditional)
        out[key] = apply_learning_case(cs, case, **case_kw)
    return out


@dataclass(frozen=True)
class DesignParams:
    """Parameters of one 77 MWe reactor module, the integer deployment unit."""

    name: str
    cap_mwe: float
    cap_mwt: float
    msl_frac: float
    fom_usd_per_kwe_yr: float
    vom_usd_per_mwh: float
    fuel_usd_per_mwh: float
    construction_years: int
    lifetime_years: int
    max_modules: int
    availability: float = 1.0
    fuel_class: str = "leu"
    first_core_thm_per_mwe: float = 0.0        # tonnes heavy metal per MWe loaded at COD
    reload_thm_per_mwe_yr: float = 0.0         # tonnes heavy metal per MWe-year while operating
    dollar_year: int | None = None             # money basis of FOM / VOM / fuel

    @property
    def vc_usd_per_mwh(self) -> float:
        return self.vom_usd_per_mwh + self.fuel_usd_per_mwh


def design_params(design_keys: list[str], availability: float, construction_delay_years: int = 0,
                  max_modules: dict[str, int] | None = None, *, price_index: dict[int, float] | None = None,
                  basis_year: int | None = None) -> dict[str, DesignParams]:
    """Individual-module parameters; a site may order any feasible integer count.

    With ``price_index`` and ``basis_year`` the FOM / VOM / fuel costs are converted from the design's
    ``om_dollar_year`` to ``basis_year`` dollars (the planner always passes both); otherwise they stay in
    their source dollar year, which ``DesignParams.dollar_year`` records.
    """
    out = {}
    for key in design_keys:
        spec = designs.ARCHETYPES[key]
        o = spec.ops
        maxmod = max(1, int(o["max_modules"]))
        if max_modules and key in max_modules:
            maxmod = int(max_modules[key])
        source_year = spec.om_dollar_year
        factor, dollar_year = 1.0, source_year
        if price_index and basis_year is not None:
            if source_year is None:
                raise ValueError(f"design {key}: om_dollar_year is required to convert O&M and fuel to {basis_year} USD")
            factor, dollar_year = float(price_index[int(basis_year)]) / float(price_index[int(source_year)]), int(basis_year)
        out[key] = DesignParams(
            name=key, cap_mwe=spec.cap_mwe, cap_mwt=spec.cap_mwt, msl_frac=float(o["msl_frac"]),
            fom_usd_per_kwe_yr=float(o["fom_usd_per_kwe_yr"]) * factor, vom_usd_per_mwh=float(o["vom_usd_per_mwh"]) * factor,
            fuel_usd_per_mwh=float(o["fuel_usd_per_mwh"]) * factor,
            construction_years=int(o["construction_years"]) + int(construction_delay_years),
            lifetime_years=int(o["lifetime_years"]), max_modules=maxmod, availability=float(availability),
            fuel_class=str(o.get("fuel_class", "leu")), first_core_thm_per_mwe=float(o.get("first_core_thm_per_mwe", 0.0)),
            reload_thm_per_mwe_yr=float(o.get("reload_thm_per_mwe_yr", 0.0)), dollar_year=dollar_year)
    return out


def interpolate_path(anchors: dict, years: range | list[int], *, scale: float = 1.0) -> dict[int, float]:
    """Yearly path from ``{year: value}`` anchors: linear between anchors, the first value before the first anchor,
    the last value after the last anchor (so a rising anchor set rises year by year and then holds)."""
    pts = sorted((int(k), float(v)) for k, v in anchors.items())
    if not pts:
        raise ValueError("a path needs at least one anchor year")
    xs = np.array([k for k, _ in pts], dtype=float)
    ys = np.array([v for _, v in pts], dtype=float)
    return {int(y): float(np.interp(float(y), xs, ys)) * scale for y in years}


def manufacturing_caps(design_keys: list[str], start_year: int, growth: float, years: range,
                       initial: dict[str, int] | None = None, paths: dict[str, dict] | None = None) -> dict[str, dict[int, int]]:
    """Individual reactor modules per design and calendar year.

    Default: the design's initial cap (``mfg_limit_2030_modules``, or ``initial``) growing at ``growth`` per year (Vanatta
    2025 convention). A design listed in ``paths`` (``{design: {year: modules}}``) uses the
    explicit anchor path instead (linear interpolation, hold last), i.e. a factory build-out schedule."""
    out = {}
    for key in design_keys:
        if paths and key in paths and paths[key]:
            out[key] = {y: int(np.floor(v + 1e-9)) for y, v in interpolate_path(paths[key], years).items()}
            continue
        o = designs.ARCHETYPES[key].ops
        base = int(initial[key]) if initial and key in initial else max(1, int(o.get("mfg_limit_2030_modules", 1)))
        out[key] = {int(y): int(np.floor(base * (1.0 + growth) ** max(0, y - start_year))) for y in years}
    return out


def fuel_supply_paths(cfg: dict | None, years: range, *, multiplier: float = 1.0) -> dict[str, dict[int, float]]:
    """Tonnes of heavy metal per fuel class and year from ``model.fuel_supply.classes`` (anchor years, interpolated,
    held after the last anchor); empty when the block is disabled. ``multiplier`` is the Monte Carlo prior."""
    if not cfg or not cfg.get("enabled", False):
        return {}
    out = {}
    for fuel_class, spec in (cfg.get("classes") or {}).items():
        if fuel_class not in designs.FUEL_CLASSES:
            raise ValueError(f"unknown fuel class {fuel_class!r}; choose from {designs.FUEL_CLASSES}")
        out[str(fuel_class)] = interpolate_path(spec["supply_path_thm_per_yr"], years, scale=float(multiplier))
    return out


def first_commercial_years(design_keys: list[str], override: dict[str, int] | None = None) -> dict[str, int]:
    out = {k: int(designs.ARCHETYPES[k].ops.get("first_commercial_year", 2030)) for k in design_keys}
    out.update({k: int(v) for k, v in (override or {}).items()})
    return out


@dataclass
class LearningState:
    """National module counts: ordered (order clock) or commissioned (COD clock)."""

    sets: dict[str, aggregate.ComponentSet]
    clock: str = "order"                                        # order | cod
    ordered: dict[str, int] = field(default_factory=dict)
    commissioned: dict[str, int] = field(default_factory=dict)
    pending_cod: list[tuple[int, str, int]] = field(default_factory=list)   # (cod_year, design, modules)

    def __post_init__(self):
        if self.clock not in ("order", "cod"):
            raise ValueError("learning clock must be 'order' or 'cod'")
        for k in self.sets:
            self.ordered.setdefault(k, 0)
            self.commissioned.setdefault(k, 0)

    def units(self, design: str) -> int:
        return self.ordered[design] if self.clock == "order" else self.commissioned[design]

    @property
    def dollar_year(self) -> int:
        """Dollar year of the component costs (INL workbook basis recorded in the component-set metadata)."""
        years = {int((cs.meta or {}).get("foak_dollar_year", 2022)) for cs in self.sets.values()}
        if len(years) > 1:
            raise ValueError(f"component sets carry different dollar years {sorted(years)}")
        return years.pop() if years else 2022

    def factory_cost(self, design: str) -> float:
        """Factory cost (USD/kWe, component dollar year) of the next national module."""
        return float(self.sets[design].factory_cost(self.units(design) + 1))

    def onsite_cost(self, design: str, site_module_index: int) -> float:
        """Onsite cost at the ``site_module_index``-th module experience index (1-based).

        The caller counts completed modules at the site's COD milestone, or
        ordered modules when that explicit alternative is selected.
        """
        return float(self.sets[design].onsite_cost(max(1, int(site_module_index))))

    def record_orders(self, year: int, orders: dict[str, int], construction_years: dict[str, int]) -> None:
        for d, n in orders.items():
            if n <= 0:
                continue
            self.ordered[d] += int(n)
            self.pending_cod.append((int(year) + int(construction_years[d]), d, int(n)))

    def advance_to(self, year: int) -> None:
        """Move every pending COD at or before ``year`` into the commissioned count.

        A module is in service from the start of its COD year (the window MILP operates it for
        ``cod_year <= y < retire_year``), so the planner calls ``advance_to(tau)`` before deciding
        year ``tau``; the site COD milestone (``Coordinator._site_onsite_index``) uses the same cutoff.
        """
        keep = []
        for cod, d, n in self.pending_cod:
            if cod <= int(year):
                self.commissioned[d] += n
            else:
                keep.append((cod, d, n))
        self.pending_cod = keep

    def snapshot(self) -> dict:
        return dict(clock=self.clock, ordered=dict(self.ordered), commissioned=dict(self.commissioned),
                    factory_cost_next={d: self.factory_cost(d) for d in self.sets})

    def checkpoint_state(self) -> dict:
        """Complete mutable clocks, including modules not yet commissioned."""
        return dict(clock=self.clock, ordered=dict(self.ordered), commissioned=dict(self.commissioned),
                    pending_cod=[list(row) for row in self.pending_cod])

    def restore_checkpoint(self, state: dict) -> None:
        if set(state) != {"clock", "ordered", "commissioned", "pending_cod"} or state["clock"] != self.clock:
            raise ValueError("checkpoint learning clock/schema differs")
        for name in ("ordered", "commissioned"):
            if (not isinstance(state[name], dict) or set(state[name]) != set(self.sets)
                    or any(type(n) is not int or n < 0 for n in state[name].values())):
                raise ValueError("checkpoint learning counts are invalid")
        pending = state["pending_cod"]
        if (not isinstance(pending, list) or any(not isinstance(row, list) or len(row) != 3
                or type(row[0]) is not int or row[1] not in self.sets
                or type(row[2]) is not int or row[2] <= 0 for row in pending)):
            raise ValueError("checkpoint pending COD queue is invalid")
        for design in self.sets:
            if state["ordered"][design] != state["commissioned"][design] + sum(n for _, d, n in pending if d == design):
                raise ValueError("checkpoint learning counts do not reconcile pending COD")
        self.ordered, self.commissioned = dict(state["ordered"]), dict(state["commissioned"])
        self.pending_cod = [tuple(row) for row in pending]

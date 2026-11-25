"""Policy instruments as objects.

Each instrument enters the economics in one place only, so the ledgers cannot double count:

* ITC (48E-like) reduces the capital of batches whose construction starts in a schedule year (order year in this
  model) and is received when the batch is placed in service; eligibility conditions (prevailing wage etc.) are not
  modelled, the schedule is a simplified scenario;
* PTC adds revenue per generated MWh for ``ptc_years`` after COD, only for orders inside ``ptc_order_years``, at the
  ``ptc_phase_down`` share of the full rate for the listed order years;
* a capital grant is a public transfer per kW received at order (optionally limited by a budget pool);
* a loan guarantee lowers the project WACC (no cash transfer; reported as borrower saving, not public cash);
* a carbon price is applied to every outside option through its own emission factor;
* a clean-firm premium is a buyer-side payment (tariff / procurement mandate): it raises the buyer cap and the
  buyer bill, never the resource-cost objective;
* a manufacturing grant changes factory economics and is passed through to project CAPEX only by the recorded share;
* state-gate delays and an interconnection lead-time factor change timing, not money.

Policy money is stated in the dollar year given by ``dollar_year`` and deflated to the model cost basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml


def expand_schedule(raw) -> dict[int, float]:
    if raw is None:
        return {}
    if isinstance(raw, dict) and {"start", "end", "value"} <= set(raw):
        return {int(y): float(raw["value"]) for y in range(int(raw["start"]), int(raw["end"]) + 1)}
    return {int(k): float(v) for k, v in dict(raw).items()}


def shift_phase_down(schedule: dict[int, float], shift: int) -> dict[int, float]:
    """Move a schedule's phase-down by ``shift`` years while its first eligible year stays fixed.

    The plateau is every year up to the first year whose value falls below the schedule maximum. A
    positive shift repeats the full value over the added plateau years; a negative shift starts the
    reduced values earlier and drops the tail. A schedule without a phase-down only changes length.
    """
    if not schedule or shift == 0:
        return dict(schedule)
    years = sorted(int(y) for y in schedule)
    full = max(schedule.values())
    phase_start = next((y for y in years if schedule[y] < full), years[-1] + 1)
    out = {}
    for y in range(years[0], years[-1] + shift + 1):
        if y < phase_start + shift:
            out[y] = float(schedule.get(min(y, phase_start - 1), full))
        else:
            out[y] = float(schedule.get(y - shift, 0.0))
    return out


@dataclass(frozen=True)
class PolicyCase:
    case_id: str
    label: str = ""
    itc_schedule: dict[int, float] = field(default_factory=dict)      # construction-start (order) year -> ITC fraction
    ptc_usd_per_mwh: float = 0.0
    ptc_years: int = 10
    ptc_order_years: tuple[int, int] | None = None
    ptc_phase_down: dict[int, float] = field(default_factory=dict)   # order year -> share of the full PTC (unlisted: 1)
    carbon_price_usd_per_t: float = 0.0
    clean_firm_premium_usd_per_mwh: float = 0.0
    wacc_reduction: float = 0.0
    grant_usd_per_kw: float = 0.0
    public_budget_usd: float | None = None
    state_gate_delay_years: dict[int, int] | None = None
    lead_time_factor: float = 1.0
    support_sunset_year: int | None = None
    manufacturing_grant_usd_per_kw: float = 0.0
    manufacturing_grant_pass_through: float = 0.0
    allow_itc_and_ptc: bool = False
    dollar_year: int = 2024                                           # dollar year of ptc / grant / premium / carbon values
    public_budget_dollar_year: int | None = None                     # dollar year of public_budget_usd (None = dollar_year)
    market_support: tuple[str, ...] = ()                              # derived: instruments that are policy-driven market support

    def __post_init__(self):
        if self.ptc_usd_per_mwh > 0 and any(v > 0 for v in self.itc_schedule.values()) and not self.allow_itc_and_ptc:
            raise ValueError(f"{self.case_id}: ITC and PTC cannot both be active unless allow_itc_and_ptc is set")

    def itc(self, order_year: int) -> float:
        return float(self.itc_schedule.get(int(order_year), 0.0))

    def ptc_eligible(self, order_year: int) -> bool:
        if self.ptc_usd_per_mwh <= 0:
            return False
        if self.ptc_order_years is None:
            return True
        return self.ptc_order_years[0] <= int(order_year) <= self.ptc_order_years[1]

    def ptc_value(self, order_year: int) -> float:
        """Credit per generated MWh of an order placed in ``order_year``: the full rate times its phase-down share."""
        if not self.ptc_eligible(order_year):
            return 0.0
        return float(self.ptc_usd_per_mwh) * float(self.ptc_phase_down.get(int(order_year), 1.0))

    def ptc_rate(self, order_year: int, *, cod_year: int, operating_year: int) -> float:
        """Credit per generated MWh for a frozen order in a COD-based operating year.

        Delivery delays do not extend eligibility, and an order-policy sunset
        does not terminate the already qualified batch's operating credit. Cash
        is paid at the end of this operating year under the finance convention.
        Use the policy terms frozen when the batch was committed.
        """
        age = int(operating_year) - int(cod_year)
        return self.ptc_value(order_year) if 0 <= age < int(self.ptc_years) else 0.0

    def grant(self, order_year: int) -> float:
        if self.grant_usd_per_kw <= 0:
            return 0.0
        if self.support_sunset_year is not None and int(order_year) > self.support_sunset_year:
            return 0.0
        return float(self.grant_usd_per_kw)

    def capex_pass_through_usd_per_kw(self) -> float:
        return float(self.manufacturing_grant_usd_per_kw * self.manufacturing_grant_pass_through)

    def guarantee_active(self, order_year: int) -> bool:
        return self.wacc_reduction > 0 and (self.support_sunset_year is None or int(order_year) <= self.support_sunset_year)

    def project_supported(self, order_year: int) -> bool:
        """True when an order in ``order_year`` receives any project-level instrument (ITC, PTC, grant, guarantee)."""
        y = int(order_year)
        return self.itc(y) > 0 or self.ptc_eligible(y) or self.grant(y) > 0 or self.guarantee_active(y)

    def policy_dependent(self, order_year: int) -> bool:
        """True when any policy-driven support is active in ``order_year``: project-level instruments or policy-type
        market support (carbon price, mandated clean-firm premium)."""
        return self.project_supported(order_year) or self.carbon_price_usd_per_t > 0 or self.clean_firm_premium_usd_per_mwh > 0

    def wacc(self, base_wacc: float, order_year: int) -> float:
        if self.guarantee_active(order_year):
            return max(0.005, float(base_wacc) - float(self.wacc_reduction))
        return float(base_wacc)

    def deflated(self, index: dict[int, float], basis_year: int) -> PolicyCase:
        """Money values converted from ``dollar_year`` to ``basis_year`` with the price index."""
        f = float(index[int(basis_year)]) / float(index[int(self.dollar_year)])
        budget_year = self.dollar_year if self.public_budget_dollar_year is None else self.public_budget_dollar_year
        fb = float(index[int(basis_year)]) / float(index[int(budget_year)])
        return replace(self, ptc_usd_per_mwh=self.ptc_usd_per_mwh * f, grant_usd_per_kw=self.grant_usd_per_kw * f,
                       clean_firm_premium_usd_per_mwh=self.clean_firm_premium_usd_per_mwh * f, carbon_price_usd_per_t=self.carbon_price_usd_per_t * f,
                       public_budget_usd=None if self.public_budget_usd is None else self.public_budget_usd * fb,
                       manufacturing_grant_usd_per_kw=self.manufacturing_grant_usd_per_kw * f, dollar_year=int(basis_year),
                       public_budget_dollar_year=None if self.public_budget_dollar_year is None else int(basis_year))

    def with_draw(self, draw: dict) -> PolicyCase:
        """Apply the policy priors of a Monte Carlo draw: phase-down / sunset shift and credit-value haircut.

        The shift moves the *expiry* side of every instrument: the ITC phase-down steps, the end of the
        PTC order-year window and the support sunset. Eligibility starts never move, because the prior
        describes legislative uncertainty about the phase-down, not about when support begins: a positive
        shift extends the full-value plateau, a negative shift starts the phase-down earlier.
        """
        shift = int(round(float(draw.get("policy_sunset_shift_years", 0.0))))
        # A no-project-support case has no expiry to perturb. Moving its reporting
        # reference year would create a spurious commercialization-window effect.
        if not (any(v > 0 for v in self.itc_schedule.values()) or self.ptc_usd_per_mwh > 0
                or self.grant_usd_per_kw > 0 or self.wacc_reduction > 0):
            shift = 0
        mult = float(draw.get("policy_credit_value_multiplier", 1.0))
        sched = {y: v * mult for y, v in shift_phase_down(self.itc_schedule, shift).items()}
        sunset = None if self.support_sunset_year is None else self.support_sunset_year + shift
        ptc_window = None if self.ptc_order_years is None else (
            self.ptc_order_years[0], max(self.ptc_order_years[0], self.ptc_order_years[1] + shift))
        phase = {int(y) + shift: v for y, v in self.ptc_phase_down.items()}
        return replace(self, itc_schedule=sched, ptc_usd_per_mwh=self.ptc_usd_per_mwh * mult, support_sunset_year=sunset, ptc_order_years=ptc_window,
                       ptc_phase_down=phase)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["itc_schedule"] = {int(k): float(v) for k, v in self.itc_schedule.items()}
        # Recompute built-in categories after replace(), draw application or
        # deflation, while retaining any independently supplied manual labels.
        active = {"carbon_price": self.carbon_price_usd_per_t > 0,
                  "clean_firm_premium": self.clean_firm_premium_usd_per_mwh > 0}
        manual = [tag for tag in self.market_support if tag not in active]
        d["market_support"] = list(dict.fromkeys(manual + [tag for tag, enabled in active.items() if enabled]))
        return d


def _from_raw(case_id: str, raw: dict) -> PolicyCase:
    raw = dict(raw)
    kw = dict(case_id=case_id, label=str(raw.pop("label", "")), itc_schedule=expand_schedule(raw.pop("itc_schedule", None)))
    if "ptc_order_years" in raw:
        v = raw.pop("ptc_order_years")
        kw["ptc_order_years"] = None if v is None else (int(v[0]), int(v[1]))
    if "ptc_phase_down" in raw:
        v = raw.pop("ptc_phase_down")
        kw["ptc_phase_down"] = {} if v is None else {int(k): float(x) for k, x in v.items()}
    if "state_gate_delay_years" in raw:
        v = raw.pop("state_gate_delay_years")
        kw["state_gate_delay_years"] = None if v is None else {int(k): int(x) for k, x in v.items()}
    known = set(PolicyCase.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"policy case {case_id}: unknown fields {sorted(unknown)}")
    kw.update(raw)
    market = []
    if float(kw.get("carbon_price_usd_per_t", 0.0)) > 0:
        market.append("carbon_price")
    if float(kw.get("clean_firm_premium_usd_per_mwh", 0.0)) > 0:
        market.append("clean_firm_premium")
    kw["market_support"] = tuple(market)
    return PolicyCase(**kw)


def load_policy_cases(path: Path | str) -> dict[str, PolicyCase]:
    raw = yaml.safe_load(open(path))
    return {cid: _from_raw(cid, spec) for cid, spec in raw["cases"].items()}


def default_case(path: Path | str) -> str:
    return str(yaml.safe_load(open(path)).get("default_case", "P0_48e"))

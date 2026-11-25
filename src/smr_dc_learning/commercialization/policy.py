"""Policy packages as parameter effects.

Reuses smr_dc_learning.integrated.policy.PolicyCase and config/integrated/policy_cases.yaml, deflated to 2024 USD.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from smr_dc_learning.integrated.policy import load_policy_cases

BASIS_YEAR = 2024


@dataclass(frozen=True)
class PolicyEffects:
    case_id: str
    itc: dict
    ptc_usd_per_mwh: float
    ptc_years: int
    ptc_order_years: tuple | None
    ptc_share: dict                       # order year -> share of the full PTC (the 45Y phase-down; unlisted: 1)
    grant_usd_per_kw: dict
    wacc: dict
    carbon_usd_per_t: float
    mandated_premium_usd_per_mwh: float
    lead_time_factor: float
    supported: dict
    sunset_year: int | None

    def ptc_eligible(self, order_year: int) -> bool:
        if self.ptc_usd_per_mwh <= 0:
            return False
        if self.ptc_order_years is None:
            return True
        return self.ptc_order_years[0] <= int(order_year) <= self.ptc_order_years[1]

    def ptc_value(self, order_year: int) -> float:
        return float(self.ptc_usd_per_mwh) * float(self.ptc_share.get(int(order_year), 1.0)) if self.ptc_eligible(order_year) else 0.0


def check_l3_policy(root: Path, cfg: dict) -> None:
    """Lens public_min_support: its flexible support replaces project-specific support (ITC, PTC, grant, loan guarantee),
    so the policy case must grant none in any order year (PolicyCase.project_supported). Reads the policy table only, so
    config.validate runs it before any input is loaded; the error names the cases that qualify."""
    h = cfg["horizon"]
    years = range(int(h["first_order_year"]), int(h["last_order_year"]) + 1)
    cases = load_policy_cases(Path(root) / cfg["inputs"]["policy_cases"])
    free = [cid for cid, case in cases.items() if not any(case.project_supported(y) for y in years)]
    case_id = cfg["policy"]["case"]
    if case_id not in cases or any(cases[case_id].project_supported(y) for y in years):
        what = "is not a policy case" if case_id not in cases else "has project-specific support in an order year"
        raise ValueError(f"lens public_min_support needs a policy case without project-specific support, one of {free} "
                         f"(the flexible support replaces it); policy.case {case_id!r} {what}")


def load_policy(root: Path, cfg: dict, price_index: dict[int, float], years: list[int]) -> PolicyEffects:
    case_id = cfg["policy"]["case"]
    cases = load_policy_cases(Path(root) / cfg["inputs"]["policy_cases"])
    if case_id not in cases:
        raise KeyError(f"unknown policy case {case_id!r}")
    case = cases[case_id].deflated(price_index, BASIS_YEAR)
    unmapped = [name for name, active in (("public_budget_usd", case.public_budget_usd is not None),
                                          ("state_gate_delay_years", bool(case.state_gate_delay_years)),
                                          ("manufacturing_grant_usd_per_kw", case.manufacturing_grant_usd_per_kw > 0)) if active]
    if unmapped:
        raise NotImplementedError(f"policy case {case_id}: {', '.join(unmapped)} not modelled (grant pools, state-gate "
                                  "delays and manufacturing grants); use siting.earliest_order_year_shift for timing sensitivities")
    base_wacc = float(cfg["finance"]["wacc"])
    supported = {int(y): bool(case.project_supported(y)) for y in years}
    sunset = max((y for y, s in supported.items() if s), default=None)
    return PolicyEffects(
        case_id=case_id,
        itc={int(y): case.itc(y) for y in years},
        ptc_usd_per_mwh=float(case.ptc_usd_per_mwh),
        ptc_years=int(case.ptc_years),
        ptc_order_years=None if case.ptc_order_years is None else tuple(int(v) for v in case.ptc_order_years),
        ptc_share={int(y): float(v) for y, v in case.ptc_phase_down.items()},
        grant_usd_per_kw={int(y): case.grant(y) for y in years},
        wacc={int(y): case.wacc(base_wacc, y) for y in years},
        carbon_usd_per_t=float(case.carbon_price_usd_per_t),
        mandated_premium_usd_per_mwh=float(case.clean_firm_premium_usd_per_mwh),
        lead_time_factor=float(case.lead_time_factor),
        supported=supported,
        sunset_year=sunset,
    )

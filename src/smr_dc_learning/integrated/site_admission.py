"""Run-only siting scenarios; these are not nationwide legal certifications.

The MN case excludes new 77 MWe reactor sites without a documented exemption
under Minn. Stat. 216B.2421 subd.2 and 216B.243 subds.2,3b,8. Other states are
not assessed. It never changes saved candidate tables or policy timing.
"""
from __future__ import annotations

import pandas as pd

BASELINE = "conditional_research"
MN_CURRENT_LAW = "mn_current_law_no_documented_exemption"
SCENARIOS = (BASELINE, MN_CURRENT_LAW)
US_STATE_CODES = frozenset("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())


def scenario(model_cfg: dict) -> str:
    """Reject malformed/unknown scope choices instead of silently using baseline."""
    if "site_admission" not in model_cfg:
        return BASELINE
    value = model_cfg["site_admission"]
    if not isinstance(value, dict) or set(value) != {"scenario"}:
        raise ValueError("model.site_admission must contain only scenario")
    selected = value["scenario"]
    if not isinstance(selected, str) or selected not in SCENARIOS:
        raise ValueError(f"model.site_admission.scenario must be one of {SCENARIOS}")
    return selected


def filter_sites(sites: pd.DataFrame, model_cfg: dict) -> pd.DataFrame:
    """Apply a geographic exclusion independently of delay and relaxation options."""
    if scenario(model_cfg) == BASELINE:
        return sites
    if "state" not in sites:
        raise ValueError("MN site_admission requires candidate state codes")
    states = sites.state.astype("string").str.strip().str.upper()
    if not states.isin(US_STATE_CODES).all():
        raise ValueError("MN site_admission requires a known US state code for every candidate")
    return sites.loc[~states.eq("MN")].copy()

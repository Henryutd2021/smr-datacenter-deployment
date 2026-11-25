"""Loader for the component learning-rate workbook (``SMR-component-learning-rates-integrated-v1.0.xlsx``).

The workbook (see its README sheet) carries 55 GN-COA targets in four evidence tiers:

* A - formal PERT/triangular priors (sampleable),
* B - conditional references that fail closed (recommended value 0 unless every gate holds),
* C - planning-value parent aggregates, valid only together with the provisional child weights,
* D - non-learning accounts (LR = 0 by construction; cost follows a non-learning model).

:func:`leaf_learning_rates` turns the workbook into one row per *leaf* learning mechanism with a
cost weight inside its GN account, so that a per-account cost can be split into channels and each
channel given its own progress ratio (Harrison 2014, Eq. 5b). The workbook's own rules are enforced:
a parent row is never listed beside its children, child LRs are never averaged, tier-D rows carry a
zero LR, and tier-B rows are zero unless ``use_conditional`` is requested.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

MASTER_SHEET = "Master LR Table"
PRIORS_SHEET = "Formal Priors (19)"
CHILD_SHEET = "Child Weights"
GATES_SHEET = "Conditional Gates"

#: Share of a GN account carried by a learning sub-target that the workbook lists next to a tier-D
#: whole-account row without giving a weight (accounts 28 Simulator and 35 Engineering Services).
#: The remainder stays in the non-learning whole-account row. Assumption, exposed for sensitivity.
DEFAULT_SUBTARGET_SHARE: dict[str, float] = {
    "28.simulator_hardware": 0.5,
    "35.ongoing_engineering": 0.5,
}

_SITE_KEYWORDS = ("same-site", "same site", "one site", "retained", "repeated site", "repeated route", "site/team")
_FACTORY_KEYWORDS = (
    "factory", "supplier", "qualified", "same-design", "same design", "same-product", "production lots",
    "cohorts", "equipment units", "post-reference", "fabricated",
)
_SITE_DRIVERS = {
    "cumulative_same_site_work_packages", "cumulative_same_site_installation_packages",
    "cumulative_same_design_commissioning_campaigns", "repeated_site_campaigns",
    "component_scope_and_labor_productivity", "standardized_work_package",
}
_FACTORY_DRIVERS = {
    "cumulative_qualified_modules", "cumulative_same_design_units", "cumulative_same_product_units",
    "cumulative_same_design_assemblies", "cumulative_qualified_assemblies",
    "cumulative_qualified_production_lots", "discrete_nre_and_repeated_equipment",
}


def _sheet_rows(path: Path | str, sheet: str) -> list[tuple]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        return [tuple(r) for r in wb[sheet].iter_rows(values_only=True)]
    finally:
        wb.close()


def _frame(path: Path | str, sheet: str, key_col: str) -> pd.DataFrame:
    rows = _sheet_rows(path, sheet)
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    body = [r for r in rows[1:] if r and r[0] not in (None, "", "Note")]
    df = pd.DataFrame(body, columns=header[: len(body[0])] if body else header)
    df = df[df[key_col].notna() & (df[key_col].astype(str).str.strip() != "")]
    return df.reset_index(drop=True)


def load_master_table(path: Path | str) -> pd.DataFrame:
    """The 55-row master table with normalised column names; LR values are fractions."""
    raw = _frame(path, MASTER_SHEET, "target_id")
    recommended = {}
    for name in ("low", "base", "high"):
        column = f"LR {name} (rec.)"
        values = pd.to_numeric(raw[column], errors="coerce")
        invalid = values.isna() | values.isin([float("inf"), float("-inf")])
        if invalid.any():
            targets = raw.loc[invalid, "target_id"].astype(str).tolist()
            raise ValueError(f"invalid required learning rate in {MASTER_SHEET}/{column}: {targets}")
        recommended[name] = values
    df = pd.DataFrame(
        {
            "target_id": raw["target_id"].astype(str),
            "gn": raw["GN"].astype(int),
            "account": raw["account_en"].astype(str),
            "channel": raw["channel"].astype(str),
            "tier": raw["tier"].astype(str),
            "sampling_role": raw["lr_sampling_role"].astype(str),
            "lr_low": recommended["low"],
            "lr_base": recommended["base"],
            "lr_high": recommended["high"],
            "sampling_enabled": raw["sampling enabled (V2.2)"].astype(str).str.lower().eq("true"),
            "distribution_family": raw["distribution family"].fillna("").astype(str),
            "cond_low": pd.to_numeric(raw["project prior low"], errors="coerce"),
            "cond_base": pd.to_numeric(raw["project prior base"], errors="coerce"),
            "cond_high": pd.to_numeric(raw["project prior high"], errors="coerce"),
            "experience_basis": raw["experience basis"].fillna("").astype(str),
            "confidence": raw["confidence"].fillna("").astype(str),
            "condition_gate": raw["condition gate"].where(raw["condition gate"].notna(), None),
            "non_learning_model": raw["non-learning model"].where(raw["non-learning model"].notna(), None),
            "decomposition": raw["decomposition"].where(raw["decomposition"].notna(), None),
            "value_source": raw["recommended value source"].fillna("").astype(str),
        }
    )
    return df


def load_formal_priors(path: Path | str) -> pd.DataFrame:
    raw = _frame(path, PRIORS_SHEET, "target_id")
    return pd.DataFrame(
        {
            "target_id": raw["target_id"].astype(str),
            "gn": raw["GN"].astype(int),
            "channel": raw["channel"].astype(str),
            "distribution_family": raw["distribution family"].astype(str),
            "lr_min": pd.to_numeric(raw["LR min"]),
            "lr_mode": pd.to_numeric(raw["LR mode"]),
            "lr_max": pd.to_numeric(raw["LR max"]),
            "experience_basis": raw["experience basis"].fillna("").astype(str),
            "correlation_factors": raw["correlation factors"].fillna("").astype(str),
        }
    )


def load_child_weights(path: Path | str) -> pd.DataFrame:
    raw = _frame(path, CHILD_SHEET, "parent_id")
    return pd.DataFrame(
        {
            "parent_id": raw["parent_id"].astype(str),
            "child_id": raw["child_id"].astype(str),
            "weight": pd.to_numeric(raw["assumed cost weight"]),
            "child_lr_centre": pd.to_numeric(raw["child LR centre"]).fillna(0.0),
            "child_lr_source": raw["child LR source"].astype(str),
            "driver_type": raw["driver type"].fillna("").astype(str),
            "treatment": raw["recommended treatment"].fillna("").astype(str),
            "is_master_target": raw["already a master target"].astype(str).str.lower().eq("true"),
        }
    )


def load_conditional_gates(path: Path | str) -> pd.DataFrame:
    raw = _frame(path, GATES_SHEET, "target_id")
    return pd.DataFrame(
        {
            "target_id": raw["target_id"].astype(str),
            "gate_id": raw["gate_id"].astype(str),
            "cond_low": pd.to_numeric(raw["cond. ref low"]),
            "cond_base": pd.to_numeric(raw["cond. ref base"]),
            "cond_high": pd.to_numeric(raw["cond. ref high"]),
            "required_conditions": raw["required conditions (all must hold)"].astype(str),
            "fallback_model": raw["fallback model"].astype(str),
        }
    )


def _clock_from_basis(basis: str, lr_base: float) -> str:
    if lr_base <= 0:
        return "none"
    b = basis.lower()
    if any(k in b for k in _SITE_KEYWORDS):
        return "site"
    if any(k in b for k in _FACTORY_KEYWORDS):
        return "factory"
    return "none"


def _clock_from_driver(driver: str, lr_base: float) -> str:
    if lr_base <= 0:
        return "none"
    if driver in _SITE_DRIVERS:
        return "site"
    if driver in _FACTORY_DRIVERS:
        return "factory"
    return "none"


def _channel_from_child_id(child_id: str) -> str:
    suffix = child_id.split(".", 1)[1]
    return {"factory_manufacturing": "Factory manufacturing", "site_labor": "Site labor", "site_material": "Site material"}.get(
        suffix, suffix.replace("_", " ").capitalize()
    )


def _master_triple(row: pd.Series, use_conditional: bool) -> tuple[float, float, float]:
    if row.tier == "B" and use_conditional and pd.notna(row.cond_base):
        return float(row.cond_low), float(row.cond_base), float(row.cond_high)
    return float(row.lr_low), float(row.lr_base), float(row.lr_high)


def leaf_learning_rates(
    path: Path | str,
    *,
    use_conditional: bool = False,
    subtarget_share: dict[str, float] | None = None,
) -> pd.DataFrame:
    """One row per leaf learning mechanism with its cost weight inside the GN account.

    Columns: target_id, gn, account, channel, tier, weight, lr_low, lr_base, lr_high, clock
    (``factory`` = learns with cumulative national units of the design, ``site`` = learns with
    sequential same-site modules, ``none``), source, experience_basis.
    """
    subtarget_share = dict(DEFAULT_SUBTARGET_SHARE if subtarget_share is None else subtarget_share)
    master = load_master_table(path)
    cw = load_child_weights(path)
    parents = set(cw.parent_id)
    mrows = master.set_index("target_id")
    out: list[dict] = []
    for gn, grp in master.groupby("gn", sort=True):
        parent_ids = [t for t in grp.target_id if t in parents]
        if parent_ids:
            parent = mrows.loc[parent_ids[0]]
            for _, ch in cw[cw.parent_id == parent_ids[0]].iterrows():
                if ch.child_id in mrows.index:
                    m = mrows.loc[ch.child_id]
                    low, base, high = _master_triple(m, use_conditional)
                    out.append(dict(target_id=ch.child_id, gn=int(gn), account=m.account, channel=m.channel, tier=m.tier,
                                    weight=float(ch.weight), lr_low=low, lr_base=base, lr_high=high,
                                    clock=_clock_from_basis(m.experience_basis, base), source="master",
                                    experience_basis=m.experience_basis))
                else:
                    centre = float(ch.child_lr_centre)
                    pb = float(parent.lr_base) if parent.lr_base else 0.0
                    low = centre * float(parent.lr_low) / pb if pb > 0 else centre
                    high = centre * float(parent.lr_high) / pb if pb > 0 else centre
                    low, high = min(low, centre), max(high, centre)
                    out.append(dict(target_id=ch.child_id, gn=int(gn), account=parent.account,
                                    channel=_channel_from_child_id(ch.child_id), tier="C-child",
                                    weight=float(ch.weight), lr_low=low, lr_base=centre, lr_high=high,
                                    clock=_clock_from_driver(ch.driver_type, centre), source="child_weights_proxy",
                                    experience_basis=ch.driver_type))
            continue
        subs = [t for t in grp.target_id if t in subtarget_share]
        whole = [t for t in grp.target_id if t not in subtarget_share]
        if len(grp) == 1 or not subs:
            for _, m in grp.iterrows():
                low, base, high = _master_triple(m, use_conditional)
                out.append(dict(target_id=m.target_id, gn=int(gn), account=m.account, channel=m.channel, tier=m.tier,
                                weight=1.0 / len(grp), lr_low=low, lr_base=base, lr_high=high,
                                clock=_clock_from_basis(m.experience_basis, base), source="master",
                                experience_basis=m.experience_basis))
            continue
        sub_total = sum(subtarget_share[t] for t in subs)
        if len(whole) != 1 or sub_total > 1.0:
            raise ValueError(f"GN {gn}: cannot allocate sub-target shares {subs} against {whole}")
        for t in subs + whole:
            m = mrows.loc[t]
            low, base, high = _master_triple(m, use_conditional)
            w = subtarget_share[t] if t in subtarget_share else 1.0 - sub_total
            out.append(dict(target_id=t, gn=int(gn), account=m.account, channel=m.channel, tier=m.tier, weight=w,
                            lr_low=low, lr_base=base, lr_high=high, clock=_clock_from_basis(m.experience_basis, base),
                            source="master", experience_basis=m.experience_basis))
    return pd.DataFrame(out)

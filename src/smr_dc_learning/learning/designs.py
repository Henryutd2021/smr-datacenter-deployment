"""The sole deployable IPWR77 design, with component costs and learning from two workbooks.

An investment unit is one 77 MWe reactor module. The INL reference block supplies
account shares and factory/site splits, scaled to the retained FOAK unit-cost
anchor. Component learning and fuel intensities are model assumptions; converting
the deployment unit does not change their per-kWe or per-MWe basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from smr_dc_learning.learning import aggregate, inl_workbook

#: design-specific leaf weight overrides inside GN account 25 (Initial Fuel Inventory)
FUEL_OVERRIDES = {
    "lwr": {"25.advanced_fuel_manufacturing": 0.0},
}


@dataclass(frozen=True)
class BlockRef:
    reactor_name: str
    deployment: str | None = None
    n_units: int | None = None
    mwe_per_unit: float | None = None


@dataclass(frozen=True)
class ArchetypeSpec:
    key: str
    label: str
    cap_mwe: float
    cap_mwt: float
    totals: BlockRef
    split: BlockRef | None
    fuel: str
    foak_usd_per_kwe: float | None = None      # external anchor (None = keep INL PROCESSED total)
    foak_dollar_year: int | None = None
    om_dollar_year: int | None = None          # dollar year of ops FOM / VOM / fuel
    calibrate_factory_share: bool = True
    ops: dict = field(default_factory=dict)    # operating parameters for the deployment model
    notes: str = ""


def _ops(msl, fom, vom, fuel, ct, lt, maxmod, pack, cap2030, cf=0.93, fcy=2030, *, fuel_class="leu",
         first_core_thm_per_mwe=0.12, reload_thm_per_mwe_yr=0.022):
    return dict(msl_frac=msl, fom_usd_per_kwe_yr=fom, vom_usd_per_mwh=vom, fuel_usd_per_mwh=fuel,
                construction_years=ct, lifetime_years=lt, max_modules=maxmod, pack_size=pack,
                mfg_limit_2030_modules=cap2030, capacity_factor=cf, first_commercial_year=fcy,
                fuel_class=fuel_class, first_core_thm_per_mwe=first_core_thm_per_mwe,
                reload_thm_per_mwe_yr=reload_thm_per_mwe_yr)


#: Fuel-class validation retains the historical input vocabulary; IPWR77 uses LEU.
FUEL_CLASSES = ("leu", "haleu")


#: Deployable design set: 2022 US$ FOAK overnight-cost anchor (base case),
#: O&M / fuel = SMR medians of the INL/RPT-24-77048 R1 workbook (O&M_Groupings, 2022 USD),
#: site module limit, 2030 manufacturing cap and first commercial year.
ARCHETYPES: dict[str, ArchetypeSpec] = {
    "ipwr77": ArchetypeSpec(
        key="ipwr77", label="iPWR 77 MWe independently deployable module",
        cap_mwe=77.0, cap_mwt=250.0,
        totals=BlockRef("MMNC", "NOAK", 6, 77.0), split=BlockRef("MMNC", "FOAK", 12, 74.0), fuel="lwr",
        foak_usd_per_kwe=10000.0, foak_dollar_year=2022, om_dollar_year=2022,
        ops=_ops(0.20, 136.0, 2.6, 11.0, 5, 30, 24, 1, 12, fcy=2032,
                 fuel_class="leu", first_core_thm_per_mwe=0.12, reload_thm_per_mwe_yr=0.022),
        notes="INL MMNC NOAK 6x77 account weights with FOAK 12x74 channel shares as a proxy; "
              "scaled to an independent FOAK anchor for one 77 MWe module, not a matched FOAK plant estimate.",
    ),
}



def find_block(inl_wb: Path | str, ref: BlockRef, *, sheet: str = inl_workbook.PROCESSED,
               channel: str = "factory") -> pd.Series:
    d = inl_workbook.list_designs(inl_wb, sheet=sheet, channel=channel)
    m = d[d.reactor_name == ref.reactor_name]
    if ref.deployment is not None:
        m = m[m.deployment == ref.deployment]
    if ref.n_units is not None:
        m = m[m.n_units == ref.n_units]
    if ref.mwe_per_unit is not None:
        m = m[m.mwe_per_unit == ref.mwe_per_unit]
    if m.empty:
        raise KeyError(f"no INL block matches {ref}")
    return m.iloc[0]


def build_design_component_set(key: str, lr_wb: Path | str, inl_wb: Path | str, *,
                               calibrate: bool | None = None,
                               use_conditional: bool = False) -> aggregate.ComponentSet:
    spec = ARCHETYPES[key]
    totals = find_block(inl_wb, spec.totals, channel="total")
    split = find_block(inl_wb, spec.split, sheet=inl_workbook.MAPPED, channel="factory") if spec.split else totals
    do_cal = spec.calibrate_factory_share if calibrate is None else calibrate
    cs = aggregate.build_component_set(
        lr_workbook=lr_wb, inl_workbook=inl_wb, block_id=int(totals.block_id), design=key,
        split_block_id=int(split.block_id), use_conditional=use_conditional,
        leaf_weight_overrides=FUEL_OVERRIDES[spec.fuel], scale_total_to=spec.foak_usd_per_kwe,
        calibrate_factory_share_mwe=spec.cap_mwe if do_cal else None,
    )
    cs.meta = dict(cs.meta or {}, archetype=key, label=spec.label,
                   cap_mwe=spec.cap_mwe, cap_mwt=spec.cap_mwt, fuel=spec.fuel,
                   foak_dollar_year=spec.foak_dollar_year or int(totals.dollar_year or 2022),
                   totals_block=totals.to_dict(), split_block=split.to_dict(),
                   cost_reference_basis="noak_account_weights_foak_channel_proxy_external_foak_anchor")
    return cs


def design_cost_table(lr_wb: Path | str, inl_wb: Path | str, n_max: int = 64) -> pd.DataFrame:
    rows = []
    for key, spec in ARCHETYPES.items():
        cs = build_design_component_set(key, lr_wb, inl_wb)
        eff = cs.effective_learning_rates(n_max=n_max)
        raw = build_design_component_set(key, lr_wb, inl_wb, calibrate=False)
        rows.append(dict(archetype=key, label=spec.label, cap_mwe=spec.cap_mwe,
                         foak_usd_per_kwe=cs.total_c1(),
                         foak_dollar_year=cs.meta["foak_dollar_year"],
                         factory_share=cs.factory_share(),
                         factory_share_uncalibrated=raw.factory_share(),
                         factory_share_eq7=aggregate.vanatta_factory_share(spec.cap_mwe),
                         lr_factory=eff["factory"], lr_onsite=eff["onsite"],
                         lr_system=eff["system"],
                         totals_block=cs.meta["totals_block"]["reactor_name"],
                         split_block=cs.meta["split_block"]["reactor_name"],
                         cost_reference_basis=cs.meta["cost_reference_basis"],
                         **{f"{role}_{key}": cs.meta[f"{role}_block"][key]
                            for role in ("totals", "split") for key in ("deployment", "n_units", "mwe_per_unit")},
                         **{f"{role}_{key}": cs.meta[f"{role}_block"][f"metadata_{key}"]
                            for role in ("totals", "split") for key in ("sheet", "column")}))
    return pd.DataFrame(rows)

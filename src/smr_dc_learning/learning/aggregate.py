"""Bottom-up SMR capital cost with component-level learning.

Combines (i) GN-COA account costs of a reference design from the INL cost workbook, (ii) the
design-specific factory / site-labor / site-material split where the workbook carries one, and
(iii) leaf learning mechanisms and cost weights from the component learning-rate workbook, into a
:class:`ComponentSet` whose cost evolves per Harrison (2014) Eq. 5b::

    C(n) = sum_m c_{m,1} * n ** log2(k_m)

Each component carries an experience *clock*: ``factory`` components learn with the cumulative
number of modules of the design manufactured nationally (the paper's factory learning), ``site``
components learn with the sequential module index at one site (the paper's onsite learning) and
``none`` components do not learn. The two buckets reproduce the paper's CC_FAC / CC_OS structure, so
the deployment model only needs :meth:`ComponentSet.factory_cost` and
:meth:`ComponentSet.onsite_cost`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from smr_dc_learning.learning import curves, inl_workbook, lr_workbook

#: Generic tier-A style priors used when a design-specific channel exists in the cost data but the
#: learning-rate workbook has no leaf for that channel of the account (e.g. site labour of account 26).
GENERIC_CHANNEL_PRIORS: dict[str, tuple[float, float, float]] = {
    "factory": (0.03, 0.07, 0.14),
    "site_labor": (0.0, 0.03, 0.08),
    "site_material": (0.0, 0.0, 0.02),
}
_CHANNEL_LEAF_SUFFIX = {"factory": "factory_manufacturing", "site_labor": "site_labor", "site_material": "site_material"}
_CHANNEL_CLOCK = {"factory": "factory", "site_labor": "site", "site_material": "none"}

#: How an unallocated level-1 group total is spread over its level-2 accounts. Shares of the
#: NuScale SMR (12 x 60 MWe, NOAK) block of INL-RPT-24-77048-R1 MASTER_DATA_PROCESSED, the only
#: SMR block in the workbook with a full indirect-services breakdown (31: 381.68, 32: 419.08,
#: 35: 222.29, 36: 103.37 USD/kWe).
DEFAULT_RESIDUAL_PROFILES: dict[int, dict[int, float]] = {
    30: {31: 0.3388, 32: 0.3720, 35: 0.1974, 36: 0.0918},
}


def vanatta_factory_share(mwe: float) -> float:
    """Factory capital-cost allocation vs electric module capacity, Vanatta et al. (2025) Eq. 7."""
    return 0.9082 * float(mwe) ** -0.288


@dataclass(frozen=True)
class CostComponent:
    name: str
    gn: int
    account: str
    channel: str
    c1: float
    k: float
    clock: str
    lr_low: float
    lr_base: float
    lr_high: float
    tier: str
    weight: float

    @property
    def bucket(self) -> str:
        return "factory" if self.clock == "factory" else "onsite"

    def as_curve(self) -> curves.Component:
        mean = (self.lr_low + 4 * self.lr_base + self.lr_high) / 6
        var = max((mean - self.lr_low) * (self.lr_high - mean) / 7.0, 0.0)
        return curves.Component(self.name, c1=self.c1, k=self.k, sigma_k=float(np.sqrt(var)))


@dataclass
class ComponentSet:
    design: str
    block_id: int
    components: list[CostComponent]
    dollar_year: int = 2022
    unit: str = "USD/kWe"
    meta: dict | None = None

    def get(self, name: str) -> CostComponent:
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(name)

    def total_c1(self) -> float:
        return float(sum(c.c1 for c in self.components))

    def factory_share(self) -> float:
        return float(sum(c.c1 for c in self.components if c.bucket == "factory") / self.total_c1())

    def _bucket(self, bucket: str) -> list[curves.Component]:
        return [c.as_curve() for c in self.components if c.bucket == bucket]

    def factory_cost(self, n_cumulative):
        """Factory-bucket cost of a module when it is the n-th unit of the design built nationally."""
        return curves.system_cost(n_cumulative, self._bucket("factory"))

    def onsite_cost(self, m_site):
        """Onsite-bucket cost of the m-th sequential module at one site (non-learning parts constant)."""
        return curves.system_cost(m_site, self._bucket("onsite"))

    def effective_learning_rates(self, n_max: int = 64) -> dict[str, float]:
        out = {}
        for key, comps in (("factory", self._bucket("factory")), ("onsite", self._bucket("onsite")),
                           ("system", [c.as_curve() for c in self.components])):
            K, _ = curves.effective_multiplier(comps, n_max=n_max)
            out[key] = float(1.0 - K)
        return out

    def sample(self, rng: np.random.Generator) -> "ComponentSet":
        comps = []
        for c in self.components:
            lr = float(curves.pert_sample(c.lr_low, c.lr_base, c.lr_high, 1, rng)[0])
            comps.append(replace(c, k=1.0 - lr))
        return ComponentSet(self.design, self.block_id, comps, self.dollar_year, self.unit, self.meta)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame([c.__dict__ for c in self.components])
        df["bucket"] = [c.bucket for c in self.components]
        return df


def _leaf_components(gn: int, account: str, total: float, leaves: pd.DataFrame, split: pd.Series | None,
                     overrides: dict[str, float]) -> list[CostComponent]:
    rows: list[dict] = []
    lg = leaves[leaves.gn == gn]
    if split is not None:
        factory_like = lg[lg.clock == "factory"]
        for ch, frac in (("factory", split.factory), ("site_labor", split.site_labor), ("site_material", split.site_material)):
            tid = f"{gn}.{_CHANNEL_LEAF_SUFFIX[ch]}"
            if tid in set(lg.target_id):
                r = lg[lg.target_id == tid].iloc[0]
                rows.append(dict(name=tid, channel=r.channel, lr=(r.lr_low, r.lr_base, r.lr_high), clock=r.clock,
                                 tier=r.tier, weight=float(frac)))
            elif ch == "factory" and len(factory_like) == 1:
                r = factory_like.iloc[0]
                rows.append(dict(name=r.target_id, channel=r.channel, lr=(r.lr_low, r.lr_base, r.lr_high),
                                 clock=r.clock, tier=r.tier, weight=float(frac)))
            else:
                lo, base, hi = GENERIC_CHANNEL_PRIORS[ch]
                rows.append(dict(name=f"{gn}.{_CHANNEL_LEAF_SUFFIX[ch]}", channel=ch.replace("_", " ").capitalize(),
                                 lr=(lo, base, hi), clock=_CHANNEL_CLOCK[ch] if base > 0 else "none",
                                 tier="generic", weight=float(frac)))
    elif not lg.empty:
        for _, r in lg.iterrows():
            rows.append(dict(name=r.target_id, channel=r.channel, lr=(r.lr_low, r.lr_base, r.lr_high), clock=r.clock,
                             tier=r.tier, weight=float(r.weight)))
    else:
        rows.append(dict(name=f"{gn}.residual", channel="Whole account", lr=(0.0, 0.0, 0.0), clock="none",
                         tier="residual", weight=1.0))
    for r in rows:
        if r["name"] in overrides:
            r["weight"] = float(overrides[r["name"]])
    wsum = sum(r["weight"] for r in rows)
    if wsum <= 0:
        raise ValueError(f"GN {gn}: zero total weight")
    out = []
    for r in rows:
        w = r["weight"] / wsum
        lo, base, hi = r["lr"]
        out.append(CostComponent(name=r["name"], gn=gn, account=account, channel=r["channel"], c1=total * w,
                                 k=1.0 - base, clock=r["clock"] if base > 0 else "none", lr_low=lo, lr_base=base,
                                 lr_high=hi, tier=r["tier"], weight=w))
    return out


def build_component_set(
    *,
    lr_workbook: Path | str,
    inl_workbook: Path | str,
    block_id: int,
    design: str,
    sheet: str = "MASTER_DATA_PROCESSED",
    use_conditional: bool = False,
    leaf_weight_overrides: dict[str, float] | None = None,
    residual_profiles: dict[int, dict[int, float]] | None = None,
    calibrate_factory_share_mwe: float | None = None,
    subtarget_share: dict[str, float] | None = None,
    split_block_id: int | None = None,
    scale_total_to: float | None = None,
) -> ComponentSet:
    """Assemble the component set of one reference design.

    ``block_id`` supplies the account totals (INL PROCESSED sheet, 2022 USD/kWe); ``split_block_id``
    (default: the same block) supplies the factory / site-labor / site-material split from the MAPPED
    sheet. ``scale_total_to`` rescales every component so the set sums to that value (used to anchor
    a design on an external FOAK overnight cost while keeping the workbook's account shares).
    """
    overrides = dict(leaf_weight_overrides or {})
    profiles = DEFAULT_RESIDUAL_PROFILES if residual_profiles is None else residual_profiles
    acc = inl_workbook_mod.account_costs(inl_workbook, block_id, sheet=sheet)
    fr = inl_workbook_mod.channel_fractions(inl_workbook, block_id if split_block_id is None else split_block_id)
    fr = fr.set_index("gn") if not fr.empty else fr
    leaves = lr_workbook_mod.leaf_learning_rates(lr_workbook, use_conditional=use_conditional,
                                                  subtarget_share=subtarget_share)
    account_names = leaves.drop_duplicates("gn").set_index("gn")["account"].to_dict()

    targets: list[tuple[int, str, float]] = []
    for _, a in acc.iterrows():
        total = float(a.total_usd_per_kwe) if a.total_usd_per_kwe == a.total_usd_per_kwe else 0.0
        if total <= 0:
            continue
        if a.is_residual:
            prof = profiles.get(int(a.gn))
            if prof:
                for gn2, share in prof.items():
                    targets.append((int(gn2), account_names.get(int(gn2), a.account), total * share))
            else:
                targets.append((int(a.gn), a.account, total))
        else:
            targets.append((int(a.gn), a.account, total))
    # merge duplicates (a residual share may land on an account that also has its own row)
    merged: dict[int, tuple[str, float]] = {}
    for gn, name, total in targets:
        prev = merged.get(gn)
        merged[gn] = (name if prev is None else prev[0], total + (prev[1] if prev else 0.0))

    comps: list[CostComponent] = []
    for gn in sorted(merged):
        name, total = merged[gn]
        split = fr.loc[gn] if (not fr.empty and gn in fr.index) else None
        comps.extend(_leaf_components(gn, name, total, leaves, split, overrides))

    if scale_total_to is not None:
        factor = float(scale_total_to) / sum(c.c1 for c in comps)
        comps = [replace(c, c1=c.c1 * factor) for c in comps]
    cs = ComponentSet(design=design, block_id=block_id, components=comps,
                      meta=dict(sheet=sheet, use_conditional=use_conditional, calibrated=False,
                                split_block_id=block_id if split_block_id is None else split_block_id,
                                scale_total_to=scale_total_to))
    if calibrate_factory_share_mwe is not None:
        cs = _calibrate_factory_share(cs, vanatta_factory_share(calibrate_factory_share_mwe))
    return cs


def _calibrate_factory_share(cs: ComponentSet, target: float) -> ComponentSet:
    """Rescale factory-vs-onsite weights inside direct-cost accounts (GN 21-29) so the factory
    bucket share equals ``target`` while every account total is unchanged."""
    direct = {c.gn for c in cs.components if 21 <= c.gn <= 29}

    def apply(alpha: float) -> list[CostComponent]:
        out = []
        for gn in sorted({c.gn for c in cs.components}):
            grp = [c for c in cs.components if c.gn == gn]
            if gn not in direct or not any(c.bucket == "factory" for c in grp) or all(c.bucket == "factory" for c in grp):
                out.extend(grp)
                continue
            total = sum(c.c1 for c in grp)
            w = {c.name: c.weight * (alpha if c.bucket == "factory" else 1.0) for c in grp}
            s = sum(w.values())
            out.extend(replace(c, weight=w[c.name] / s, c1=total * w[c.name] / s) for c in grp)
        return out

    def share(alpha: float) -> float:
        comps = apply(alpha)
        return sum(c.c1 for c in comps if c.bucket == "factory") / sum(c.c1 for c in comps)

    lo, hi = 1e-4, 1e4
    if not (share(lo) <= target <= share(hi)):
        raise ValueError(f"factory share {target:.3f} not reachable (range {share(lo):.3f}-{share(hi):.3f})")
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        if share(mid) < target:
            lo = mid
        else:
            hi = mid
    alpha = (lo * hi) ** 0.5
    meta = dict(cs.meta or {}, calibrated=True, factory_share_target=target, calibration_alpha=alpha)
    return ComponentSet(cs.design, cs.block_id, apply(alpha), cs.dollar_year, cs.unit, meta)


# module aliases (keep import names short inside functions)
inl_workbook_mod = inl_workbook
lr_workbook_mod = lr_workbook

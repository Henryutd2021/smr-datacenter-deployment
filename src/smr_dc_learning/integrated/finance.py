"""Order-batch cash flows shared by the evaluator, the central-planner MILP and the ledgers.

One convention for every project batch (site, design, order year):

* overnight capital is spent during construction with a documented profile (level by default, front / back loaded
  as sensitivities), in cost-basis dollars;
* the ITC is received when the batch is placed in service (COD); a capital grant is received at order;
* revenue is the contract price on *delivered* energy for the PPA tenor, then the merchant tail price; the PTC is
  earned on generated energy for ``ptc_years`` after COD;
* fixed and variable O&M, delivery adders and attributed network / private-wire costs are paid during operation;
* discounting at the project WACC to the order year.

From the same cash flow the module derives the NPV at a contract price, the cost-recovery PPA price (NPV = 0), the
full-life levelised cost per delivered MWh and the equivalent annual capital charge in operating years that the
MILP uses. Nothing else in the package computes capital charges independently.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

HOURS = 8760.0
SPEND_PROFILES = ("level", "front", "back")
PeriodValues = float | Sequence[float] | np.ndarray


def annuity(rate: float, years: int) -> float:
    """PV factor of one unit per year for ``years`` years (years 1..n)."""
    years = int(years)
    if years <= 0:
        return 0.0
    if rate == 0:
        return float(years)
    return (1.0 - (1.0 + rate) ** (-years)) / rate


def crf(rate: float, years: int) -> float:
    a = annuity(rate, years)
    return 1.0 / a if a > 0 else 0.0


def spend_weights(construction_years: int, profile: str = "level") -> np.ndarray:
    """Share of the overnight cost spent in each construction year (year 0 = order / construction start)."""
    n = max(int(construction_years), 1)
    if profile not in SPEND_PROFILES:
        raise ValueError(f"unknown spend profile {profile!r}; choose from {SPEND_PROFILES}")
    if profile == "level":
        w = np.ones(n)
    elif profile == "front":
        w = np.arange(n, 0, -1, dtype=float)
    else:
        w = np.arange(1, n + 1, dtype=float)
    return w / w.sum()


def _period_values(value: PeriodValues, length: int, name: str, *, nonnegative: bool = True) -> np.ndarray:
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.full(length, float(values))
    if values.shape != (length,):
        raise ValueError(f"{name} must be a scalar or a sequence of length {length}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values")
    if nonnegative and (values < 0).any():
        raise ValueError(f"{name} must contain nonnegative values")
    return values


def _discount_factors(rate: float, offsets: np.ndarray) -> np.ndarray:
    if not np.isfinite(rate) or rate <= -1.0:
        raise ValueError("discount_rate must be finite and greater than -1")
    return (1.0 + float(rate)) ** -offsets.astype(float)


@dataclass(frozen=True)
class BatchPVCoefficients:
    """Affine project NPV at order, with operating arrays indexed from the COD year.

    Multiply ``fixed_usd`` by the number of packs, then add the dot products of
    each coefficient tuple with its *whole-batch* volume or cash schedule. Fixed
    cost includes construction, ITC, grant and lifetime FOM. PPA billing may differ
    from delivery for an explicit take-or-pay contract. The caller enforces the
    physical bounds and zeros outside delivery/contract eligibility windows.
    """

    fixed_usd: float
    operating_payment_offsets: tuple[int, ...]
    generation_usd_per_mwh: tuple[float, ...]
    delivery_usd_per_mwh: tuple[float, ...]
    ppa_volume_usd_per_mwh: tuple[float, ...]
    delivery_generation_usd_per_mwh: tuple[float, ...]
    backup_usd_per_usd: tuple[float, ...]
    merchant_revenue_usd_per_usd: tuple[float, ...]


@dataclass(frozen=True)
class FlatPVCoefficients:
    """PV = fixed_usd * packs + generation_usd_per_mw * q + backup_usd_per_mw * b.

    ``q`` is constant generated MW sent on the edge from delivery start until
    retirement; ``b`` is independently chosen constant backup MW in those years.
    For multiple edges of a batch, count the common fixed term exactly once.
    Public-support coefficients are positive budget consumption, with no backup
    component; project coefficients are signed net cash flow.
    """

    fixed_usd: float
    generation_usd_per_mw: float
    backup_usd_per_mw: float = 0.0


def public_support_schedule(*, itc_usd: float, grant_usd: float, ptc_usd_per_mwh: float,
                            generation_mwh: Sequence[float] | np.ndarray, cod_offset: int,
                            ptc_years: int, discount_rate: float, order_year: int = 0,
                            pv_base_year: int | None = None) -> pd.DataFrame:
    """Fiscal cash and commitment PV from explicit whole-batch inputs.

    ``generation_mwh[i]`` is total eligible generation in operating year
    ``order_year + cod_offset + i``, including qualifying exports/T4 exactly once.
    Grant is paid at order, ITC at COD, and PTC at the end of each eligible
    operating year. Thus that PTC cash payment is in calendar year COD + i + 1.
    Array length defines the observed/projected operating life; no output beyond
    it is inferred. Use a complete forecast for a lifetime commitment budget.
    A guarantee's borrowing benefit or principal exposure is not fiscal cash.
    """
    if int(cod_offset) != cod_offset or cod_offset < 0:
        raise ValueError("cod_offset must be a nonnegative integer")
    if int(ptc_years) != ptc_years or ptc_years < 0:
        raise ValueError("ptc_years must be a nonnegative integer")
    generation = np.asarray(generation_mwh, dtype=float)
    if generation.ndim != 1:
        raise ValueError("generation_mwh must be a one-dimensional sequence")
    generation = _period_values(generation, len(generation), "generation_mwh")
    _period_values([itc_usd, grant_usd, ptc_usd_per_mwh], 3, "public_support")
    ct = int(cod_offset)
    offsets = np.arange(ct + len(generation) + 1)
    table = pd.DataFrame({"year_offset": offsets, "cash_year": int(order_year) + offsets})
    table["operating_year"] = pd.array(
        [None] * (ct + 1) + list(range(int(order_year) + ct, int(order_year) + ct + len(generation))), dtype="Int64")
    table["itc"] = np.where(offsets == ct, float(itc_usd), 0.0)
    table["grant"] = np.where(offsets == 0, float(grant_usd), 0.0)
    ptc = np.zeros(len(offsets))
    n = min(len(generation), int(ptc_years))
    ptc[ct + 1:ct + 1 + n] = float(ptc_usd_per_mwh) * generation[:n]
    table["ptc"] = ptc
    table["total"] = table.itc + table.grant + table.ptc
    base = int(order_year) if pv_base_year is None else int(pv_base_year)
    table["order_year"] = int(order_year)
    table["pv_base_year"] = base
    table["discount_rate"] = float(discount_rate)
    table["discount_factor"] = _discount_factors(discount_rate, table.cash_year.to_numpy() - base)
    table["pv_total"] = table.total * table.discount_factor
    return table


def public_budget_charge(schedule: pd.DataFrame, *, basis: str,
                         cash_year: int | None = None) -> float:
    """Budget consumption on an explicit basis; never substitute financing savings.

    ``commitment_pv`` uses the schedule's declared PV base year and rate;
    ``grant_only`` limits undiscounted grants; ``annual_cash`` limits total cash
    actually scheduled in the required calendar year. This function also accepts
    concatenated batch schedules with the same dollar/PV basis.
    """
    if basis == "commitment_pv":
        return float(schedule.pv_total.sum())
    if basis == "grant_only":
        return float(schedule.grant.sum())
    if basis == "annual_cash":
        if cash_year is None:
            raise ValueError("annual_cash requires cash_year")
        return float(schedule.loc[schedule.cash_year == int(cash_year), "total"].sum())
    raise ValueError(f"unknown public budget basis {basis!r}")


@dataclass(frozen=True)
class BatchSpec:
    """Economic terms of one order batch (one pack; multiply by packs for a batch of several)."""

    capex_usd_per_kw: float               # overnight cost before support, cost-basis dollars
    cap_mw: float                         # pack capacity
    construction_years: int
    lifetime_years: int
    wacc: float
    capacity_factor: float
    fom_usd_per_kw_yr: float
    vc_usd_per_mwh: float
    adder_usd_per_mwh: float = 0.0        # delivery adder per generated MWh sent on the edge
    haircut: float = 1.0                  # delivered MWh = generated MWh x haircut (modelled deliverability)
    itc: float = 0.0                      # received at COD
    grant_usd_per_kw: float = 0.0         # received at order
    ptc_usd_per_mwh: float = 0.0          # on generated MWh for ptc_years after COD
    ptc_years: int = 10
    upgrade_usd_per_kw: float = 0.0       # network / private-wire cost attributed to the batch, spent like capex, no ITC
    tenor_years: int = 20
    tail_price_usd_per_mwh: float = 0.0   # merchant tail per delivered MWh after the tenor
    spend_profile: str = "level"
    delivery_delay_years: int = 0         # years after COD before energy reaches the buyer (edge lead time beyond construction): FOM paid, no output

    # ---- building blocks ------------------------------------------------------------------------------------
    @property
    def ct(self) -> int:
        return int(self.construction_years)

    @property
    def lt(self) -> int:
        return int(self.lifetime_years)

    @property
    def mwh_generated(self) -> float:
        return float(self.cap_mw) * float(self.capacity_factor) * HOURS

    @property
    def mwh_delivered(self) -> float:
        return self.mwh_generated * float(self.haircut)

    @property
    def delay(self) -> int:
        return max(int(self.delivery_delay_years), 0)

    @property
    def revenue_years(self) -> int:
        """Operating years with output: the lifetime less the idle years waiting for delivery."""
        return max(self.lt - self.delay, 0)

    def pv_operating(self, years: int | None = None) -> float:
        """PV factor of one unit per operating year, first ``years`` operating years from COD (default all)."""
        n = self.lt if years is None else max(0, min(int(years), self.lt))
        return (1.0 + self.wacc) ** (-self.ct) * annuity(self.wacc, n)

    def pv_delivering(self, years: int | None = None) -> float:
        """PV factor of one unit per delivering year, first ``years`` delivering years from the delivery start."""
        n = self.revenue_years if years is None else max(0, min(int(years), self.revenue_years))
        return (1.0 + self.wacc) ** (-(self.ct + self.delay)) * annuity(self.wacc, n)

    def pv_construction_spend(self) -> float:
        """PV of one unit of overnight cost spent over construction with the spend profile."""
        w = spend_weights(self.ct, self.spend_profile)
        return float(sum(w[j] * (1.0 + self.wacc) ** (-j) for j in range(len(w))))

    # ---- present values (USD per pack) ------------------------------------------------------------------------
    def pv_capex(self) -> float:
        return (self.capex_usd_per_kw + self.upgrade_usd_per_kw) * 1000.0 * self.cap_mw * self.pv_construction_spend()

    def pv_itc(self) -> float:
        return self.itc * self.capex_usd_per_kw * 1000.0 * self.cap_mw * (1.0 + self.wacc) ** (-self.ct)

    def pv_grant(self) -> float:
        return self.grant_usd_per_kw * 1000.0 * self.cap_mw

    def pv_ptc(self) -> float:
        eligible_delivering_years = max(min(self.lt, int(self.ptc_years)) - self.delay, 0)
        return self.ptc_usd_per_mwh * self.mwh_generated * self.pv_delivering(eligible_delivering_years)

    def pv_opex(self) -> float:
        fom = self.fom_usd_per_kw_yr * 1000.0 * self.cap_mw * self.pv_operating()                       # from COD, idle years included
        var = (self.vc_usd_per_mwh + self.adder_usd_per_mwh) * self.mwh_generated * self.pv_delivering()   # only when generating
        return fom + var

    def pv_tail_revenue(self) -> float:
        return self.tail_price_usd_per_mwh * self.mwh_delivered * (self.pv_delivering() - self.pv_delivering(self.tenor_years))

    def npv(self, ppa_price_usd_per_mwh: float, **cash_flow_options) -> float:
        """NPV at order; optional schedules/pack count use :meth:`cash_flow_table`.

        Without options this preserves the closed-form full-output calculation.
        """
        if cash_flow_options:
            return float(self.cash_flow_table(ppa_price_usd_per_mwh, **cash_flow_options).pv_net.sum())
        rev = ppa_price_usd_per_mwh * self.mwh_delivered * self.pv_delivering(self.tenor_years) + self.pv_tail_revenue()
        return rev + self.pv_ptc() + self.pv_itc() + self.pv_grant() - self.pv_capex() - self.pv_opex()

    def cost_recovery_ppa(self, **cash_flow_options) -> float:
        """Break-even price on billed PPA MWh, optionally using actual schedules.

        Fixed capital/FOM are retained at partial utilization. Without billable
        PPA energy no unique recovery price exists, so return infinity.
        """
        if cash_flow_options:
            table = self.cash_flow_table(0.0, **cash_flow_options)
            denom = float((table.ppa_volume_mwh * table.discount_factor).sum())
            return -float(table.pv_net.sum()) / denom if denom > 0 else float("inf")
        denom = self.mwh_delivered * self.pv_delivering(self.tenor_years)
        if denom <= 0:
            return float("inf")
        return (self.pv_capex() + self.pv_opex() - self.pv_ptc() - self.pv_itc() - self.pv_grant() - self.pv_tail_revenue()) / denom

    def lcoe(self) -> dict[str, float]:
        """Full-life levelised cost per delivered MWh with support netted (private view); components separately."""
        den = self.mwh_delivered * self.pv_delivering()
        if den <= 0:
            return dict(capital=float("inf"), fom=0.0, vc=0.0, adder=0.0, ptc=0.0, total=float("inf"))
        capital = (self.pv_capex() - self.pv_itc() - self.pv_grant()) / den
        fom = self.fom_usd_per_kw_yr * 1000.0 * self.cap_mw * self.pv_operating() / den
        vc = self.vc_usd_per_mwh * self.mwh_generated * self.pv_delivering() / den
        adder = self.adder_usd_per_mwh * self.mwh_generated * self.pv_delivering() / den
        ptc = -self.pv_ptc() / den
        return dict(capital=capital, fom=fom, vc=vc, adder=adder, ptc=ptc, total=capital + fom + vc + adder + ptc)

    def equivalent_annual_capital(self, *, net_of_support: bool = True) -> float:
        """Annual charge in every operating year whose PV equals the PV of capital (net of ITC / grant when
        ``net_of_support``); the MILP charges this amount per operating window year."""
        pv = self.pv_capex() - (self.pv_itc() + self.pv_grant() if net_of_support else 0.0)
        a = self.pv_operating()
        return pv / a if a > 0 else float("inf")

    def resource_view(self, social_rate: float) -> BatchSpec:
        """Resource cash costs without project transfers, valued at the social rate.

        Annualize construction cash at the same rate used to discount the
        planner's operating charges; otherwise their PV would depend on private
        financing terms. The original spec retains the project WACC and support
        for private NPV, contract pricing and participation constraints.
        """
        return replace(self, wacc=social_rate, itc=0.0, grant_usd_per_kw=0.0, ptc_usd_per_mwh=0.0)

    def pv_coefficients(self, ppa_price_usd_per_mwh: float, *,
                        discount_rate: float | None = None) -> BatchPVCoefficients:
        """Whole-life affine NPV coefficients, suitable for linear batch constraints.

        Index zero is the COD operating year, paid at offset ``ct + 1``. The
        fixed term is per pack; energy/backup/revenue terms use whole-batch totals.
        Delivery earns the tail price only after the tenor; during the tenor PPA
        revenue is assigned exclusively to ``ppa_volume_mwh`` to avoid double
        counting. Merchant revenue is an explicit additional signed cash amount.
        """
        if not np.isfinite(ppa_price_usd_per_mwh):
            raise ValueError("ppa_price_usd_per_mwh must be finite")
        rate = self.wacc if discount_rate is None else float(discount_rate)
        periods = np.arange(self.lt)
        offsets = self.ct + periods + 1
        df = _discount_factors(rate, offsets)
        spec = replace(self, wacc=rate)
        fixed = spec.pv_itc() + spec.pv_grant() - spec.pv_capex()
        fixed -= self.fom_usd_per_kw_yr * 1000.0 * self.cap_mw * float(df.sum())
        tenor = (periods >= self.delay) & (periods < self.delay + self.tenor_years)
        tail = periods >= self.delay + max(self.tenor_years, 0)
        return BatchPVCoefficients(
            fixed_usd=float(fixed), operating_payment_offsets=tuple(int(t) for t in offsets),
            generation_usd_per_mwh=tuple((self.ptc_usd_per_mwh * (periods < self.ptc_years) - self.vc_usd_per_mwh) * df),
            delivery_usd_per_mwh=tuple(self.tail_price_usd_per_mwh * tail * df),
            ppa_volume_usd_per_mwh=tuple(float(ppa_price_usd_per_mwh) * tenor * df),
            delivery_generation_usd_per_mwh=tuple(-self.adder_usd_per_mwh * df),
            backup_usd_per_usd=tuple(-df), merchant_revenue_usd_per_usd=tuple(df),
        )

    def flat_pv_coefficients(self, ppa_price_usd_per_mwh: float, *,
                             backup_usd_per_mw_yr: float = 0.0,
                             discount_rate: float | None = None) -> FlatPVCoefficients:
        """Full-life project PV for flat actual edge generation, independent of order window.

        Set ``delivery_delay_years = H - COD`` for the edge. Revenue is the
        supplied PPA price on ``haircut * q * HOURS`` for the edge tenor, then
        the frozen tail price until COD + lifetime; PTC still expires from COD.
        The backup fee is USD per backup MW per year, paid from H until retirement.
        If backup is proportional to generation, combine the two slopes using
        that proportion; otherwise keep backup MW as an independent variable.

        Multiple edges may vary delay/haircut/adder/tenor/tail but must share the
        batch capital, FOM and financing terms. Charge ``fixed_usd * packs`` only
        once. No future generation outside the lifetime is credited.
        """
        fee = float(_period_values(backup_usd_per_mw_yr, 1, "backup_usd_per_mw_yr")[0])
        pv = self.pv_coefficients(ppa_price_usd_per_mwh, discount_rate=discount_rate)
        active = np.arange(self.lt) >= self.delay
        energy = (np.asarray(pv.generation_usd_per_mwh)
                  + self.haircut * np.asarray(pv.delivery_usd_per_mwh)
                  + self.haircut * np.asarray(pv.ppa_volume_usd_per_mwh)
                  + np.asarray(pv.delivery_generation_usd_per_mwh))
        return FlatPVCoefficients(
            fixed_usd=pv.fixed_usd,
            generation_usd_per_mw=HOURS * float(energy[active].sum()),
            backup_usd_per_mw=fee * float(np.asarray(pv.backup_usd_per_usd)[active].sum()),
        )

    def flat_public_support_coefficients(self, *, discount_rate: float, order_year: int = 0,
                                        pv_base_year: int | None = None) -> FlatPVCoefficients:
        """ITC/grant per pack and COD-eligible PTC per flat generated MW, on one PV base.

        Discount all order commitments to the same ``pv_base_year`` (typically
        model start). PTC follows actual edge generation from H through credit
        expiry/retirement. Count the fixed ITC/grant term once for a multi-edge
        batch, and sum generation slopes only over disjoint generated energy.
        Borrower financing savings and guarantee principal are excluded.
        """
        base = int(order_year) if pv_base_year is None else int(pv_base_year)
        base_df = float(_discount_factors(discount_rate, np.array([int(order_year) - base]))[0])
        spec = replace(self, wacc=float(discount_rate))
        eligible_years = max(min(self.lt, int(self.ptc_years)) - self.delay, 0)
        return FlatPVCoefficients(
            fixed_usd=(spec.pv_itc() + spec.pv_grant()) * base_df,
            generation_usd_per_mw=self.ptc_usd_per_mwh * HOURS * spec.pv_delivering(eligible_years) * base_df,
        )

    def public_support_schedule(self, *, generation_mwh: PeriodValues | None = None,
                                discount_rate: float, packs: float = 1.0,
                                order_year: int = 0, pv_base_year: int | None = None) -> pd.DataFrame:
        """Whole-batch fiscal schedule; explicit generation includes all eligible sales.

        Defaults project full output after the delivery delay, not observed
        generation. ``packs`` scales fixed support and default generation only;
        explicit generation is already a whole-batch total.
        """
        packs = float(_period_values(packs, 1, "packs")[0])
        gen = self._generation_schedule(generation_mwh, packs)
        return public_support_schedule(
            itc_usd=self.itc * self.capex_usd_per_kw * 1000.0 * self.cap_mw * packs,
            grant_usd=self.grant_usd_per_kw * 1000.0 * self.cap_mw * packs,
            ptc_usd_per_mwh=self.ptc_usd_per_mwh, generation_mwh=gen,
            cod_offset=self.ct, ptc_years=self.ptc_years, discount_rate=discount_rate,
            order_year=order_year, pv_base_year=pv_base_year,
        )

    def _generation_schedule(self, generation_mwh: PeriodValues | None, packs: float) -> np.ndarray:
        if generation_mwh is None:
            return np.where(np.arange(self.lt) >= self.delay, self.mwh_generated * packs, 0.0)
        return _period_values(generation_mwh, self.lt, "generation_mwh")

    def cash_flow_table(self, ppa_price_usd_per_mwh: float, *,
                        generation_mwh: PeriodValues | None = None,
                        delivery_mwh: PeriodValues | None = None,
                        ppa_volume_mwh: PeriodValues | None = None,
                        backup_cost_usd: PeriodValues = 0.0,
                        merchant_revenue_usd: PeriodValues = 0.0,
                        delivery_generation_mwh: PeriodValues | None = None,
                        packs: float = 1.0, discount_rate: float | None = None) -> pd.DataFrame:
        """Cash payments at offsets from order, with optional actual operating schedules.

        Schedules have ``lt`` entries (or a scalar repeated for all periods), with
        index zero the COD operating year and payment at ``ct + index + 1``.
        Construction is paid at offsets 0..ct-1 (offset 0 for immediate COD),
        grant at order and ITC at COD. ``operating_year_offset`` identifies the
        operating year separately from ``year_offset``, the payment date.

        Generation includes physical delivery, exports and T4 generation exactly
        once. Default generation is full output after delivery starts; explicit
        generation before delivery may earn PTC or merchant revenue. Delivery
        defaults to generated energy times haircut after delivery starts. Delivery
        adders apply only to ``delivery_generation_mwh`` (default delivery/haircut),
        not to exports. Caller-supplied merchant revenue is additional signed
        cash; exclude revenues already counted by the PPA or delivered tail.

        PPA volume defaults to actual delivery in the tenor (pay-as-delivered).
        Explicit billing may exceed delivery (take-or-pay), but must be zero
        outside the tenor. Backup cost is a nonnegative cash expense each period.
        ``packs`` scales fixed costs/support and default generation; explicit
        arrays are whole-batch totals and are not multiplied again. Partial
        utilization never reduces fixed FOM or capital. Lifetime forecasts must
        be supplied explicitly; this method does not infer unobserved dispatch.
        """
        rate = self.wacc if discount_rate is None else float(discount_rate)
        packs = float(_period_values(packs, 1, "packs")[0])
        if not np.isfinite(ppa_price_usd_per_mwh):
            raise ValueError("ppa_price_usd_per_mwh must be finite")
        periods = np.arange(self.lt)
        delivering = periods >= self.delay
        in_tenor = delivering & (periods < self.delay + self.tenor_years)
        gen = self._generation_schedule(generation_mwh, packs)
        delivered = np.where(delivering, gen * self.haircut, 0.0) if delivery_mwh is None else _period_values(delivery_mwh, self.lt, "delivery_mwh")
        if (delivered[~delivering] > 0).any():
            raise ValueError("delivery_mwh must be zero before delivery starts")
        if delivery_generation_mwh is None:
            sent = np.where(delivering, gen, 0.0) if delivery_mwh is None else delivered / self.haircut if self.haircut > 0 else np.zeros(self.lt)
        else:
            sent = _period_values(delivery_generation_mwh, self.lt, "delivery_generation_mwh")
        if (sent > gen + 1e-6).any() or (delivered > sent * self.haircut + 1e-6).any():
            raise ValueError("delivery exceeds available generation after the haircut")
        billed = np.where(in_tenor, delivered, 0.0) if ppa_volume_mwh is None else _period_values(ppa_volume_mwh, self.lt, "ppa_volume_mwh")
        if (billed[~in_tenor] > 0).any():
            raise ValueError("ppa_volume_mwh must be zero outside the contract tenor")
        backup = _period_values(backup_cost_usd, self.lt, "backup_cost_usd")
        merchant = _period_values(merchant_revenue_usd, self.lt, "merchant_revenue_usd", nonnegative=False)
        offsets = np.arange(self.ct + self.lt + 1)
        table = pd.DataFrame({"year_offset": offsets})
        table["operating_year_offset"] = pd.array([None] * (self.ct + 1) + list(range(self.ct, self.ct + self.lt)), dtype="Int64")
        table["phase"] = (["construction"] * self.ct + ["placed_in_service"]
                          + ["idle" if not delivering[i] else "tenor" if in_tenor[i] else "tail" for i in periods])
        capex = np.zeros(len(offsets))
        w = spend_weights(self.ct, self.spend_profile)
        capex[:len(w)] = -(self.capex_usd_per_kw + self.upgrade_usd_per_kw) * 1000.0 * self.cap_mw * packs * w
        table["capex"] = capex
        support = self.public_support_schedule(generation_mwh=gen, packs=packs, discount_rate=rate)
        table[["itc", "grant", "ptc"]] = support[["itc", "grant", "ptc"]]
        operating = {
            "generation_mwh": gen, "delivery_mwh": delivered, "ppa_volume_mwh": billed,
            "delivery_generation_mwh": sent,
            "ppa_revenue": float(ppa_price_usd_per_mwh) * billed,
            "tail_revenue": np.where(delivering & ~in_tenor, self.tail_price_usd_per_mwh * delivered, 0.0),
            "merchant_revenue": merchant,
            "fom": np.full(self.lt, -self.fom_usd_per_kw_yr * 1000.0 * self.cap_mw * packs),
            "vc_and_delivery": -self.vc_usd_per_mwh * gen - self.adder_usd_per_mwh * sent,
            "backup": -backup,
        }
        for name, values in operating.items():
            table[name] = np.concatenate([np.zeros(self.ct + 1), values])
        table["revenue"] = table.ppa_revenue + table.tail_revenue + table.merchant_revenue
        table["net"] = table[["capex", "itc", "grant", "ptc", "revenue", "fom", "vc_and_delivery", "backup"]].sum(axis=1)
        table["discount_factor"] = _discount_factors(rate, offsets)
        table["pv_net"] = table.net * table.discount_factor
        return table

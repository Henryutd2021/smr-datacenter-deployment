"""Delivered electricity-price adders used by the national demand inventory.

Organised-market outside price = zonal LMP + delivery adder + capacity adder.
Buyer clean-firm and speed value belong to the planner's economics, not this stack.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd


@dataclass
class PriceStackConfig:
    delivery_adder_usd_per_mwh: dict[str, float] = field(default_factory=lambda: {"default": 0.0})
    capacity_adder_usd_per_mw_day: dict[str, float] = field(default_factory=lambda: {"default": 0.0})  # undated, in dollar_year USD
    capacity_load_factor: float = 0.9
    dollar_year: int | None = None                                   # dollar year of the delivery adders (and undated capacity entries)
    # ISO -> {first calendar year of a June-May delivery year: nominal auction clearing price, USD/MW-day}
    capacity_auction_usd_per_mw_day: dict[str, dict[int, float]] = field(default_factory=dict)
    # case -> ISO -> {delivery_years: [y, ...]} or {calendar_year: y}; optional usd_per_mw_day replaces auction prices
    capacity_price_cases: dict[str, dict[str, dict]] = field(default_factory=dict)

    def capacity_case_usd_per_mw_day(self, case: str, basis_year: int, price_index: dict[int, float]) -> dict[str, float]:
        """ISO -> capacity price of ``case`` in ``basis_year`` real USD/MW-day.

        A delivery-year price is paid from June of ``y`` to May of ``y + 1`` and is deflated with that period's price
        level ``7/12 I(y) + 5/12 I(y + 1)``; ``delivery_years`` averages such years. ``calendar_year: y`` is the price
        paid during year ``y`` (five months at the ``y - 1`` delivery-year price, seven at the ``y`` price), deflated
        with ``I(y)``.
        """
        if case not in self.capacity_price_cases:
            raise ValueError(f"unknown capacity price case {case!r}; defined: {sorted(self.capacity_price_cases)}")
        idx = {int(k): float(v) for k, v in price_index.items()}

        def level(year: int) -> float:
            if year not in idx:
                raise ValueError(f"price_index has no {year}; capacity price case {case!r} needs it")
            return idx[year]

        base = level(int(basis_year))
        out = {}
        for iso, spec in self.capacity_price_cases[case].items():
            prices = {int(k): float(v) for k, v in self.capacity_auction_usd_per_mw_day.get(iso, {}).items()}
            prices.update({int(k): float(v) for k, v in (spec.get("usd_per_mw_day") or {}).items()})
            year = spec.get("calendar_year")
            years = [int(year) - 1, int(year)] if year is not None else [int(y) for y in spec["delivery_years"]]
            missing = [y for y in years if y not in prices]
            if missing:
                raise ValueError(f"capacity price case {case!r}: no {iso} auction price for delivery years {missing}")
            if year is not None:
                out[iso] = (5 * prices[years[0]] + 7 * prices[years[1]]) / 12 * base / level(int(year))
            else:
                out[iso] = sum(prices[y] * base / (7 / 12 * level(y) + 5 / 12 * level(y + 1)) for y in years) / len(years)
        return out

    def in_dollars_of(self, basis_year: int, price_index: dict[int, float], capacity_case: str | None = None) -> PriceStackConfig:
        """The adders in ``basis_year`` real dollars.

        Delivery adders are stated in ``dollar_year``. With ``capacity_price_cases`` configured a ``capacity_case`` is
        required and the capacity adders become that case's prices (zero for ISOs it does not list); otherwise the
        undated ``capacity_adder_usd_per_mw_day`` entries are converted from ``dollar_year``.
        """
        if self.dollar_year is None:
            raise ValueError("price_stack.dollar_year is required to convert the adders to the cost basis")
        if capacity_case is None and self.capacity_price_cases:
            raise ValueError("a capacity price case is required (demand.price_projection.capacity_price_case)")
        idx = {int(k): float(v) for k, v in price_index.items()}
        f = idx[int(basis_year)] / idx[int(self.dollar_year)]
        if capacity_case is None:
            capacity = {k: float(v) * f for k, v in self.capacity_adder_usd_per_mw_day.items()}
        else:
            capacity = {"default": 0.0, **self.capacity_case_usd_per_mw_day(capacity_case, basis_year, price_index)}
        return replace(self, delivery_adder_usd_per_mwh={k: float(v) * f for k, v in self.delivery_adder_usd_per_mwh.items()},
                       capacity_adder_usd_per_mw_day=capacity, dollar_year=int(basis_year))


def _lookup(table: dict[str, float], key, default_key: str = "default") -> float:
    if key is not None and str(key) in table:
        return float(table[str(key)])
    return float(table.get(default_key, 0.0))


def capacity_usd_per_mwh(usd_per_mw_day: float, load_factor: float) -> float:
    """A capacity price per MW-day spread over the energy of a load running at ``load_factor``."""
    return usd_per_mw_day * 365.0 / (8760.0 * load_factor) if load_factor > 0 else 0.0


def flat_adder(site: pd.Series, cfg: PriceStackConfig) -> dict[str, float]:
    table = cfg.delivery_adder_usd_per_mwh       # an ISO key (an ISO tariff such as ERCOT 4CP) wins over a state key
    iso = site.get("iso")
    delivery = _lookup(table, iso if iso is not None and str(iso) in table else site.get("state_abb"))
    capacity = capacity_usd_per_mwh(_lookup(cfg.capacity_adder_usd_per_mw_day, site.get("iso")), cfg.capacity_load_factor)
    return dict(delivery=delivery, capacity=capacity, total=delivery + capacity)


def with_capacity_case(frame: pd.DataFrame, stack: PriceStackConfig, case: str, *, basis_year: int,
                       price_index: dict[int, float]) -> pd.DataFrame:
    """Outside-price rows under capacity price case ``case``.

    LMP-priced rows swap the stored capacity adder for the case's adder; the LMP and delivery adder are unchanged.
    Retail-priced rows carry no adder and keep their price.
    """
    cfg = stack.in_dollars_of(basis_year, price_index, capacity_case=case)
    out = frame.copy()
    lmp = out.outside_price_basis.eq("lmp_plus_adders")
    new = out.loc[lmp, "iso"].map(lambda iso: capacity_usd_per_mwh(_lookup(cfg.capacity_adder_usd_per_mw_day, iso), cfg.capacity_load_factor))
    out.loc[lmp, "outside_price_usd_per_mwh"] = out.loc[lmp, "outside_price_usd_per_mwh"] - out.loc[lmp, "capacity_adder_usd_per_mwh"] + new
    out.loc[lmp, "capacity_adder_usd_per_mwh"] = new
    out["capacity_price_case"] = case
    return out

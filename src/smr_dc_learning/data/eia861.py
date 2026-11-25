"""EIA-861 'Sales to Ultimate Customers' -> industrial average retail price per utility and state.

Used as the delivered-price level for sites outside organised markets (no LMP): the industrial
class average revenue per MWh already contains energy, capacity and delivery, so no further adders
apply.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

_STOP = {"INC", "CO", "CORP", "CORPORATION", "COMPANY", "LLC", "LP", "THE", "OF", "AND", "&", "-", "INCORPORATED", "ASSN",
         "ASSOCIATION", "COOP", "COOPERATIVE", "ELEC", "ELECTRIC", "ENERGY", "POWER", "LIGHT", "UTILITIES", "UTILITY",
         "SERVICE", "SERVICES", "PUBLIC", "DISTRICT", "AUTHORITY", "CITY", "TOWN", "VILLAGE", "MEMBERSHIP", "RURAL", "EMC"}


def _norm(name: str) -> str:
    toks = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper()).split()
    toks = [t for t in toks if t not in _STOP]
    return " ".join(toks)


def industrial_prices(zip_path: Path | str, year: int = 2024) -> pd.DataFrame:
    z = zipfile.ZipFile(zip_path)
    name = [n for n in z.namelist() if n.startswith("Sales_Ult_Cust_") and not n.startswith("Sales_Ult_Cust_CS")][0]
    raw = pd.read_excel(io.BytesIO(z.read(name)), sheet_name="States", header=None, skiprows=3)
    df = pd.DataFrame({
        "utility_number": raw[1], "utility_name": raw[2].astype(str), "part": raw[3], "service_type": raw[4],
        "state": raw[6].astype(str), "ownership": raw[7], "ba_code": raw[8],
        "industrial_rev_kusd": pd.to_numeric(raw[15], errors="coerce"),
        "industrial_mwh": pd.to_numeric(raw[16], errors="coerce"),
    })
    df = df[df.state.str.len() == 2].copy()
    df["part"] = df.part.astype(str).str.strip().str.upper()
    # Utility level: only bundled (full-service) rows, parts A and D, carry the complete bill. A delivery-only
    # row (part C) holds the wires charge alone and an energy-only row (part B) belongs to the retail supplier;
    # adding either to a bundled row understates revenue per MWh (2024: PPL 6.30 instead of 109.33 USD/MWh).
    bundled = df[df.part.isin(BUNDLED_PARTS)]
    g = bundled.groupby(["utility_number", "utility_name", "state"], as_index=False).agg(
        ba_code=("ba_code", "first"), industrial_rev_kusd=("industrial_rev_kusd", "sum"), industrial_mwh=("industrial_mwh", "sum"))
    g = g[g.industrial_mwh > 0].copy()
    g["industrial_usd_per_mwh"] = g.industrial_rev_kusd * 1000.0 / g.industrial_mwh
    g["norm_name"] = g.utility_name.map(_norm)
    g = g.reset_index(drop=True)
    # State level: every dollar billed to industrial customers over the energy they consumed. Energy-only and
    # delivery-only rows describe the same customers (their MWh coincide), so consumption counts part C once.
    s = df.groupby("state").agg(rev=("industrial_rev_kusd", "sum"))
    s["mwh"] = df[df.part.isin(BUNDLED_PARTS + DELIVERY_PARTS)].groupby("state").industrial_mwh.sum()
    s = s[s.mwh > 0]
    g.attrs["state_prices"] = (s.rev * 1000.0 / s.mwh).to_dict()
    g.attrs["price_basis"] = "utility=bundled parts A+D; state=all revenue / (bundled + delivery-only MWh)"
    return g


BUNDLED_PARTS = ("A", "D")
DELIVERY_PARTS = ("C",)


def state_industrial_prices(table: pd.DataFrame) -> dict[str, float]:
    """Sales-weighted state averages of the full industrial bill.

    ``industrial_prices`` stores them in ``table.attrs["state_prices"]``; a table without that record (an
    externally assembled utility table) falls back to the utility rows, which then only cover bundled sales."""
    stored = table.attrs.get("state_prices") if hasattr(table, "attrs") else None
    if stored:
        return dict(stored)
    s = table.groupby("state").agg(rev=("industrial_rev_kusd", "sum"), mwh=("industrial_mwh", "sum"))
    return (s.rev * 1000.0 / s.mwh).to_dict()


def price_for_utility(hifld_name: str, state: str, table: pd.DataFrame,
                      state_prices: dict[str, float] | None = None) -> tuple[float, str]:
    """Match a HIFLD utility name to EIA-861 within the state; fall back to the state average."""
    state_prices = state_prices or state_industrial_prices(table)
    key = _norm(hifld_name)
    cand = table[table.state == state]
    if key:
        exact = cand[cand.norm_name == key]
        if len(exact) == 1 or (len(exact) > 1 and exact.industrial_mwh.max() > 0):
            row = exact.sort_values("industrial_mwh", ascending=False).iloc[0]
            return float(row.industrial_usd_per_mwh), "utility"
        starts = cand[cand.norm_name.str.startswith(key) | cand.norm_name.map(lambda n: key.startswith(n) and len(n) > 3)]
        if len(starts):
            row = starts.sort_values("industrial_mwh", ascending=False).iloc[0]
            return float(row.industrial_usd_per_mwh), "utility_prefix"
    if state in state_prices:
        return float(state_prices[state]), "state"
    return float(sum(state_prices.values()) / len(state_prices)), "national"

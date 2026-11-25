"""Loader for the INL/RPT-24-77048 Rev.1 advanced-reactor cost workbook (GN-COA, 2022 USD).

Layout of the ``MASTER_DATA_*`` sheets: a metadata header block (Source, Reactor Name, Reactor
Group, Deployment Type, Quantity of Reactors, Reactor Size Per Unit (MWe), Source Dollar Year ...),
a header row whose column H reads ``Account Title``, then one row per GN-COA account. Columns B-G
hold the account hierarchy (group, code, L1, L2, L3, L4 codes). Every design occupies a block of
four columns: Factory Equipment, Site Labor, Site Material, Total.

* ``MASTER_DATA_PROCESSED`` - INL's synthesised, escalated and normalised values in **2022 USD per kWe**.
* ``MASTER_DATA_MAPPED`` - source values in source-year dollars; the only sheet where the
  factory / site-labor / site-material split is populated (EEDB PWRs, SMBWR, MMNC, AP1000, MHTGR...).

Block ids are the zero-based column index of the block's Factory column; they are identical across
the four master sheets.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

PROCESSED = "MASTER_DATA_PROCESSED"
MAPPED = "MASTER_DATA_MAPPED"
CHANNELS = ("factory", "site_labor", "site_material")
_META = {
    "Source": "source",
    "Reactor Type (Ex. HTGR, SFR, PWR, etc.)": "reactor_type",
    "Reactor Name": "reactor_name",
    "Reactor Group": "reactor_group",
    "Deployment Type (FOAK,NOAK, # Deployment)": "deployment",
    "Quantity of Reactors": "n_units",
    "Reactor Size Per Unit (MWe)": "mwe_per_unit",
    "Total Reactor Size (MWe)": "mwe_total",
    "Source Dollar Year": "dollar_year",
    "Thermal Efficiency (%)": "thermal_efficiency",
}


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _sheet(path: Path | str, sheet: str) -> tuple[list[tuple], int]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = [tuple(r) for r in wb[sheet].iter_rows(values_only=True)]
    finally:
        wb.close()
    header_idx = next(i for i, r in enumerate(rows) if len(r) > 7 and r[7] == "Account Title")
    return rows, header_idx


def _level(r: tuple) -> str | None:
    for idx, lvl in ((3, "L1"), (4, "L2"), (5, "L3"), (6, "L4")):
        if r[idx] not in (None, ""):
            return lvl
    return None


def list_designs(path: Path | str, sheet: str = PROCESSED, *, channel: str = "factory") -> pd.DataFrame:
    """Metadata of the requested column; ``block_id`` remains the Factory column index.

    Adjacent columns need not describe the same deployment or plant size (MMNC
    is a known example). The legacy default describes Factory, not Total.
    """
    offsets = {"factory": 0, "site_labor": 1, "site_material": 2, "total": 3}
    if channel not in offsets:
        raise ValueError(f"unknown INL metadata channel: {channel}")
    rows, hi = _sheet(path, sheet)
    header = rows[hi]
    meta_rows = {r[7]: r for r in rows[:hi] if len(r) > 7 and r[7] in _META}
    out = []
    for c in range(8, len(header) - 3, 4):
        if header[c] and "Factory" in str(header[c]):
            column = c + offsets[channel]
            rec = {"block_id": c, "metadata_sheet": sheet, "metadata_channel": channel,
                   "metadata_column": openpyxl.utils.get_column_letter(column + 1)}
            for label, key in _META.items():
                r = meta_rows.get(label)
                rec[key] = r[column] if r is not None and column < len(r) else None
            rec["source"] = str(rec["source"]).replace("\n", " ") if rec["source"] is not None else None
            out.append(rec)
    df = pd.DataFrame(out)
    for k in ("n_units", "mwe_per_unit", "mwe_total", "dollar_year"):
        df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def _block_rows(path: Path | str, block_id: int, sheet: str) -> list[dict]:
    rows, hi = _sheet(path, sheet)
    out = []
    level1 = None
    for r in rows[hi + 1 :]:
        if len(r) <= block_id + 3 or r[7] is None:
            continue
        lvl = _level(r)
        if lvl is None:
            continue
        code = _num(r[2])
        if lvl == "L1":
            level1 = int(code)
        out.append(
            dict(level=lvl, level1=level1, code=code, account=str(r[7]).strip(),
                 factory=_num(r[block_id]), site_labor=_num(r[block_id + 1]),
                 site_material=_num(r[block_id + 2]), total=_num(r[block_id + 3]))
        )
    return out


def account_costs(path: Path | str, block_id: int, sheet: str = PROCESSED, tol: float = 1e-6) -> pd.DataFrame:
    """Level-2 GN accounts (11..59) for one design block: total cost per account (USD/kWe on PROCESSED).

    When a level-1 group total exceeds the sum of its level-2 rows (INL synthesises some groups,
    e.g. 30 Indirect Services as a ratio of direct costs, without a level-2 breakdown), the
    difference is returned as a residual row with ``gn`` = the level-1 code and ``is_residual`` True,
    so that the frame always sums to the level-1 totals.
    """
    rows = _block_rows(path, block_id, sheet)
    l1 = {r["level1"]: r["total"] for r in rows if r["level"] == "L1"}
    l2 = [r for r in rows if r["level"] == "L2"]
    out = [dict(gn=int(r["code"]), account=r["account"], level1=r["level1"],
                total_usd_per_kwe=r["total"], is_residual=False) for r in l2]
    for group, total in l1.items():
        if total != total:
            continue
        child_sum = sum(r["total"] for r in l2 if r["level1"] == group and r["total"] == r["total"])
        resid = total - child_sum
        if resid > tol * max(1.0, abs(total)):
            title = next(r["account"] for r in rows if r["level"] == "L1" and r["level1"] == group)
            out.append(dict(gn=int(group), account=f"{title} (unallocated to L2)", level1=group,
                            total_usd_per_kwe=resid, is_residual=True))
    return pd.DataFrame(out).sort_values(["level1", "gn"], kind="stable").reset_index(drop=True)


def channel_fractions(path: Path | str, block_id: int, sheet: str = MAPPED) -> pd.DataFrame:
    """Factory / site-labor / site-material shares per L2 account for designs that carry a split.

    Shares are taken from the L3 rows under each L2 account when those carry channel values (the
    L2 channel cells are not always the sum of their children in the source), otherwise from the L2
    row itself. Accounts with no split anywhere are omitted; an empty frame means the design has none.
    """
    rows = _block_rows(path, block_id, sheet)
    out = []
    i = 0
    while i < len(rows):
        r = rows[i]
        if r["level"] != "L2":
            i += 1
            continue
        j = i + 1
        l3 = {ch: 0.0 for ch in CHANNELS}
        while j < len(rows) and rows[j]["level"] in ("L3", "L4"):
            if rows[j]["level"] == "L3":
                for ch in CHANNELS:
                    v = rows[j][ch]
                    l3[ch] += v if v == v else 0.0
            j += 1
        basis = None
        vals = None
        if sum(l3.values()) > 0:
            basis, vals = "L3", l3
        else:
            l2 = {ch: (r[ch] if r[ch] == r[ch] else 0.0) for ch in CHANNELS}
            if sum(l2.values()) > 0:
                basis, vals = "L2", l2
        if vals is not None:
            s = sum(vals.values())
            out.append(dict(gn=int(r["code"]), account=r["account"], basis=basis,
                            **{ch: vals[ch] / s for ch in CHANNELS}))
        i = j
    return pd.DataFrame(out, columns=["gn", "account", "basis", *CHANNELS])

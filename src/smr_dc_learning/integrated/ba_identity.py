"""Balancing-authority identity of HIFLD retail service territories, completed from EIA-861.

HIFLD's CNTRL_AREA is missing for some territories (the ERCOT wires utilities Oncor, CenterPoint, AEP Texas North
and Central and TNMP; WPPI) and lists several BAs for others (PacifiCorp "PACW, PACE", WAPA, Rio Grande
"EPE, ERCO"), of which the zone crosswalk keeps only the first. Only those territories are resolved here, per
state, from EIA-861 (the EIA utility number is HIFLD's ID):

1. the BA codes the utility reports for the state (Sales to Ultimate Customers and Delivery Companies): a single
   code is adopted; several codes are all kept as candidates, since the territory spans them inside the state;
2. without a state record, a multi-valued attribute keeps every listed BA, and a missing attribute takes the
   utility's only organised market (Utility Data RTO flags, no "Other") when that market is one balancing
   authority;
3. otherwise the BA stays unknown.

A territory with one valid CNTRL_AREA is never changed. Several candidates are never reduced to one here:
identity matching adopts a BA only when every candidate agrees (demand_inventory._assign_identity_candidates).
"""
from __future__ import annotations

import io
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

#: CNTRL_AREA / BA Code values that carry no balancing authority.
MISSING_BA = frozenset({"", "NOT AVAILABLE", "NAN", "NONE", "N/A", "NA", "<NA>", "UNKNOWN"})
#: Organised markets that are one balancing authority each (EIA-861 Utility Data RTO flag -> BA code).
RTO_BA = {"CAISO": "CISO", "ERCOT": "ERCO", "PJM": "PJM", "NYISO": "NYIS", "SPP": "SWPP", "MISO": "MISO", "ISONE": "ISNE"}
_RTO_GROUP = "Operating in these RTOs"


def _ba(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().upper()
    return None if text in MISSING_BA else text


def listed_bas(cntrl_area) -> tuple[str, ...]:
    """Every BA of a CNTRL_AREA attribute ("PACW, PACE"), sorted; empty when the attribute is missing."""
    if cntrl_area is None or (isinstance(cntrl_area, float) and pd.isna(cntrl_area)):
        return ()
    return tuple(sorted({ba for ba in (_ba(part) for part in str(cntrl_area).split(",")) if ba}))


def _name(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


@dataclass(frozen=True)
class BaIdentity:
    #: territory NAME -> (EIA utility number or None, every listed BA) for territories whose CNTRL_AREA is missing or multi-valued
    territories: dict[str, tuple[int | None, tuple[str, ...]]] = field(default_factory=dict)
    #: (EIA utility number, state) -> BA codes the utility reports for that state
    state_bas: dict[tuple[int, str], tuple[str, ...]] = field(default_factory=dict)
    #: EIA utility number -> BA of its only organised market
    single_rto: dict[int, str] = field(default_factory=dict)

    @classmethod
    def from_tables(cls, territories: pd.DataFrame, state_bas: dict, single_rto: dict) -> "BaIdentity":
        """``territories`` needs NAME and CNTRL_AREA; ID (the EIA utility number) is optional."""
        table = {}
        ids = territories["ID"] if "ID" in territories else pd.Series(None, index=territories.index, dtype=object)
        for name, cntrl, uid in zip(territories.NAME, territories.CNTRL_AREA, ids, strict=True):
            key, listed = _name(name), listed_bas(cntrl)
            if key is None or len(listed) == 1:
                continue
            number = pd.to_numeric(uid, errors="coerce")
            table[key] = (int(number) if pd.notna(number) else None, listed)
        return cls(table, {k: tuple(sorted(v)) for k, v in state_bas.items()}, dict(single_rto))

    @classmethod
    def load(cls, territories: pd.DataFrame, eia861_zip: Path | str | None) -> "BaIdentity":
        state_bas, single_rto = load_eia861_ba_tables(eia861_zip) if eia861_zip is not None else ({}, {})
        return cls.from_tables(territories, state_bas, single_rto)

    def resolve(self, name, cntrl_area, state) -> tuple[str | None, ...]:
        """Candidate BAs of one territory for a point in ``state``; ``(None,)`` when unknown.

        ``cntrl_area`` is the territory's own attribute (raw, or the first BA the zone crosswalk kept); it is used
        unchanged unless the territory is one whose HIFLD attribute is missing or multi-valued."""
        entry = self.territories.get(_name(name))
        if entry is None:
            listed = listed_bas(cntrl_area)
            return listed or (None,)
        uid, listed = entry
        reported = self.state_bas.get((uid, str(state).strip().upper())) if uid is not None and state is not None else None
        if reported:
            return reported
        if listed:
            return listed
        if uid is not None and uid in self.single_rto:
            return (self.single_rto[uid],)
        return (None,)

    def unique(self, name, cntrl_area, state) -> str | None:
        bas = self.resolve(name, cntrl_area, state)
        return bas[0] if len(bas) == 1 else None


def load_territory_attributes(path: Path | str) -> pd.DataFrame:
    """NAME, CNTRL_AREA and ID (EIA utility number) of every HIFLD retail service territory."""
    import geopandas as gpd

    frame = gpd.read_file(path, ignore_geometry=True)
    return frame.reindex(columns=["NAME", "CNTRL_AREA", "ID"])


def complete_zone_bas(zones: pd.DataFrame, identity: BaIdentity, *, states, regions) -> pd.DataFrame:
    """Zone rows (``zone_mapping.assign_zones``) whose territory has a missing or multi-valued HIFLD BA.

    Such a row takes the BA resolved for its state, or no BA when it stays ambiguous or unknown (a site then has no
    same-BA delivery path), and its market follows that BA with the coarse region layer as the fallback
    (``zone_mapping.iso_for_ba``). Every other row is returned unchanged."""
    from smr_dc_learning.data.zone_mapping import iso_for_ba

    out = zones.copy()
    for position, (name, cntrl, state, region) in enumerate(zip(out.utility_name, out.cntrl_area, states, regions, strict=True)):
        if _name(name) not in identity.territories:
            continue
        index = out.index[position]
        ba = identity.unique(name, cntrl, state)
        iso, method = iso_for_ba(ba, region if isinstance(region, str) else None)
        out.at[index, "cntrl_area"] = ba
        out.at[index, "iso"] = iso
        out.at[index, "iso_method"] = f"ba_identity_{method}"
    return out


def _workbook(archive: zipfile.ZipFile, prefix: str, sheet) -> pd.DataFrame | None:
    names = [n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".xlsx")]
    if not names:
        return None
    return pd.read_excel(io.BytesIO(archive.read(sorted(names)[0])), sheet_name=sheet, header=None)


def _header(raw: pd.DataFrame) -> int:
    for row in range(min(6, len(raw))):
        if (raw.iloc[row].astype(str).str.strip() == "Utility Number").any():
            return row
    raise ValueError("EIA-861 sheet has no 'Utility Number' header row")


def _column(raw: pd.DataFrame, row: int, label: str) -> int:
    matches = [j for j, value in enumerate(raw.iloc[row]) if str(value).strip() == label]
    if not matches:
        raise ValueError(f"EIA-861 sheet lacks the {label!r} column")
    return matches[0]


def load_eia861_ba_tables(zip_path: Path | str) -> tuple[dict, dict]:
    """(utility number, state) -> reported BA codes, and utility number -> BA of its only organised market."""
    path = Path(zip_path)
    if not path.is_file():
        return {}, {}
    state_bas: dict[tuple[int, str], set[str]] = defaultdict(set)
    with zipfile.ZipFile(path) as archive:
        sources = []
        sales = [n for n in archive.namelist() if n.startswith("Sales_Ult_Cust_") and not n.startswith("Sales_Ult_Cust_CS")]
        if sales:
            sources.append(pd.read_excel(io.BytesIO(archive.read(sorted(sales)[0])), sheet_name="States", header=None))
        delivery = _workbook(archive, "Delivery_Companies_", 0)
        if delivery is not None:
            sources.append(delivery)
        for raw in sources:
            row = _header(raw)
            uid_col, state_col, ba_col = (_column(raw, row, label) for label in ("Utility Number", "State", "BA Code"))
            data = raw.iloc[row + 1:]
            for uid, state, ba in zip(pd.to_numeric(data[uid_col], errors="coerce"), data[state_col], data[ba_col], strict=True):
                code = _ba(ba)
                if pd.notna(uid) and code and isinstance(state, str) and len(state.strip()) == 2:
                    state_bas[int(uid), state.strip().upper()].add(code)
        single_rto = {}
        utility = _workbook(archive, "Utility_Data_", "States")
        if utility is not None:
            row = _header(utility)
            groups = utility.iloc[0].ffill() if row > 0 else pd.Series(None, index=utility.columns)
            rto_cols = [j for j in utility.columns if str(groups[j]).strip() == _RTO_GROUP]
            names = {j: str(utility.iloc[row, j]).strip() for j in rto_cols}
            uid_col = _column(utility, row, "Utility Number")
            flags: dict[int, set[str]] = defaultdict(set)
            for _, record in utility.iloc[row + 1:].iterrows():
                uid = pd.to_numeric(record[uid_col], errors="coerce")
                if pd.isna(uid):
                    continue
                flags[int(uid)].update(names[j] for j in rto_cols if str(record[j]).strip().upper() == "Y")
            for uid, marked in flags.items():
                markets = marked & set(RTO_BA)
                if len(markets) == 1 and "Other" not in marked:
                    single_rto[uid] = RTO_BA[next(iter(markets))]
    return {k: tuple(sorted(v)) for k, v in state_bas.items()}, single_rto

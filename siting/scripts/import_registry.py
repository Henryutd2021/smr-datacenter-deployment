#!/usr/bin/env python3
"""Normalise the 2026-09-09 regulatory registry CSVs into one English-keyed rule ledger.

Output: siting/registry/registry_ledger_2026-09-09.csv (one row per registry item across the distance,
federal-safety, environmental, state-gate, local-case and caveat tables) with unit conversions to metres.
The verbatim Chinese CSV/JSON files are kept next to it; this file only adds machine-friendly keys.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

REG = Path(__file__).resolve().parents[1] / "registry/regulatory_2026-09-09"
UNIT_M = {"m": 1.0, "ft": 0.3048, "mi": 1609.344, "km": 1000.0}


def read(name):
    return pd.read_csv(next(REG.glob(name + "*.csv")), encoding="utf-8-sig", dtype=str, keep_default_na=False)


def main():
    rows = []
    d = read("01_")
    for r in d.itertuples(index=False):
        r = r._asdict()
        vals = list(r.values())
        raw, unit = vals[4], vals[5]
        try:
            metres = float(raw) * UNIT_M[unit] if unit in UNIT_M and raw else None
        except ValueError:
            metres = None
        rows.append({"registry_table": "01_distance_boundary", "registry_id": vals[0], "jurisdiction": vals[1], "applies_to": vals[2],
                     "item": vals[3], "raw_value": raw, "raw_unit": unit, "value_m": metres, "legal_nature": vals[7],
                     "measurement_geometry": vals[8], "exceptions_misuse": vals[9], "verification_status": vals[10], "source_ids": vals[11], "source_urls": vals[12]})
    for table, key in [("02_", "02_federal_safety"), ("03_", "03_environment_land_permits")]:
        d = read(table)
        cols = list(d.columns)
        for r in d.itertuples(index=False):
            v = list(r) + [""] * 10
            rows.append({"registry_table": key, "registry_id": v[0], "jurisdiction": "federal", "item": f"{v[1]}: {v[2]}",
                         "applies_to": v[3], "legal_nature": v[4], "data_needed": v[5], "exceptions_misuse": v[6],
                         "statute_or_guidance": v[7], "verification_status": v[8], "source_urls": v[9], "raw_columns": "|".join(cols)})
    d = read("05_")
    for r in d.itertuples(index=False):
        v = list(r)
        rows.append({"registry_table": "05_state_gates", "registry_id": v[0], "jurisdiction": v[1], "item": v[3], "applies_to": v[4],
                     "raw_value": v[5], "legal_nature": v[2], "exceptions_misuse": v[6], "model_hint": v[7], "verification_status": v[8],
                     "source_ids": v[9], "source_urls": v[10]})
    d = read("06_")
    for r in d.itertuples(index=False):
        v = list(r)
        rows.append({"registry_table": "06_local_cases", "registry_id": v[0], "jurisdiction": f"{v[1]} / {v[2]}", "applies_to": v[3], "item": v[4],
                     "raw_value": v[5], "legal_nature": v[6], "exceptions_misuse": v[7], "verification_status": v[8], "source_ids": v[9], "source_urls": v[10]})
    d = read("07_")
    for r in d.itertuples(index=False):
        v = list(r)
        rows.append({"registry_table": "07_pending_misuse", "registry_id": v[0], "jurisdiction": v[1], "item": v[2], "legal_nature": v[3],
                     "verification_status": v[4], "exceptions_misuse": v[5], "source_ids": v[6], "source_urls": v[7]})
    out = pd.DataFrame(rows)
    out.to_csv(REG.parent / "registry_ledger_2026-09-09.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(out.registry_table.value_counts().to_dict())


if __name__ == "__main__":
    main()

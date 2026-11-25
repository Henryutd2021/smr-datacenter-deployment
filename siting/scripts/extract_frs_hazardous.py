#!/usr/bin/env python3
"""Filter the EPA FRS national facility file to hazard-relevant facilities.

Classes (OR-SAGE / STAND / NRC RG 1.78-1.91 hazard categories, approximated by program and NAICS codes):
  tri            : Toxics Release Inventory reporters (PGM_SYS_ACRNMS contains TRIS)
  refinery       : NAICS 324110 petroleum refineries (OR-SAGE 1-mile avoidance)
  chemical       : NAICS 3251x-3259x chemical manufacturing (STAND 5-mile chemical hazard flag)
  explosives     : NAICS 325920 explosives manufacturing
  gas_processing : NAICS 211130 / 486210 / 221210 natural-gas processing, pipeline transport (compressor stations), LNG
  petroleum_terminal: NAICS 424710 / 493190 bulk petroleum terminals and storage
RMP facility locations are not published in the FRS national file.
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data/raw/siting/frs"
cols = ["REGISTRY_ID", "PRIMARY_NAME", "STATE_CODE", "SITE_TYPE_NAME", "PGM_SYS_ACRNMS", "INTEREST_TYPES",
        "NAICS_CODES", "LATITUDE83", "LONGITUDE83"]
NAICS = {"refinery": r"\b324110\b", "chemical": r"\b325[1-9]\d{2}\b", "explosives": r"\b325920\b",
         "gas_processing": r"\b(211130|486210|221210)\b", "petroleum_terminal": r"\b(424710|493190)\b"}
keep = []
for chunk in pd.read_csv(RAW / "csv/NATIONAL_SINGLE.CSV", usecols=cols, chunksize=500_000, encoding="latin-1",
                         dtype=str, low_memory=False):
    p = chunk.PGM_SYS_ACRNMS.fillna("")
    n = chunk.NAICS_CODES.fillna("")
    flags = {"is_tri": p.str.contains(r"\bTRIS\b")}
    for k, pat in NAICS.items():
        flags[f"is_{k}"] = n.str.contains(pat, regex=True)
    sel = pd.concat(flags, axis=1).any(axis=1)
    sub = chunk[sel].copy()
    for k, v in flags.items():
        sub[k] = v[sel]
    keep.append(sub)
df = pd.concat(keep)
df["LATITUDE83"] = pd.to_numeric(df.LATITUDE83, errors="coerce")
df["LONGITUDE83"] = pd.to_numeric(df.LONGITUDE83, errors="coerce")
df = df.dropna(subset=["LATITUDE83", "LONGITUDE83"])
df = df[(df.LONGITUDE83 > -130) & (df.LONGITUDE83 < -60) & (df.LATITUDE83 > 20) & (df.LATITUDE83 < 55)]
df["is_rmp"] = False
df.to_parquet(RAW / "frs_rmp_tri.parquet", index=False)
print(len(df), "facilities;", {c: int(df[c].sum()) for c in df.columns if c.startswith("is_")})

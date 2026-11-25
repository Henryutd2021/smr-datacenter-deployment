#!/usr/bin/env python
"""Fetch zone / hub level day-ahead prices from ISO-native public sources (no GridStatus API rows).

Per ISO (gridstatus 0.30.1 library, official portals):
  NYISO  zonal DA LBMP (15 zones incl. externals)          - MIS CSV archive
  ISO-NE DA LMP, filtered to .Z.* load zones and .H.* hub  - web services
  MISO   DA ex-post LMP, filtered to Hub / Loadzone rows   - market reports (one daily file per day)
  CAISO  DA LMP for DLAP_* and TH_* locations              - OASIS

Each ISO-year is fetched in chunks, written to data/raw/lmp_native/<iso>/<iso>_da_<year>_<chunk>.parquet
(resume-safe: existing chunks are skipped) and finally concatenated to
data/raw/lmp_native/<iso>_da_zonal_<year>.parquet with a provenance record only when
no requested chunk failed. This does not certify hourly or location coverage.
ERCOT load zones / SPP hubs are NOT here (their public bulk paths return 404 in this library
version): ERCOT comes from the hand-downloaded NP4-180-ER annual archives, SPP only from the
reference snapshot; PJM is fetched by scripts/fetch_pjm_dm2_zonal_da_lmp.py
(fetch log: data/provenance/lmp_native_fetch_log.jsonl).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/lmp_native"
PROV = ROOT / "data/provenance"

CAISO_LOCATIONS = ["DLAP_PGAE-APND", "DLAP_SCE-APND", "DLAP_SDGE-APND", "DLAP_VEA-APND",
                   "TH_NP15_GEN-APND", "TH_SP15_GEN-APND", "TH_ZP26_GEN-APND"]


def _chunks(year: int, days: int):
    start = dt.date(year, 1, 1)
    end = dt.date(year + 1, 1, 1)
    d = start
    while d < end:
        e = min(d + dt.timedelta(days=days), end)
        yield d, e
        d = e


def _norm(df: pd.DataFrame, iso: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "iso": iso,
        "location": df["Location"].astype(str),
        "location_type": df["Location Type"].astype(str) if "Location Type" in df else "",
        "interval_start_utc": pd.to_datetime(df["Interval Start"], utc=True),
        "lmp": pd.to_numeric(df["LMP"], errors="coerce"),
        "energy": pd.to_numeric(df.get("Energy"), errors="coerce"),
        "congestion": pd.to_numeric(df.get("Congestion"), errors="coerce"),
        "loss": pd.to_numeric(df.get("Loss"), errors="coerce"),
    })
    return out


def fetch_iso_year(iso: str, year: int, sleep: float, log) -> Path:
    import gridstatus
    from gridstatus import Markets

    out_dir = RAW / iso.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    final = RAW / f"{iso.lower()}_da_zonal_{year}.parquet"
    if final.exists():
        log(f"{iso} {year}: final file exists, skipping")
        return final
    if iso == "NYISO":
        client, days = gridstatus.NYISO(), 31
        def fetch(s, e):
            return client.get_lmp(date=str(s), end=str(e), market=Markets.DAY_AHEAD_HOURLY, location_type="zone", verbose=False)
    elif iso == "ISONE":
        client, days = gridstatus.ISONE(), 7
        def fetch(s, e):
            df = client.get_lmp(date=str(s), end=str(e), market=Markets.DAY_AHEAD_HOURLY, verbose=False)
            return df[df["Location"].astype(str).str.startswith((".Z.", ".H."))]
    elif iso == "MISO":
        client, days = gridstatus.MISO(), 1
        def fetch(s, e):
            df = client.get_lmp(date=str(s), market=Markets.DAY_AHEAD_HOURLY, verbose=False)
            return df[df["Location Type"].astype(str).isin(["Hub", "Loadzone"])]
    elif iso == "CAISO":
        client, days = gridstatus.CAISO(), 7
        def fetch(s, e):
            return client.get_lmp(date=str(s), end=str(e), market=Markets.DAY_AHEAD_HOURLY, locations=CAISO_LOCATIONS, sleep=2, verbose=False)
    else:
        raise ValueError(iso)
    frames = []
    failed_chunks = []
    for s, e in _chunks(year, days):
        part = out_dir / f"{iso.lower()}_da_{year}_{s.isoformat()}.parquet"
        if part.exists():
            frames.append(pd.read_parquet(part))
            continue
        for attempt in range(4):
            try:
                df = _norm(fetch(s, e), iso)
                df.to_parquet(part, index=False)
                frames.append(df)
                log(f"{iso} {year} {s}..{e}: {len(df)} rows")
                break
            except Exception as ex:  # noqa: BLE001
                log(f"{iso} {year} {s}: attempt {attempt + 1} failed: {type(ex).__name__}: {str(ex)[:160]}")
                time.sleep(sleep * (attempt + 1) * 3)
        else:
            log(f"{iso} {year} {s}: giving up on this chunk")
            failed_chunks.append(s.isoformat())
        time.sleep(sleep)
    if failed_chunks:
        raise RuntimeError(
            f"{iso} {year}: incomplete download; failed chunks: {', '.join(failed_chunks)}; "
            "successful chunks retained for restart"
        )
    if not frames:
        raise RuntimeError(f"{iso} {year}: nothing fetched")
    full = pd.concat(frames, ignore_index=True).drop_duplicates(["location", "interval_start_utc"]).sort_values(["location", "interval_start_utc"])
    full.to_parquet(final, index=False)
    PROV.mkdir(parents=True, exist_ok=True)
    rec = dict(path=str(final.relative_to(ROOT)), iso=iso, year=year, rows=int(len(full)),
               locations=sorted(full["location"].unique().tolist()), retrieved_utc=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
               source="ISO-native public archive via gridstatus 0.30.1 library", chunk_days=days)
    with open(PROV / "lmp_native_fetch_log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    log(f"{iso} {year}: DONE {len(full)} rows, {full['location'].nunique()} locations -> {final}")
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--isos", default="NYISO,ISONE,CAISO,MISO")
    ap.add_argument("--years", default="2024")
    ap.add_argument("--sleep", type=float, default=2.0)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    logf = open(RAW / "fetch.log", "a")

    def log(msg: str) -> None:
        line = f"{dt.datetime.utcnow().isoformat(timespec='seconds')}Z {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    failed_downloads = 0
    for iso in a.isos.split(","):
        for year in [int(y) for y in a.years.split(",")]:
            try:
                fetch_iso_year(iso.strip(), year, a.sleep, log)
            except Exception:  # noqa: BLE001
                log(f"{iso} {year}: FAILED\n{traceback.format_exc()}")
                failed_downloads += 1
    if failed_downloads:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

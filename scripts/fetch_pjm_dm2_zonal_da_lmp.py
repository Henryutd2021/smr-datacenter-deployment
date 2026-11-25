#!/usr/bin/env python
"""Fetch PJM day-ahead hourly LMPs for all ZONE and HUB aggregates from Data Miner 2 (free key).

Monthly windows (<= 50,000 rows each), serial requests with sleep and retry on 429/5xx, resume-safe
parquet chunks under data/raw/lmp_native/pjm/. Key from PJM_DATAMINER2_KEY or
the project's .secrets/pjm_dataminer2.env (never printed).
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/lmp_native/pjm"
PROV = ROOT / "data/provenance"
SECRETS = ROOT / ".secrets/pjm_dataminer2.env"
URL = "https://api.pjm.com/api/v1/da_hrl_lmps"
FIELDS = "datetime_beginning_utc,datetime_beginning_ept,pnode_id,pnode_name,type,zone,total_lmp_da,system_energy_price_da,congestion_price_da,marginal_loss_price_da"


def load_key() -> str:
    k = os.environ.get("PJM_DATAMINER2_KEY", "").strip()
    if not k and SECRETS.exists():
        for line in SECRETS.read_text().splitlines():
            if line.startswith("PJM_DATAMINER2_KEY="):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise SystemExit("PJM Data Miner 2 key not found")
    return k


ARCHIVE_DAYS = 731  # PJM: data older than this is "archived"; one request may not span archived and standard data


def _windows(year: int, month: int) -> list[tuple[dt.date, dt.date]]:
    first = dt.date(year, month, 1)
    last = dt.date(year, month, calendar.monthrange(year, month)[1])
    boundary = dt.date.today() - dt.timedelta(days=ARCHIVE_DAYS)
    if first < boundary <= last:
        return [(first, boundary - dt.timedelta(days=1)), (boundary, last)]
    return [(first, last)]


def _fetch_window(key: str, start: dt.date, end: dt.date, agg_type: str, sleep: float, log) -> pd.DataFrame:
    rng = f"{start.month:02d}/{start.day:02d}/{start.year} 00:00to{end.month:02d}/{end.day:02d}/{end.year} 23:00"
    frames = []
    start_row = 1
    while True:
        # archived (>731 d) data rejects `fields` and pnode filters; type=ZONE/HUB aggregates are allowed
        params = {"rowCount": 50000, "startRow": start_row, "datetime_beginning_ept": rng, "type": agg_type,
                  "row_is_current": "TRUE"}
        for attempt in range(6):
            r = requests.get(URL, params=params, headers={"Ocp-Apim-Subscription-Key": key}, timeout=120)
            if r.status_code == 200:
                break
            wait = sleep * (2 ** attempt)
            log(f"  HTTP {r.status_code} on {start}..{end} {agg_type} row {start_row}; retry in {wait:.0f}s")
            time.sleep(wait)
        else:
            raise RuntimeError(f"PJM DM2 failed {start}..{end} {agg_type}: HTTP {r.status_code} {r.text[:200]}")
        payload = r.json()
        items = payload.get("items", payload if isinstance(payload, list) else [])
        if not items:
            break
        frames.append(pd.DataFrame(items))
        total = payload.get("totalRows", len(items)) if isinstance(payload, dict) else len(items)
        start_row += len(items)
        if start_row > total:
            break
        time.sleep(sleep)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_month(key: str, year: int, month: int, agg_type: str, sleep: float, log) -> pd.DataFrame:
    parts = [_fetch_window(key, s, e, agg_type, sleep, log) for s, e in _windows(year, month)]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", default="2024,2025")
    ap.add_argument("--types", default="ZONE,HUB")
    ap.add_argument("--sleep", type=float, default=4.0)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    logf = open(RAW / "fetch.log", "a")

    def log(msg: str) -> None:
        line = f"{dt.datetime.utcnow().isoformat(timespec='seconds')}Z {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    key = load_key()
    for year in [int(y) for y in a.years.split(",")]:
        final = ROOT / "data/raw/lmp_native" / f"pjm_da_zonal_{year}.parquet"
        if final.exists():
            log(f"PJM {year}: final exists, skip")
            continue
        parts = []
        for agg_type in a.types.split(","):
            for month in range(1, 13):
                part = RAW / f"pjm_da_{agg_type.lower()}_{year}_{month:02d}.parquet"
                if part.exists():
                    parts.append(pd.read_parquet(part))
                    continue
                df = fetch_month(key, year, month, agg_type, a.sleep, log)
                if df.empty:
                    log(f"PJM {year}-{month:02d} {agg_type}: EMPTY")
                    continue
                df.to_parquet(part, index=False)
                parts.append(df)
                log(f"PJM {year}-{month:02d} {agg_type}: {len(df)} rows, {df['pnode_name'].nunique()} locations")
                time.sleep(a.sleep)
        if not parts:
            continue
        full = pd.concat(parts, ignore_index=True)
        out = pd.DataFrame({
            "iso": "PJM", "location": full["pnode_name"].astype(str), "location_type": full["type"].astype(str),
            "interval_start_utc": pd.to_datetime(full["datetime_beginning_utc"], utc=True),
            "lmp": pd.to_numeric(full["total_lmp_da"], errors="coerce"),
            "energy": pd.to_numeric(full.get("system_energy_price_da"), errors="coerce"),
            "congestion": pd.to_numeric(full.get("congestion_price_da"), errors="coerce"),
            "loss": pd.to_numeric(full.get("marginal_loss_price_da"), errors="coerce"),
        }).drop_duplicates(["location", "interval_start_utc"]).sort_values(["location", "interval_start_utc"])
        out.to_parquet(final, index=False)
        PROV.mkdir(parents=True, exist_ok=True)
        with open(PROV / "lmp_native_fetch_log.jsonl", "a") as fh:
            fh.write(json.dumps(dict(path=str(final.relative_to(ROOT)), iso="PJM", year=year, rows=int(len(out)),
                                     locations=sorted(out.location.unique().tolist()),
                                     retrieved_utc=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
                                     source="PJM Data Miner 2 da_hrl_lmps type=ZONE/HUB (free subscription key)")) + "\n")
        log(f"PJM {year}: DONE {len(out)} rows -> {final}")


if __name__ == "__main__":
    main()

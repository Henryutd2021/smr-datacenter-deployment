"""Hourly electricity price data contract.

``price_series_hourly.parquet`` holds one 8760-hour day-ahead price series per ``series_id`` and
calendar year (``series_id`` = ``"<ISO>:<location>"``; leap days dropped; UTC hour index 0..8759).
Local reference hub/zone series (GridStatus API, 24 locations, 2022-2025) supplement
the ISO-native zonal downloads; no external project path is required.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HOURS = 8760
COLUMNS = ["series_id", "iso", "location", "year", "hour", "timestamp_utc", "price_usd_per_mwh"]


def build_contract_from_representative_parquet(src: Path | str, out: Path | str | None = None,
                                               market: str = "day_ahead") -> pd.DataFrame:
    raw = pd.read_parquet(src)
    if "market" in raw.columns:
        raw = raw[raw["market"] == market]
    frames = []
    for (iso, loc), g in raw.groupby(["iso", "location"], sort=True):
        c = _to_contract(str(iso), str(loc), g["interval_start_utc"], g["price_usd_per_mwh"])
        if c is None:
            raise ValueError(f"{iso}/{loc}: no complete year")
        frames.append(c)
    df = pd.concat(frames, ignore_index=True)[COLUMNS]
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
    return df


def load_price_series(path: Path | str, series_id: str, year: int) -> np.ndarray:
    df = pd.read_parquet(path, filters=[("series_id", "==", series_id), ("year", "==", int(year))])
    if len(df) != HOURS:
        raise ValueError(f"{series_id}/{year}: {len(df)} rows in contract, expected {HOURS}")
    return df.sort_values("hour")["price_usd_per_mwh"].to_numpy(float)


def available_series(path: Path | str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["series_id", "iso", "location", "year"])
    return df.drop_duplicates().sort_values(["iso", "location", "year"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Native ISO downloads -> contract frames
# ---------------------------------------------------------------------------------------------
ISO_TZ = {"PJM": "US/Eastern", "MISO": "EST", "ERCOT": "US/Central", "SPP": "US/Central", "CAISO": "US/Pacific",
          "NYISO": "US/Eastern", "ISO-NE": "US/Eastern", "ISONE": "US/Eastern"}
BOUNDARY_PAD_HOURS = 6   # a calendar-year download in ISO local time may miss a few UTC hours at the edges


def _to_contract(iso: str, location: str, ts_utc: pd.Series, price: pd.Series) -> pd.DataFrame | None:
    """Series -> contract rows. Years and the leap-day drop are defined in the ISO's local time; the
    hour index is chronological; up to BOUNDARY_PAD_HOURS missing edge hours are padded with the
    nearest value (partial years beyond that are skipped, never padded)."""
    tz = ISO_TZ.get(iso, "UTC")
    g = pd.DataFrame({"ts": pd.to_datetime(pd.Series(np.asarray(ts_utc)), utc=True).to_numpy(),
                      "p": pd.to_numeric(pd.Series(np.asarray(price)), errors="coerce").to_numpy(float)})
    g["ts"] = pd.to_datetime(g["ts"], utc=True)
    g = g.dropna().drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    local = g["ts"].dt.tz_convert(tz)
    g["year"] = local.dt.year.values
    g["leap"] = ((local.dt.month == 2) & (local.dt.day == 29)).values
    frames = []
    for year, gy in g.groupby("year"):
        gy = gy[~gy["leap"]]
        if len(gy) > HOURS or len(gy) < HOURS - BOUNDARY_PAD_HOURS:
            continue
        ts = gy["ts"].to_numpy()
        p = gy["p"].to_numpy(float)
        if len(gy) < HOURS:
            start_local = pd.Timestamp(year=int(year), month=1, day=1, tz=tz).tz_convert("UTC")
            full = pd.date_range(start_local, periods=8784 if pd.Timestamp(int(year), 12, 31).is_leap_year else HOURS, freq="h", tz="UTC")
            if pd.Timestamp(int(year), 12, 31).is_leap_year:
                loc_full = full.tz_convert(tz)
                full = full[~((loc_full.month == 2) & (loc_full.day == 29))]
            ser = pd.Series(p, index=pd.DatetimeIndex(ts, tz="UTC")).reindex(full)
            ser = ser.ffill().bfill()
            ts, p = full.to_numpy(), ser.to_numpy(float)
        frames.append(pd.DataFrame({
            "series_id": f"{iso}:{location}", "iso": iso, "location": location, "year": int(year),
            "hour": np.arange(HOURS, dtype=int), "timestamp_utc": ts, "price_usd_per_mwh": p,
        }))
    return pd.concat(frames, ignore_index=True) if frames else None


def contract_from_native_parquet(path: Path | str) -> pd.DataFrame:
    """Long native table (iso, location, interval_start_utc, lmp) -> contract rows for complete years."""
    raw = pd.read_parquet(path)
    iso = {"ISONE": "ISO-NE"}.get(str(raw["iso"].iloc[0]), str(raw["iso"].iloc[0]))
    out = []
    for loc, g in raw.groupby("location"):
        c = _to_contract(iso, str(loc), g["interval_start_utc"], g["lmp"])
        if c is not None:
            out.append(c)
    return pd.concat(out, ignore_index=True)[COLUMNS]


def contract_from_ercot_dam_archive(zip_path: Path | str) -> pd.DataFrame:
    """ERCOT NP4-180-ER 'Historical DAM Load Zone and Hub Prices' yearly zip (xlsx, one sheet per month).

    Columns: Delivery Date, Hour Ending, Repeated Hour Flag, Settlement Point, Settlement Point Price.
    Hour Ending is local (Central prevailing) 01:00..24:00; the repeated hour (DST fall-back) is flagged.
    """
    import io
    import zipfile

    z = zipfile.ZipFile(zip_path)
    name = [n for n in z.namelist() if n.lower().endswith((".xlsx", ".xls"))][0]
    x = pd.ExcelFile(io.BytesIO(z.read(name)))
    df = pd.concat([x.parse(s) for s in x.sheet_names], ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    date = pd.to_datetime(df["Delivery Date"])
    he = df["Hour Ending"].astype(str).str.split(":").str[0].astype(int)
    local_start = date + pd.to_timedelta(he - 1, unit="h")
    rep = df["Repeated Hour Flag"].astype(str).str.upper().isin(["Y", "TRUE", "1"])
    # local -> UTC: ambiguous fall-back hour resolved with the repeated-hour flag (first = DST, second = standard)
    local = pd.DatetimeIndex(local_start)
    ts_utc = local.tz_localize("US/Central", ambiguous=(~rep).to_numpy(), nonexistent="shift_forward").tz_convert("UTC")
    out = []
    for loc, idx in df.groupby("Settlement Point").groups.items():
        c = _to_contract("ERCOT", str(loc), pd.Series(ts_utc[idx]), df.loc[idx, "Settlement Point Price"])
        if c is not None:
            out.append(c)
    return pd.concat(out, ignore_index=True)[COLUMNS]


def merge_contracts(frames: list[pd.DataFrame], sources: list[str], priority: list[str]) -> pd.DataFrame:
    """Concatenate contract frames; for a (series_id, year) present in several sources keep the one
    whose source name comes first in ``priority``."""
    rank = {s: i for i, s in enumerate(priority)}
    tagged = [f.assign(_src=s, _rank=rank.get(s, len(rank))) for f, s in zip(frames, sources)]
    df = pd.concat(tagged, ignore_index=True)
    best = df.groupby(["series_id", "year"])["_rank"].transform("min")
    df = df[df["_rank"] == best].drop(columns=["_src", "_rank"])
    return df.sort_values(["series_id", "year", "hour"]).reset_index(drop=True)[COLUMNS]

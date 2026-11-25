"""Distance to US data centers from this repository's national and PNNL tables (``datacenter_analysis_2026-09-09``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pyproj import Transformer

from .. import ROOT
from ..grid import Grid
from . import LayerInfo
from .common import mask_and_distance

TABLES = [ROOT / "data/processed/datacenter_analysis_2026-09-09/sites_national.csv",
          ROOT / "data/processed/datacenter_analysis_2026-09-09/sites_pnnl.csv"]


def load() -> pd.DataFrame:
    frames = []
    for path in TABLES:
        if path.exists():
            df = pd.read_csv(path, low_memory=False)
            frames.append(df[["lat", "lon"]].assign(source=path.name))
    df = pd.concat(frames).dropna()
    return df[(df.lon > -130) & (df.lon < -60) & (df.lat > 20) & (df.lat < 55)]


def build(grid: Grid, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    dc = load()
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x, y = tr.transform(dc.lon.to_numpy(float), dc.lat.to_numpy(float))
    return mask_and_distance("datacenter", grid, out_dir, x=x, y=y, max_m=200_000, workers=workers,
                             description="US data centers (repository 2026-09-09 national clean table and PNNL atlas sites)",
                             sources=["repo_datacenter_tables_2026-09-09"], stats={"by_source": dc.source.value_counts().to_dict()}, reuse=False)

"""Layer builders. Each module exposes build(grid, out_dir, ...) -> list[LayerInfo]."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class LayerInfo:
    name: str
    path: str
    dtype: str
    units: str
    nodata: float | int | None
    sources: list[str]
    description: str
    scale_m: float = 90.0
    codes: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    built_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def update_manifest(out_dir: Path, infos: list[LayerInfo]) -> Path:
    path = out_dir / "layers_manifest.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    for info in infos:
        existing[info.name] = asdict(info)
    path.write_text(json.dumps(existing, indent=1, ensure_ascii=False))
    return path


def load_manifest(out_dir: Path) -> dict:
    path = out_dir / "layers_manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}

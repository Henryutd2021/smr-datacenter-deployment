#!/usr/bin/env python3
"""SHA-256 + size + retrieval time for every raw download under data/raw/siting (archives and pulled layers)."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data/raw/siting"
patterns = ["nlcd/*.zip", "padus/*.zip", "eia860/*.zip", "qfaults/*.zip", "crithab/*.zip", "nshm/*.zip", "frs/*.zip", "nid/*.gpkg",
            "tiger/*.zip", "tiger/*.txt", "nwi/*.zip", "usa_structures/*.zip", "uswtdb/*.zip", "uspvdb/*.zip", "karst/*.zip", "vs30/*.grd", "peeringdb/*.json", "wildfire/*.tif", "*/manifest.json", "3dep/manifest.json"]
entries = {}
for pat in patterns:
    for p in sorted(RAW.glob(pat)):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        st = p.stat()
        entries[str(p.relative_to(RAW))] = {"sha256": h.hexdigest(), "bytes": st.st_size,
                                            "modified_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()}
out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "files": entries}
(RAW / "manifest.json").write_text(json.dumps(out, indent=1))
print(len(entries), "files hashed")

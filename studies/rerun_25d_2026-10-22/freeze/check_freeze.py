"""Check the published results against their checksum manifest (read-only).

results_manifest.json (beside this file) lists every published file under results/rerun_25d_2026-10-22 and
results/supplement_unannounced_2026-11-24 with its sha256, and every symbolic link with its target. views/, which
postprocess/make_views.py rebuilds with absolute links, and analysis/_superseded/ are not published and not listed.
Each tree also has a digest: the sha256 of the sorted lines "<file sha256>  <path>".

From the repository root:
    .venv/bin/python studies/rerun_25d_2026-10-22/freeze/check_freeze.py           # changed, missing and added files
    .venv/bin/python studies/rerun_25d_2026-10-22/freeze/check_freeze.py --write   # rewrite the manifest

Run --write only after a new post-processing run has replaced analysis/ and report/ on purpose. Exit status 1 on any
difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = Path(__file__).with_name("results_manifest.json")
TREES = ("results/rerun_25d_2026-10-22", "results/supplement_unannounced_2026-11-24")
SKIP_DIRS = {"results/rerun_25d_2026-10-22/views", "results/rerun_25d_2026-10-22/analysis/_superseded"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def scan(folder: str) -> tuple[dict[str, str], dict[str, str]]:
    files, links = [], {}
    for dirpath, dirnames, filenames in os.walk(ROOT / folder):
        rel_dir = str(Path(dirpath).relative_to(ROOT))
        for name in sorted(dirnames + filenames):
            p = Path(dirpath) / name
            rel = f"{rel_dir}/{name}"
            if rel in SKIP_DIRS or name == "__pycache__":
                continue
            if p.is_symlink():
                links[rel] = os.readlink(p)
            elif p.is_file():
                files.append(rel)
        dirnames[:] = [d for d in dirnames if f"{rel_dir}/{d}" not in SKIP_DIRS and d != "__pycache__"
                       and not (Path(dirpath) / d).is_symlink()]
    with ThreadPoolExecutor(16) as pool:
        digests = dict(zip(files, pool.map(lambda f: sha(ROOT / f), files)))
    return digests, links


def digest(files: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{files[f]}  {f}\n" for f in sorted(files)).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write results_manifest.json from the local trees")
    args = ap.parse_args()
    current = {tree: scan(tree) for tree in TREES}
    if args.write:
        record = dict(description="sha256 of every published results file (paths relative to the repository root)",
                      trees={tree: dict(n_files=len(files), digest=digest(files), symlinks=dict(sorted(links.items())),
                                        files=dict(sorted(files.items())))
                             for tree, (files, links) in current.items()})
        MANIFEST.write_text(json.dumps(record, indent=1) + "\n")
        print(f"wrote {MANIFEST.relative_to(ROOT)}: " + ", ".join(f"{t} {len(f)} files" for t, (f, _) in current.items()))
        return
    manifest = json.loads(MANIFEST.read_text())
    bad = 0
    for tree, (files, links) in current.items():
        want = manifest["trees"][tree]
        changed = sorted(f for f in set(want["files"]) | set(files) if want["files"].get(f) != files.get(f))
        link_changes = sorted(f for f in set(want["symlinks"]) | set(links) if want["symlinks"].get(f) != links.get(f))
        ok = not changed and not link_changes
        bad += not ok
        print(f"{tree}: {len(files)} files, {len(links)} symlinks: {'matches the manifest' if ok else 'DIFFERS'}")
        for f in changed[:50]:
            print(f"  {'missing' if f not in files else 'added' if f not in want['files'] else 'changed'}: {f}")
        if len(changed) > 50:
            print(f"  ... {len(changed) - 50} more")
        for f in link_changes:
            print(f"  symlink {'missing' if f not in links else 'added' if f not in want['symlinks'] else 'changed'}: {f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

"""Evidence that the current code and inputs build the same models as the published runs (no solve).

For every published run of the 25d batch and of the unannounced-load supplement, rebuild the model from the run's saved
config.yaml with the current code and inputs (assemble.build) and compare runner.model_fingerprint with the fingerprint
the run recorded:
  - each stage run (summary.csv model_fingerprint; a frontier run records the model at zero uplift),
  - each threshold plan (threshold_plan/summary.json),
  - each L3 refinement probe (refine_l3/<cell>/window_solves.csv: the cell's config at the probe's uplift).
Configurations saved before the layout.NOOP_KEYS existed get them at their no-op defaults, as the current config loader
resolves them. Inputs whose current bytes differ from the hash the runs recorded (run_meta.json input_hashes) are listed
under replaced_inputs; the fingerprints show whether such a replacement changes any model.

Writes model_fingerprints.json beside this file with the sha256 of every file the execution identity hashes; the
post-processing accepts the current tree only while that record reports all_match and those files are unchanged
(code_check.py). Exit status 1 when a fingerprint differs.

Usage: python model_fingerprints.py [--workers N]
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_check  # noqa: E402
from layout import HERE, NOOP_KEYS, ROOT, RUN, SUPPLEMENT  # noqa: E402

BATCHES = {
    "rerun_25d_2026-10-22": (RUN, ("stage1_main", "stage1_l3", "stage2_fixed", "stage3_l3", "stage4_fixed", "stage4_l3",
                                   "stage5_anchors"), "stage1_l3"),
    "supplement_unannounced_2026-11-24": (SUPPLEMENT, ("plans", "frontier_l3", "l3_paths"), "frontier_l3"),
}


def with_defaults(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    for dotted, value in NOOP_KEYS.items():
        *path, leaf = dotted.split(".")
        node = out
        for k in path:
            node = node[k]
        node.setdefault(leaf, value)
    return out


def items() -> list[dict]:
    out = []
    for batch, (root, stages, l3_stage) in BATCHES.items():
        for stage in stages:
            for row in csv.DictReader(open(root / stage / "summary.csv")):
                run = root / stage / row["run_id"]
                out.append(dict(batch=batch, kind="run", path=f"{stage}/{row['run_id']}", config=str(run / "config.yaml"),
                                uplift=None, recorded=row["model_fingerprint"]))
                plan = run / "threshold_plan"
                if (plan / "summary.json").is_file():
                    out.append(dict(batch=batch, kind="threshold_plan", path=f"{stage}/{row['run_id']}/threshold_plan",
                                    config=str(plan / "config.yaml"), uplift=None,
                                    recorded=json.loads((plan / "summary.json").read_text())["model_fingerprint"]))
        for cell in sorted(p for p in (root / "refine_l3").glob("*") if (p / "window_solves.csv").is_file()):
            seen = {}
            for r in csv.DictReader(open(cell / "window_solves.csv")):
                if r["status"] != "skipped" and r["fingerprint"]:
                    seen.setdefault(float(r["uplift"]), set()).add(r["fingerprint"])
            for uplift, fps in sorted(seen.items()):
                assert len(fps) == 1, (cell, uplift, fps)
                out.append(dict(batch=batch, kind="refinement_probe", path=f"refine_l3/{cell.name}",
                                config=str(root / l3_stage / cell.name / "config.yaml"), uplift=uplift, recorded=fps.pop()))
    return out


def recorded_inputs() -> dict[str, set]:
    """Every input hash the published runs recorded, by repository-relative path."""
    out = defaultdict(set)
    for root, stages, _ in BATCHES.values():
        for stage in stages:
            for meta in sorted((root / stage).glob("*/run_meta.json")) + sorted((root / stage).glob("*/threshold_plan/run_meta.json")):
                for path, digest in json.loads(meta.read_text()).get("input_hashes", {}).items():
                    out[path].add(digest)
    return out


def one(item: dict) -> dict:
    import yaml
    from smr_dc_learning.commercialization import ROOT as CODE_ROOT, assemble, runner
    cfg = with_defaults(yaml.safe_load(Path(item["config"]).read_text()))
    if item["uplift"] is not None:
        cfg["wtp"]["uplift_usd_per_mwh"] = float(item["uplift"])
    data, _ = assemble.build(CODE_ROOT, cfg)
    got = runner.model_fingerprint(data, cfg)
    return {**{k: v for k, v in item.items() if k != "config"}, "recomputed": got, "match": got == item["recorded"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32, help="processes, one model build each (about 2 GB per process)")
    args = ap.parse_args()
    import yaml
    from smr_dc_learning.commercialization import ROOT as CODE_ROOT, provenance
    assert Path(CODE_ROOT).resolve() == ROOT, f"smr_dc_learning imported from {CODE_ROOT}, not from {ROOT}"
    todo = items()
    inputs = {json.dumps(yaml.safe_load(Path(i["config"]).read_text())["inputs"], sort_keys=True) for i in todo}
    assert len(inputs) == 1, inputs
    inputs = json.loads(inputs.pop())
    files_before = code_check.code_files(inputs)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(one, todo, chunksize=1))
    files = code_check.code_files(inputs)
    assert files == files_before, "code or inputs changed while the fingerprints were computed"
    replaced = {path: dict(recorded=sorted(digests), published=files.get(path) or code_check.file_hash(ROOT / path))
                for path, digests in sorted(recorded_inputs().items())
                if (files.get(path) or code_check.file_hash(ROOT / path)) not in digests}
    by = Counter((r["batch"], r["kind"]) for r in rows)
    ok = Counter((r["batch"], r["kind"]) for r in rows if r["match"])
    env = provenance.environment()
    out = dict(
        description=("Model fingerprints of every published run recomputed with the code and inputs whose sha256 are listed "
                     "under files; all_match true means the current tree builds exactly the models the runs solved."),
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        inputs=inputs, files=files, code_sha256=code_check.files_digest(files), defaults_added=NOOP_KEYS,
        replaced_inputs=replaced, python=env["python"],
        counts={f"{b}/{k}": dict(n=n, matched=ok[b, k]) for (b, k), n in sorted(by.items())},
        n_runs=len(rows), n_match=sum(r["match"] for r in rows), all_match=all(r["match"] for r in rows),
        mismatches=[r for r in rows if not r["match"]], workers=args.workers, wall_s=round(time.time() - t0), runs=rows)
    path = HERE / "model_fingerprints.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "files")}, indent=1))
    sys.exit(0 if out["all_match"] else 1)


if __name__ == "__main__":
    main()

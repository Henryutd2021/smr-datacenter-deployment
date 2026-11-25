"""Shared helpers of the diagnostics scripts: batch checks, code identity, data root, symlink-aware scans.

The 25d views hold symlinked run directories; Path.rglob does not descend into them (Python 3.10), so every scan
here walks with followlinks. On a plain batch tree the scan returns exactly sorted(batch.rglob("summary.json")).

Code identity: each batch's experiments_meta.json records the commit it ran from and whether the tree was clean. The
current tree is accepted as that code when every batch ran from a clean commit and the fingerprint evidence of
code_check.py accepts the current code and inputs (model_fingerprints.json).

Data root: diagnostics.analyze_run re-reads the run's configured inputs (LEU supply path; regional supply for grid
delivery years, checked against run_meta.json input hashes) relative to a root. A batch run from a code snapshot
reads them from that snapshot; otherwise from this repository.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from layout import ROOT, RUN, VIEWS

import code_check  # noqa: E402

DEFAULT_WORKERS = 2   # while a 62-worker batch shares the machine
MAX_WORKERS = 32      # half the 64 physical cores once the driver has finished


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def single_thread_env() -> None:
    """No BLAS thread pools and no bytecode writes into src/ (a running batch hashes src/)."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def batch_meta(batch: Path) -> dict:
    meta = json.loads((batch / "experiments_meta.json").read_text())
    if meta.get("status") != "done" or not meta.get("execution_identity_unchanged"):
        raise ValueError(f"Batch is incomplete or invalidated: {batch}")
    return meta


def summary_paths(batch: Path) -> list[Path]:
    found = [Path(d) / "summary.json" for d, _, files in os.walk(batch, followlinks=True) if "summary.json" in files]
    return sorted(found)


def code_identity(metas: dict[str, dict]) -> dict:
    """The code each batch recorded, and whether the current tree is accepted as that code: every batch ran from a clean
    commit (not from a code snapshot) and the fingerprint evidence accepts the current code and inputs."""
    batches = {name: dict(git_commit=m.get("git_commit"), git_dirty=m.get("git_dirty"), code_snapshot=m.get("code_snapshot"))
               for name, m in metas.items()}
    clean = all(b["git_dirty"] is False and not b["code_snapshot"] for b in batches.values())
    evidence = {k: v for k, v in code_check.acceptance().items() if k != "replaced_inputs"}
    matches = clean and evidence["accepted"]
    record = dict(batches=batches, batches_ran_from_clean_commits=clean, fingerprint_evidence=evidence,
                  live_code_is_batch_code=matches)
    if not matches:
        raise SystemExit(f"The current code is not accepted as the batch code (clean commits {clean}, evidence "
                         f"{json.dumps(evidence)}): {json.dumps(batches)}")
    return record


class _AcceptedInputs:
    """Stand-in for the json module inside diagnostics.py (see accept_replaced_inputs)."""

    def __init__(self, replaced: dict):
        self.replaced = replaced

    def loads(self, text, **kwargs):
        value = json.loads(text, **kwargs)
        if isinstance(value, dict) and "git_commit" in value and isinstance(value.get("input_hashes"), dict):
            value["input_hashes"] = {
                path: self.replaced[path]["published"] if path in self.replaced and digest in self.replaced[path]["recorded"]
                else digest for path, digest in value["input_hashes"].items()}
        return value

    @staticmethod
    def dumps(value, **kwargs):
        return json.dumps(value, **kwargs)


def accept_replaced_inputs(diagnostics_module) -> dict:
    """Let diagnostics.analyze_run accept the published replacements of recorded inputs.

    For runs whose plants.csv lacks delivery_year, analyze_run rebuilds the regional supply and refuses when an input hash
    recorded in run_meta.json differs from the current file. Some published inputs differ byte-wise from the files the
    runs recorded (provenance text and comments reworded); model_fingerprints.json lists them under replaced_inputs and
    shows that every model is unchanged. While that evidence is accepted, analyze_run reads each run_meta.json with such
    a recorded hash read as the published file's hash, for exactly those files; every other input is compared as before,
    and the hashes analyze_run records are those of the current files. Returns the replacements in force.
    """
    evidence = code_check.acceptance()
    replaced = evidence.get("replaced_inputs", {}) if evidence["accepted"] else {}
    if replaced and not isinstance(diagnostics_module.json, _AcceptedInputs):
        diagnostics_module.json = _AcceptedInputs(replaced)
    return replaced


def data_root(meta: dict) -> Path:
    snapshot = meta.get("code_snapshot")
    return Path(snapshot) if snapshot else ROOT


def check_out_dir(out: Path) -> Path:
    """Outputs never go into the 25d stage directories or the views."""
    out = out.resolve()
    banned = [VIEWS.resolve(), *(p.resolve() for p in RUN.glob("stage*"))]
    for b in banned:
        if out == b or b in out.parents:
            raise SystemExit(f"Refusing to write into {b}")
    return out


def run_label(identity: dict) -> str:
    """Short provenance label for notes: the batch commit, or the code snapshot."""
    first = next(iter(identity["batches"].values()))
    if first["code_snapshot"]:
        return f"code snapshot {Path(first['code_snapshot']).name} (git {str(first['git_commit'])[:7]})"
    return f"git {str(first['git_commit'])[:7]}"


def sustained_tree(sustained, batch: Path, out: Path) -> dict:
    """posthoc_sustained.analyze_tree with a symlink-following scan; same outputs, same metadata schema."""
    from datetime import datetime, timezone

    root, out = Path(batch).resolve(), Path(out).resolve()
    summaries = summary_paths(root)
    if not summaries:
        raise ValueError(f"No summary.json files found under {root}")
    if any((out / name).exists() for name in sustained.OUTPUT_NAMES):
        raise FileExistsError("Refusing to overwrite existing postprocessing outputs; use a new --out-dir")
    rows, annual, details = [], [], []
    for path in summaries:
        row, yearly, detail = sustained.analyze_run(path.parent)
        relative = str(path.parent.relative_to(root))
        row["run_relative_path"] = relative
        for record in yearly:
            record["run_relative_path"] = relative
        detail["run_relative_path"] = relative
        rows.append(row)
        annual.extend(yearly)
        details.append(detail)
    counts = {status: sum(r["analysis_status"] == status for r in rows)
              for status in ("available", "unavailable", "invalid_input", "not_run_summary")}
    metadata = dict(
        schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(), results_root=str(root),
        output_directory=str(out), scanned_summaries=len(rows), analysis_counts=counts, annual_rows=len(annual),
        criterion_disagreements=sum(r["original_order_criterion_consistent"] is False for r in rows),
        tolerance=dict(cohort_npv_usd=sustained.NPV_TOLERANCE_USD,
                       cohort_npv_comparison_epsilon_usd=sustained.NPV_COMPARISON_EPSILON_USD,
                       ordered_modules=sustained.ORDER_TOLERANCE_MODULES),
        interpretation=sustained.INTERPRETATION, sources=details, script_sha256=sha(Path(sustained.__file__)))
    out.mkdir(parents=True, exist_ok=True)
    sustained._write_csv(out / sustained.OUTPUT_NAMES[0], rows, list(sustained._record(root)))
    sustained._write_csv(out / sustained.OUTPUT_NAMES[1], annual, sustained.ANNUAL_FIELDS)
    with (out / sustained.OUTPUT_NAMES[2]).open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return metadata

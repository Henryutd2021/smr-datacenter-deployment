"""Acceptance of the published code and results as the code and results of the paper batch.

Every run of the batch recorded the commit of the development repository it ran from and an execution identity that
hashes the exact source files, resolved configurations, inputs and package versions. The published repository has the
same model code with comments and a few provenance texts reworded, so those commits and identities cannot be recomputed
here. The post-processing accepts the published tree on two kinds of evidence instead:

* model_fingerprints.json, written by model_fingerprints.py: the model of every published run (stage runs, threshold
  plans, L3 refinement probes, supplement runs) rebuilt with the current code and inputs, without solving, and its
  fingerprint (runner.model_fingerprint: every table, array and setting the solver reads) compared with the one the run
  recorded. The record holds the sha256 of every file the execution identity hashes (the .py/.yaml/.yml/.toml files
  under src/, config/, scripts/ and siting/config/, pyproject.toml, requirements-lock.txt, the runtime tables, the
  integrated configs and the component workbooks). acceptance() holds only while every fingerprint matched and every one
  of those files still has its recorded content, so any later change to the code or inputs invalidates the evidence
  until model_fingerprints.py is rerun.
* published_edits.json of each results folder: the as-run files whose bytes were edited for publication (absolute paths
  made repository-relative, comments reworded), with their original and published sha256. same_file() and
  identity_ok() accept a recorded hash for the file itself or for its documented published edit, nothing else.

Configurations saved before the NOOP_KEYS existed differ from today's resolved configurations only by those keys at
their no-op defaults; same_config() ignores them.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
from pathlib import Path

from layout import HERE, NOOP_KEYS, ROOT, RUN, SUPPLEMENT

EVIDENCE = HERE / "model_fingerprints.json"
EDIT_RECORDS = (RUN / "published_edits.json", SUPPLEMENT / "published_edits.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(recorded: str) -> Path:
    """A path recorded by a run: absolute as written, or relative to the repository root the runs were started from."""
    return ROOT / recorded


def code_files(inputs: dict) -> dict:
    """sha256 of every file the execution identity hashes for runs with this inputs block (provenance.execution_identity)."""
    from smr_dc_learning.commercialization import ROOT as CODE_ROOT, provenance
    assert Path(CODE_ROOT).resolve() == ROOT, f"smr_dc_learning imported from {CODE_ROOT}, not from {ROOT}"
    return provenance.execution_identity(ROOT, [dict(inputs=inputs)])["files"]


def files_digest(files: dict) -> str:
    return sha(json.dumps(files, sort_keys=True).encode())


@functools.cache
def acceptance() -> dict:
    """Whether model_fingerprints.json accepts the current tree: all fingerprints matched and no hashed file changed."""
    rec = dict(evidence=str(EVIDENCE.relative_to(ROOT)), accepted=False)
    if not EVIDENCE.is_file():
        return dict(rec, reason="no fingerprint evidence; run model_fingerprints.py")
    evidence = json.loads(EVIDENCE.read_text())
    files = code_files(evidence["inputs"])
    changed = sorted(k for k in set(files) | set(evidence["files"]) if files.get(k) != evidence["files"].get(k))
    rec.update(code_sha256=evidence["code_sha256"], live_code_sha256=files_digest(files), n_runs=evidence["n_runs"],
               n_match=evidence["n_match"], all_match=evidence["all_match"], changed_files=changed,
               replaced_inputs=evidence["replaced_inputs"])
    if not evidence["all_match"]:
        return dict(rec, reason=f"{evidence['n_runs'] - evidence['n_match']} fingerprints differ")
    if changed or rec["live_code_sha256"] != evidence["code_sha256"]:
        return dict(rec, reason=f"{len(changed)} hashed files changed since the evidence was written; rerun model_fingerprints.py")
    return dict(rec, accepted=True)


def require() -> dict:
    """acceptance(), or exit with its reason."""
    rec = acceptance()
    if not rec["accepted"]:
        raise SystemExit(f"The current code is not accepted as the batch code: {rec.get('reason')} ({rec['evidence']})")
    return rec


def input_mismatches(root: Path, recorded: dict) -> list[str]:
    """Inputs whose current file does not have the hash a run recorded, except the inputs the accepted evidence lists as
    replaced by exactly that recorded hash and the current file."""
    replaced = acceptance()["replaced_inputs"] if acceptance()["accepted"] else {}
    out = []
    for path, expected in recorded.items():
        current = file_hash(Path(root) / path)
        if current == expected:
            continue
        rec = replaced.get(path)
        if not (rec and expected in rec["recorded"] and current == rec["published"]):
            out.append(path)
    return out


@functools.cache
def _edits() -> tuple[frozenset, frozenset]:
    files, identities = set(), set()
    for path in EDIT_RECORDS:
        if path.is_file():
            for f in json.loads(path.read_text())["files"]:
                files.add((f["original_sha256"], f["published_sha256"]))
                if "identity_sha256" in f:
                    identities.add((f["identity_sha256"], f["published_content_sha256"]))
    return frozenset(files), frozenset(identities)


def same_file(path: Path, recorded: str | None) -> bool:
    """The file has the sha256 a run recorded for it, or is the documented published edit of that file."""
    current = file_hash(path)
    return current is not None and (current == recorded or (recorded, current) in _edits()[0])


def identity_ok(identity: dict) -> bool:
    """An execution_identity.json hashes to its own sha256, or is the documented published edit of such a file."""
    content = {k: v for k, v in identity.items() if k != "sha256"}
    digest = sha(json.dumps(content, sort_keys=True, default=str).encode())
    return digest == identity["sha256"] or (identity["sha256"], digest) in _edits()[1]


def strip_noop_keys(keys) -> list[str]:
    """Dotted config keys minus the NOOP_KEYS."""
    return [k for k in keys if k not in NOOP_KEYS]


def without_noop_keys(cfg: dict) -> dict:
    """A copy of a resolved config without the NOOP_KEYS that hold their no-op default (for comparing a config saved
    before those keys existed with one resolved now)."""
    out = copy.deepcopy(cfg)
    for dotted, default in NOOP_KEYS.items():
        *path, leaf = dotted.split(".")
        node = out
        for k in path:
            node = node.get(k) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict) and leaf in node and node[leaf] == default:
            del node[leaf]
    return out


def same_config(saved: dict, resolved: dict) -> bool:
    return without_noop_keys(saved) == without_noop_keys(resolved)

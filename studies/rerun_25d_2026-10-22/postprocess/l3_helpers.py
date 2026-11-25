"""Read-only checks shared by export_l3.py, derive_min_support.py and summarize_support.py.

Code identity: a batch run from a frozen code snapshot names it (code_snapshot); run the scripts with --code-root set to
it. A 25d view or stage records the commit it ran from (git_commit) and a clean tree; the current tree is accepted as that
code when the fingerprint evidence of code_check.py accepts it, so that experiments.run_config reproduces the resolved
configurations the batch ran. A view built by make_views.py lists its source stages (source_stages), each checked.
Nothing here assembles or solves a model.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import ANALYSIS, ROOT, RUN, VIEWS, at, rel  # noqa: E402,F401
import code_check  # noqa: E402

IDENTITY_KEYS = ("git_commit", "git_dirty", "git_diff_sha256", "code_snapshot", "snapshot_identity_sha256")
SCAN_MAX = 150.0


def file_hash(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def chdir(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_code(code_root: Path):
    """Import smr_dc_learning from code_root/src ahead of any installed copy; returns its commercialization package."""
    code_root = Path(code_root).resolve()
    sys.path.insert(0, str(code_root / "src"))
    import smr_dc_learning.commercialization as package
    assert Path(package.ROOT).resolve() == code_root, (package.ROOT, code_root)
    return package


def prepare_out(out: Path, allowed: list[Path], overwrite: bool) -> Path:
    """Create a fresh output directory, only under the allowed roots (never a stage directory)."""
    out = Path(out).resolve()
    assert any(out.is_relative_to(Path(a).resolve()) for a in allowed), f"refusing to write {out}"
    assert not any(out.is_relative_to(p.resolve()) for p in RUN.glob("stage*"))
    if out.exists():
        assert overwrite, f"{out} exists; pass --overwrite to replace it"
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return out


def stage_metas(folder: Path, meta: dict) -> dict:
    """experiments_meta.json of each source stage of a view; a plain batch is its own single stage."""
    if "source_stages" not in meta:
        return {Path(folder).name: meta}
    return {stage: json.loads((at(info["path"]) / "experiments_meta.json").read_text())
            for stage, info in meta["source_stages"].items()}


# commit -> commits recorded by the same stage with an unchanged execution identity (check_code fills it)
_EQUIVALENT: dict = {}


def check_code(folder: Path, meta: dict, root: Path, runner) -> dict:
    """Verify that code_root is the code the batch ran; returns runner.git_state(code_root).

    A stage that started at one commit and ended at another with an unchanged execution identity (which hashes the
    content of every code path) shows that both commits have the same code; same_code() accepts either."""
    root = Path(root).resolve()
    state = runner.git_state(root)
    for stage, smeta in stage_metas(folder, meta).items():
        if smeta.get("code_snapshot"):
            assert Path(smeta["code_snapshot"]).resolve() == root, f"{folder} ({stage}): use --code-root {smeta['code_snapshot']}"
            assert state.get("snapshot_identity_sha256") == smeta["snapshot_identity_sha256"], f"{folder}: code snapshot changed"
        else:
            assert root == ROOT.resolve(), f"{folder} ({stage}) ran from a repository; use --code-root {ROOT}"
            commit = smeta.get("git_commit")
            assert commit and smeta.get("git_dirty") is False, f"{folder} ({stage}) ran on a dirty or unknown tree"
            code_check.require()
            if smeta.get("execution_identity_unchanged") is True and smeta.get("git_commit_end"):
                same = {commit, smeta["git_commit_end"]}
                for c in same:
                    _EQUIVALENT.setdefault(c, set()).update(same)
    return state


def code_commit(meta: dict, state: dict) -> str:
    """The code identity a record names: a code snapshot's identity, or the commit the batch ran."""
    return state.get("snapshot_identity_sha256") or meta["git_commit"]


def run_identity(meta: dict) -> dict:
    """The code identity fields every run_meta.json of the batch must repeat."""
    return {key: meta[key] for key in IDENTITY_KEYS if key in meta}


_EQUIVALENT: dict = {}


def same_code(run_meta: dict, identity: dict) -> bool:
    """run_meta.json repeats the batch identity. A run records the commit checked out when it finishes, so a commit made
    during the batch that left the code unchanged shows up as another git_commit: accepted when its stage recorded both
    commits with an unchanged execution identity (check_code)."""
    for key, value in identity.items():
        actual = run_meta.get(key)
        if actual == value:
            continue
        if key != "git_commit" or "code_snapshot" in identity or not actual:
            return False
        if actual not in _EQUIVALENT.get(value, ()):
            return False
    return True


def check_execution_identity(folder: Path, meta: dict, root: Path, provenance) -> str:
    """Recompute the batch's execution identity from code_root (one per source stage of a view); returns its sha256."""
    identity = json.loads((Path(folder) / "execution_identity.json").read_text())
    metas = stage_metas(folder, meta)
    parts = identity["stages"] if "stages" in identity else {next(iter(metas)): identity}
    assert set(parts) == set(metas), (folder, sorted(parts), sorted(metas))
    for stage, part in parts.items():
        commit = metas[stage].get("git_commit")
        if commit and not metas[stage].get("code_snapshot"):
            # a batch run from a commit of the development repository: its file hashes cannot be recomputed from the
            # published tree, so the identity is checked for integrity (its digest, or its documented published edit)
            # and the fingerprint evidence stands in for the recomputation
            code_check.require()
            assert code_check.identity_ok(part), f"{folder} ({stage}): identity record does not hash to its digest"
            assert part["sha256"] == metas[stage]["execution_identity_sha256"], f"{folder} ({stage}): identity record differs"
            continue
        with chdir(root):  # the identity records cwd/gurobi.env; snapshot batches ran from the code root
            current = provenance.execution_identity(Path(root), part["configs"])["sha256"]
        assert current == part["sha256"] == metas[stage]["execution_identity_sha256"], \
            f"{folder} ({stage}): code, configs, inputs or environment changed since the batch ran"
    if "stages" in identity:
        assert sha(json.dumps(identity["stages"], sort_keys=True, default=str).encode()) == identity["sha256"]
    assert identity["sha256"] == meta["execution_identity_sha256"] == meta["execution_identity_end_sha256"]
    return identity["sha256"]


def verify_completed_batch(folder: Path, root: Path, provenance, expected_count: int) -> tuple[pd.DataFrame, dict]:
    """A done batch (every source stage done) with an unchanged identity, its plan as recorded and expected_count rows."""
    folder = Path(folder)
    meta = json.loads((folder / "experiments_meta.json").read_text())
    assert meta["status"] == "done" and meta["execution_identity_unchanged"], f"{folder}: status {meta['status']}"
    for stage, smeta in stage_metas(folder, meta).items():
        assert smeta["status"] == "done" and smeta["execution_identity_unchanged"], f"{folder} ({stage}): {smeta['status']}"
        assert smeta["execution_identity_sha256"] == smeta["execution_identity_end_sha256"]
    assert file_hash(folder / "plan.csv") == meta["plan_sha256"]
    check_execution_identity(folder, meta, root, provenance)
    frame = pd.read_csv(folder / "summary.csv")
    assert len(frame) == meta["n_runs"] == meta["n_done"] == expected_count, (folder, len(frame), expected_count)
    return frame, meta


def expected_runs(folder: Path, meta: dict, experiment: str, experiments) -> tuple[dict, Path]:
    """The experiment's runs re-expanded from the scenarios file its batch ran (hash checked), keyed by run_id."""
    sources = [m for m in stage_metas(folder, meta).values() if experiment in m["experiments"]]
    assert len(sources) == 1, (folder, experiment)
    path = at(sources[0]["scenarios_path"])
    assert code_check.same_file(path, sources[0]["scenarios_sha256"]), f"{path} changed since the batch ran"
    spec = yaml.safe_load(path.read_text())["experiments"][experiment]
    return {run["run_id"]: run for run in experiments.expand(experiment, spec)}, path


def check_plan(folder: Path, runs: dict, experiment: str) -> None:
    """The batch's plan.csv lists exactly these runs of the experiment with the same overrides."""
    plan = pd.read_csv(Path(folder) / "plan.csv", dtype=str, keep_default_na=False)
    plan = plan.loc[plan.experiment.eq(experiment)]
    assert set(plan.run_id) == set(runs), (folder, experiment)
    for row in plan.to_dict("records"):
        assert json.loads(row["overrides"]) == runs[row["run_id"]]["overrides"], row["run_id"]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def partial_rows(raw: bytes) -> dict:
    rows = {}
    for number, line in enumerate(raw.decode().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("run_id"):
            rows[row["run_id"]] = (row, number)
    return rows


def verify_cell(folder: Path, row: dict, run: dict, identity: dict, root: Path, experiments) -> dict:
    """One frontier cell: plan overrides, resolved config, code identity, recorded result and input hashes."""
    assert json.loads(row["overrides"]) == run["overrides"], row["run_id"]
    assert row["lens"] == run["lens"]
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    assert code_check.same_config(cfg, experiments.run_config(run)), row["run_id"]
    meta = json.loads((folder / "run_meta.json").read_text())
    assert same_code(meta, identity), (row["run_id"], "code identity")
    for key, value in meta["result"].items():
        assert clean(row[key]) == clean(value), (row["run_id"], key)
    assert not code_check.input_mismatches(root, meta["input_hashes"]), (row["run_id"], "input hashes")
    return {str(folder / name): file_hash(folder / name) for name in ("config.yaml", "probes.csv", "run_meta.json")}


def classification(row: dict, scan_max: float = SCAN_MAX) -> str:
    required, lower = clean(row.get("required_uplift_usd_per_mwh")), clean(row.get("uplift_below_usd_per_mwh"))
    proven = row.get("status") != "error" and bool(row.get("bracket_proven", False))
    if not proven:
        return "unresolved"
    if required == 0:
        return "zero"
    if required is None:
        assert lower == scan_max
        return "above_scan_max"
    assert lower is not None and 0 <= lower < required and required - lower <= 2.0
    return "finite_bracket"


def learning_label(ov: dict) -> str:
    learning = ov["cost"].get("learning", {})
    if learning.get("form") == "system_lr":
        return f"system_{100 * learning['system_lr']['learning_rate']:g}pct"
    if learning.get("noak_premium_learning_rate", 0):
        return "component_base_premium_9.5pct"
    return "component_" + learning.get("case", "base")


def endpoints(row: dict, probes: pd.DataFrame) -> tuple[float | None, float | None]:
    """(proven infeasible lower, proven feasible upper) of a frontier row, each checked against its probes."""
    up = row.get("required_uplift_usd_per_mwh")
    lo = row.get("uplift_below_usd_per_mwh")
    up = None if up is None or pd.isna(up) else float(up)
    lo = None if lo is None or pd.isna(lo) else float(lo)
    if up is not None:
        assert probes.loc[probes.uplift.eq(up), "met"].eq(True).any()
    if lo is not None:
        assert probes.loc[probes.uplift.eq(lo), "met"].eq(False).any()
    return lo, up


def combine(bounds: list, scan_max: float = SCAN_MAX) -> dict:
    """Tightest bracket of one cell: largest proven infeasible lower end, smallest proven feasible upper end."""
    lows = [lo for lo, up in bounds if lo is not None]
    highs = [up for lo, up in bounds if up is not None]
    lo = max(lows) if lows else None
    up = min(highs) if highs else None
    assert lo is None or up is None or lo < up
    width = up - lo if up is not None and lo is not None else None
    proven = up == 0 or (up is None and lo == scan_max) or (width is not None and width <= 2)
    cls = "zero" if up == 0 else "above_scan_max" if up is None and lo == scan_max else "finite_bracket" if proven else "unresolved"
    return dict(required_uplift_usd_per_mwh=up, uplift_below_usd_per_mwh=lo,
                bracket_width_usd_per_mwh=width, bracket_proven=proven, threshold_precision_met=proven,
                upper_endpoint_proven_feasible=up is not None, lower_endpoint_proven_infeasible=lo is not None,
                classification=cls)


REFINE_25D = RUN / "refine_l3"


def load_refinements_25d(root: Path = REFINE_25D, run_ids=None) -> tuple[dict, list, dict]:
    """The 25d refinement overlay (refine_l3/<cell>, written by refine_l3/refine_cell.py): every finished cell (completed,
    stopped at an undecided probe or at its budget) whose model fingerprint at uplift 0 matched the original run and whose
    source probes were unchanged; its bounds are the refinement's proven (below, required). Cells still running are left
    out, so the overlay only ever tightens a bracket with finished evidence."""
    refinements, rows, hashes = {}, [], {}
    if not Path(root).is_dir():
        return refinements, rows, hashes
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / "run_meta.json").exists()):
        run_id = folder.name
        if run_ids is not None and run_id not in run_ids:
            continue
        meta = json.loads((folder / "run_meta.json").read_text())
        if meta["status"] == "running":
            continue
        bracket = json.loads((folder / "bracket.json").read_text())
        assert meta["fingerprint_matches_original"] and meta["source_unchanged"], run_id
        assert bracket["lower_bound_proven_infeasible"] and bracket["upper_bound_proven_feasible"], run_id
        bounds = (float(bracket["uplift_below_usd_per_mwh"]), float(bracket["required_uplift_usd_per_mwh"]))
        refinements[run_id] = dict(folder=folder, meta=meta, bracket=bracket, bounds=bounds)
        rows.append(dict(run_id=run_id, evidence_path=rel(folder), **bracket))
        hashes.update({str(f): file_hash(f) for f in folder.iterdir() if f.is_file()})
    return refinements, rows, hashes

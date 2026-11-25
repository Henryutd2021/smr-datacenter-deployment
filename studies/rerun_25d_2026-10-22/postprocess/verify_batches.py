"""Verify a completed batch layout against the official grid: every case present, finished and traceable; no solve.

Checks on the 25d views (make_views.py):
  - each batch: status done, execution identity unchanged and its digest valid (or its documented published edit,
    code_check.identity_ok), plan hash, expected run count, every planned run summarized and its run directory present,
    error counts; for a view also its source stages (status, identity, plan and scenario hashes, workers) and that its
    rows and run links are the stage's own;
  - code identity: the commits and clean state the batches recorded; stages that started and ended at different commits
    with an unchanged execution identity show those commits hold the same code. The current tree is accepted as the
    batch code when the fingerprint evidence of code_check.py accepts it; the execution identities themselves cannot be
    recomputed from the published tree and are checked for integrity only;
  - the 336 official runs of config/commercialization/scenarios.yaml (21 experiments) mapped to the saved runs, with
    overrides, resolved config, frontier spec and lens equal to the official definition. l3_min_support cells are
    matched by cost cell and sunset year; their uplift is derived (proven L3 frontier upper end + 5) and only that,
    and the per-run solver.l3_workers fan-out, may differ;
  - the 30 supplementary runs (fixed_manufacturing 24, floor_sensitivity 6) and the 22 new runs (new_fixed 20,
    new_l3 2), reported separately, each against the scenario file of its stage;
  - derived prices: fixed-price uplifts against the B1/B2 P0 platform thresholds of the main batch, L3 uplifts
    against the L3 frontier of their cell, and the driver's derived_prices.json when present;
  - L3 frontiers: classification of each cell and an explicit list of unresolved L3 frontiers.
Problems are listed in the record (passed false, exit status 1) instead of stopping at the first one.

Usage: python verify_batches.py [--base LAYOUT] [--out DIR]   (writes DIR/final_verification.json)
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # the imports below must not write __pycache__ into src/ (the running batch hashes it)

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_check  # noqa: E402
from layout import ANALYSIS, EXPECTED_RUNS, MIN_SUPPORT_CASES, ROOT, VIEW_SOURCES, VIEWS, at  # noqa: E402

from smr_dc_learning.commercialization import ROOT as CODE_ROOT  # noqa: E402
from smr_dc_learning.commercialization import experiments  # noqa: E402
from smr_dc_learning.commercialization.provenance import file_hash  # noqa: E402

SCENARIOS = ROOT / "config/commercialization/scenarios.yaml"
FLOOR = Path(__file__).resolve().parents[1] / "structural_sensitivity_2026-10-06.yaml"   # the two absolute-floor grids
OFFICIAL = ["main", "anchors", "l3_frontiers", *(f"min_support_{case}" for case in MIN_SUPPORT_CASES)]
DRIVER_CELL = {"s2040": "low20_s2040"}   # view case name -> run_all.L3_CELLS name
SUPPLEMENTARY = ["fixed_manufacturing", "floor_sensitivity"]
NEW = ["new_fixed", "new_l3"]
DESIGN = dict(official_experiments=21, official_runs=336, supplementary_runs=30, new_runs=22)
# Official fields a run may legitimately differ in: the derived L3 uplift and the per-run L3 process fan-out.
L3_DERIVED = {"wtp.uplift_usd_per_mwh"}
L3_FANOUT = {"solver.l3_workers"}
L3_MARGIN = 5.0          # run_all.stage3_experiments: uplift = L3 frontier upper end + 5
NEW_FIXED_OFFSETS = dict(near=20.0, curve=(10.0, 30.0, 40.0, 50.0), b2_curve=(75.0, 100.0), cap=150.0)


def read_rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def boolean(value):
    return True if value in (True, "True", "true") else False if value in (False, "False", "false") else None


def flat(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(flat(value, dotted))
        else:
            out[dotted] = value
    return out


def differing(a, b):
    """Dotted keys at which two (JSON round-tripped) trees differ."""
    fa, fb = flat(json.loads(json.dumps(a))), flat(json.loads(json.dumps(b)))
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


def identity_digest(identity):
    """Digest of an execution_identity.json, checked: a stage identity hashes its own content (or is the documented
    published edit of such a record, code_check.identity_ok); a two-stage view identity (make_views.py) hashes its
    stages' identities, each checked in turn. None when a digest does not match."""
    if set(identity) - {"sha256"} == {"stages"}:
        if any(identity_digest(stage) is None for stage in identity["stages"].values()):
            return None
        ok = hashlib.sha256(json.dumps(identity["stages"], sort_keys=True, default=str).encode()).hexdigest() == identity["sha256"]
    else:
        ok = code_check.identity_ok(identity)
    return identity["sha256"] if ok else None


class Checker:
    def __init__(self):
        self.problems, self.hashes, self._stage_rows = [], {}, {}

    def need(self, condition, message):
        if not condition:
            self.problems.append(message)
        return bool(condition)

    def track(self, path):
        self.hashes[str(path)] = file_hash(path)
        return path

    def stage_rows(self, folder):
        key = str(folder)
        if key not in self._stage_rows:
            self._stage_rows[key] = ({r["run_id"]: r for r in read_rows(self.track(folder / "plan.csv"))},
                                     {r["run_id"]: r for r in read_rows(self.track(folder / "summary.csv"))})
        return self._stage_rows[key]


@functools.cache
def expansions(path):
    """run_id -> run of every experiment in a scenario file (read-only; cached per file)."""
    spec = experiments.load_scenarios(path)
    return {run["run_id"]: run for name, s in spec.items() for run in experiments.expand(name, s)}


def check_batch(ck, base, name):
    """One batch directory: its record, meta, plan rows, summary rows by run id, run-dir map, source stages and identity
    digest; None when the batch is absent."""
    folder = base / name
    if not (folder / "experiments_meta.json").exists():
        return None
    meta = json.loads(ck.track(folder / "experiments_meta.json").read_text())
    identity = json.loads(ck.track(folder / "execution_identity.json").read_text())
    plan = read_rows(ck.track(folder / "plan.csv"))
    summary = {r["run_id"]: r for r in read_rows(ck.track(folder / "summary.csv"))}
    view = "view_of" in meta
    count = EXPECTED_RUNS[name]
    ck.need(meta.get("status") == "done", f"{name}: status {meta.get('status')}")
    ck.need(meta.get("execution_identity_unchanged") is True, f"{name}: execution identity changed")
    digest = identity_digest(identity)
    ck.need(digest is not None and digest == meta.get("execution_identity_sha256") == meta.get("execution_identity_end_sha256"),
            f"{name}: execution identity digest mismatch")
    ck.need(file_hash(folder / "plan.csv") == meta.get("plan_sha256"), f"{name}: plan hash mismatch")
    ck.need(len(plan) == meta.get("n_runs") == count, f"{name}: {len(plan)} planned runs, expected {count}")
    ck.need(len({r["run_id"] for r in plan}) == len(plan) and len(summary) == meta.get("n_done"), f"{name}: duplicate or uncounted runs")
    missing = sorted({r["run_id"] for r in plan} - set(summary))
    ck.need(not missing, f"{name}: {len(missing)} planned runs without a summary row: {missing[:10]}")
    stage_identities = identity["stages"] if set(identity) - {"sha256"} == {"stages"} else None
    stages, rundirs = {}, {}
    if view:
        exp_stage = {e: s for s, exps in VIEW_SOURCES[name] for e in exps}
        for sname, rec in meta["source_stages"].items():
            sfolder = at(rec["path"])
            smeta = json.loads(ck.track(sfolder / "experiments_meta.json").read_text())
            sident = json.loads(ck.track(sfolder / "execution_identity.json").read_text())
            sdigest = identity_digest(sident)
            ck.need(smeta.get("status") == "done" and smeta.get("execution_identity_unchanged") is True,
                    f"{name}: stage {sname} status {smeta.get('status')}")
            ck.need(sdigest is not None and sdigest == smeta.get("execution_identity_sha256")
                    == smeta.get("execution_identity_end_sha256") == rec["execution_identity_sha256"],
                    f"{name}: stage {sname} identity mismatch")
            ck.need(file_hash(sfolder / "plan.csv") == smeta.get("plan_sha256") == rec["plan_sha256"], f"{name}: stage {sname} plan hash")
            ck.need(code_check.same_file(at(smeta["scenarios_path"]), smeta.get("scenarios_sha256")), f"{name}: stage {sname} scenarios hash")
            ck.need((smeta.get("n_error") or 0) == 0 and (smeta.get("n_worker_died") or 0) == 0,
                    f"{name}: stage {sname} n_error={smeta.get('n_error')} n_worker_died={smeta.get('n_worker_died')}")
            stages[sname] = dict(path=str(sfolder), execution_identity_sha256=sdigest, scenarios_path=smeta["scenarios_path"],
                                 scenarios_sha256=smeta.get("scenarios_sha256"), wall_s=smeta.get("wall_s"),
                                 workers=smeta.get("workers"), solves_per_worker=smeta.get("solves_per_worker"),
                                 threads_per_worker=smeta.get("threads_per_worker"), n_runs=smeta.get("n_runs"),
                                 n_error=smeta.get("n_error"), n_worker_died=smeta.get("n_worker_died"),
                                 git_commit=smeta.get("git_commit"), git_dirty=smeta.get("git_dirty"),
                                 git_dirty_paths=smeta.get("git_dirty_paths"))
        if stage_identities is None and len(stages) == 1:
            ck.need(next(iter(stages.values()))["execution_identity_sha256"] == digest, f"{name}: view identity is not its stage's")
        for row in plan:
            sname = exp_stage[row["experiment"]]
            sid = row.get("source_run_id") or row["run_id"]
            splan, ssum = ck.stage_rows(Path(stages[sname]["path"]))
            keys = [k for k in row if k not in ("run_id", "source_run_id")]
            ck.need(sid in splan and all(splan[sid][k] == row[k] for k in keys), f"{name}: {row['run_id']} plan row differs from {sname}/{sid}")
            if row["run_id"] in summary:
                srow = summary[row["run_id"]]
                ck.need(sid in ssum and all(ssum[sid].get(k, "") == v for k, v in srow.items() if k not in ("run_id", "source_run_id")),
                        f"{name}: {row['run_id']} summary row differs from {sname}/{sid}")
            link = folder / row["run_id"]
            ck.need(link.exists() and link.resolve() == (Path(stages[sname]["path"]) / sid).resolve(),
                    f"{name}: {row['run_id']} does not link to {sname}/{sid}")
            rundirs[row["run_id"]] = dict(stage=sname, stage_run_id=sid, run_dir=str(link.resolve()),
                                          execution_identity_sha256=stages[sname]["execution_identity_sha256"])
    else:
        ck.need(code_check.same_file(at(meta["scenarios_path"]), meta.get("scenarios_sha256")), f"{name}: scenarios hash")
        ck.need((meta.get("n_error") or 0) == 0 and (meta.get("n_worker_died") or 0) == 0,
                f"{name}: n_error={meta.get('n_error')} n_worker_died={meta.get('n_worker_died')}")
        for row in plan:
            rundirs[row["run_id"]] = dict(stage=None, stage_run_id=row["run_id"], run_dir=str((folder / row["run_id"]).resolve()),
                                          execution_identity_sha256=digest)
    absent = []
    for row in plan:
        rdir = folder / row["run_id"]
        evidence = rdir / ("probes.csv" if row["frontier"] else "summary.json")
        if row["run_id"] in summary and summary[row["run_id"]].get("status") != "error" and not evidence.exists():
            absent.append(row["run_id"])
    ck.need(not absent, f"{name}: {len(absent)} finished runs without saved evidence: {absent[:10]}")
    errors = [dict(run_id=r["run_id"], error=r.get("error") or None) for r in summary.values() if r.get("status") == "error"]
    first = next(iter(stages.values()), {})
    record = dict(
        name=name,
        count=count,
        status=meta.get("status"),
        view=view,
        n_planned=len(plan),
        completed_cases=len(set(summary) & {r["run_id"] for r in plan}),
        n_error=len(errors),
        errors=errors,
        wall_s=meta.get("wall_s", first.get("wall_s")),
        execution_identity_sha256=digest,
        workers=meta.get("workers", first.get("workers")),
        solves_per_worker=meta.get("solves_per_worker", first.get("solves_per_worker")),
        threads_per_solve=meta.get("threads_per_worker", first.get("threads_per_worker")),
        scenarios_path=meta.get("scenarios_path"),
        source_stages=stages or None,
        renamed_runs=meta.get("renamed_runs"),
        status_counts=dict(Counter(r.get("status") for r in summary.values())),
    )
    if plan and "bracket_proven" in next(iter(summary.values()), {}):
        record["bracket_proven_counts"] = dict(Counter(str(boolean(r.get("bracket_proven"))) for r in summary.values()))
    return dict(record=record, meta=meta, plan=plan, summary=summary, rundirs=rundirs, stages=stages, digest=digest)


def stage_definitions(ck, batch):
    """run_id -> run of the scenario file each row was planned from (its stage's for a view)."""
    out = {}
    for path in {s["scenarios_path"] for s in batch["stages"].values()} or {batch["meta"]["scenarios_path"]}:
        out.update(expansions(at(path)))
    return out


def l3_cell_threshold(l3_batch, cell):
    """The l3 frontier row of an L3 cell (cost tier, learning and sunset year, matched as run_all.threshold does)."""
    if l3_batch is None:
        return None
    cost, sunset = cell["overrides"]["cost"], cell["overrides"]["public_support"]["sunset_year"]
    for row in l3_batch["plan"]:
        o = json.loads(row["overrides"])
        if (row["experiment"] == "frontier_l3" and o["cost"]["tier"] == cost["tier"] and o["cost"]["learning"] == cost["learning"]
                and o["public_support"]["sunset_year"] == sunset):
            s = l3_batch["summary"].get(row["run_id"], {})
            return dict(run_id=row["run_id"], required=number(s.get("required_uplift_usd_per_mwh")),
                        below=number(s.get("uplift_below_usd_per_mwh")), proven=boolean(s.get("bracket_proven")))
    return None


def l3_class(row, s):
    hi = float(json.loads(row["frontier"]).get("hi", 150.0))
    req, below, proven = number(s.get("required_uplift_usd_per_mwh")), number(s.get("uplift_below_usd_per_mwh")), boolean(s.get("bracket_proven"))
    if proven and req == 0:
        return "at_zero"
    if proven and req is not None:
        return "finite_bracket"
    if proven and below == hi:
        return "above_scan_max"
    return "unresolved"


def close(a, b):
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


def uplift(row):
    return json.loads(row["resolved_config"])["wtp"]["uplift_usd_per_mwh"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=VIEWS, help="batch layout (default: the 25d views)")
    ap.add_argument("--out", type=Path, default=ANALYSIS, help="output folder (default: the 25d analysis root, read by build_evidence.py)")
    args = ap.parse_args()
    base = args.base.resolve()
    ck = Checker()
    assert CODE_ROOT.resolve() == ROOT, f"smr_dc_learning imported from {CODE_ROOT}, not the live repo {ROOT}"

    # Code identity of the batches: one commit and dirty state, or one frozen snapshot.
    metas = {}
    for name in OFFICIAL + SUPPLEMENTARY + NEW:
        path = base / name / "experiments_meta.json"
        if path.exists():
            meta = json.loads(path.read_text())
            metas[name] = meta
            for s in (meta.get("source_stages") or {}).values():
                metas[f"{name}:{at(s['path']).name}"] = json.loads((at(s["path"]) / "experiments_meta.json").read_text())
    if not metas:
        raise SystemExit(f"WAIT: no batch under {base}; build the views first (make_views.py)")
    commits = {(m.get("git_commit"), m.get("git_dirty"), m.get("code_snapshot"), m.get("snapshot_identity_sha256")) for m in metas.values()}
    # a commit touching no hashed file (a commit made between stages that left the code unchanged) is accepted when
    # every stage hashed the same code files
    stage_files = {json.dumps(json.loads((at(s["path"]) / "execution_identity.json").read_text())["files"], sort_keys=True)
                   for m in metas.values() if "view_of" in m for s in (m.get("source_stages") or {}).values()}
    same_code = len({c[1:] for c in commits}) == 1 and len(stage_files) == 1
    ck.need(len(commits) == 1 or same_code, f"batches ran from different code: {sorted(map(str, commits))}")
    git_commits = sorted({c[0] for c in commits if c[0]})
    # report the earliest commit: the one every other recorded commit follows, where a stage that started at one commit
    # and ended at another with an unchanged execution identity orders the two
    later = {}
    for m in metas.values():
        if m.get("git_commit") and m.get("git_commit_end") and m.get("execution_identity_unchanged") is True:
            later.setdefault(m["git_commit"], set()).add(m["git_commit_end"])

    def follows(c, o, seen=()):
        return c == o or any(n not in seen and follows(n, o, (*seen, c)) for n in later.get(c, ()))

    earliest = next((c for c in git_commits if all(follows(c, o) for o in git_commits)), None)
    commit, dirty, snapshot, snapshot_sha = next((c for c in commits if c[0] == earliest), next(iter(commits))) if commits \
        else (None, None, None, None)
    is_view_layout = any("view_of" in m for m in metas.values())
    # the current tree stands for the batch code when every batch ran from a clean commit and the fingerprint evidence
    # accepts it; the stage identities cannot be recomputed from the published tree
    evidence = {k: v for k, v in code_check.acceptance().items() if k != "replaced_inputs"}
    live_code = snapshot is None and dirty is False and bool(git_commits) and evidence["accepted"]
    if is_view_layout:
        ck.need(live_code, f"the current code is not accepted as the batch code {commit} (dirty {dirty}): {evidence}; the "
                           "official definitions cannot be checked against it")

    batches = {}
    for name in OFFICIAL + SUPPLEMENTARY + NEW:
        result = check_batch(ck, base, name)
        if result is None:
            ck.need(name in NEW and not is_view_layout, f"{name}: batch missing")
        else:
            batches[name] = result

    # Official runs.
    official = experiments.load_scenarios(SCENARIOS)
    bases = yaml.safe_load(SCENARIOS.read_text())["bases"]
    expected = {run["run_id"]: run for name, spec in official.items() for run in experiments.expand(name, spec)}
    assert len(official) == DESIGN["official_experiments"] and len(expected) == DESIGN["official_runs"]
    min_cells = {case: expected[f"l3_min_support-{i:04d}"] for i, case in enumerate(MIN_SUPPORT_CASES)}
    assert all(run["experiment"] == "l3_min_support" for run in min_cells.values())
    seen, config_differences, min_support = {}, Counter(), {}
    for name in OFFICIAL:
        batch = batches.get(name)
        if batch is None:
            continue
        own = stage_definitions(ck, batch)
        for row in batch["plan"]:
            sid = batch["rundirs"][row["run_id"]]["stage_run_id"]
            actual_overrides = json.loads(row["overrides"])
            ck.need(sid in own and json.loads(json.dumps(own[sid]["overrides"])) == actual_overrides,
                    f"{name}: {row['run_id']} overrides differ from its scenario file")
            allowed = set()
            if name.startswith("min_support_"):
                case = name.removeprefix("min_support_")
                o = actual_overrides
                match = [c for c, run in min_cells.items() if run["overrides"]["cost"] == o["cost"]
                         and run["overrides"]["public_support"] == o["public_support"]]
                official_id = min_cells[match[0]]["run_id"] if len(match) == 1 else None
                ck.need(official_id == min_cells[case]["run_id"], f"{name}: cell matches {match}, not {case}")
                ck.need(row.get("source_run_id") in (None, "", official_id),
                        f"{name}: stage run {row.get('source_run_id')} is not the official {official_id} (an L3 cell was skipped?)")
                allowed = L3_DERIVED | L3_FANOUT
                min_support[case] = dict(official_id=official_id, saved_run_id=row["run_id"], stage_run_id=sid,
                                         official_uplift=min_cells[case]["overrides"]["wtp"]["uplift_usd_per_mwh"],
                                         uplift_used=uplift(row))
            else:
                official_id = row["run_id"]
            if not ck.need(official_id in expected and official_id not in seen, f"{name}: {row['run_id']} -> {official_id} not official or repeated"):
                continue
            run = expected[official_id]
            extra = [k for k in differing(run["overrides"], actual_overrides) if k not in allowed]
            ck.need(not extra, f"{official_id}: overrides differ from the official definition at {extra}")
            resolved = [k for k in differing(experiments.run_config(run), json.loads(row["resolved_config"])) if k not in allowed]
            if live_code:
                resolved = code_check.strip_noop_keys(resolved)
            config_differences.update(resolved)
            if live_code:
                ck.need(not resolved, f"{official_id}: resolved config differs from the official definition at {resolved}")
            frontier = json.loads(row["frontier"]) if row["frontier"] else None
            ck.need(frontier == run.get("frontier") and row["lens"] == run["lens"], f"{official_id}: frontier spec or lens differs")
            seen[official_id] = dict(batch=name, saved_run_id=row["run_id"], **batch["rundirs"][row["run_id"]],
                                     finished=row["run_id"] in batch["summary"]
                                     and batch["summary"][row["run_id"]].get("status") != "error")
    missing = sorted(set(expected) - set(seen))
    ck.need(not missing, f"{len(missing)} official runs not found: {missing[:20]}")

    # Supplementary and new runs against the scenario file of their stage.
    def mapping(names):
        out = {}
        for name in names:
            batch = batches.get(name)
            if batch is None:
                continue
            own = stage_definitions(ck, batch)
            for row in batch["plan"]:
                sid = batch["rundirs"][row["run_id"]]["stage_run_id"]
                ck.need(sid in own and json.loads(json.dumps(own[sid]["overrides"])) == json.loads(row["overrides"]),
                        f"{name}: {row['run_id']} overrides differ from its scenario file")
                ck.need(row["run_id"] not in out, f"{name}: {row['run_id']} repeated")
                out[row["run_id"]] = dict(batch=name, saved_run_id=row["run_id"], **batch["rundirs"][row["run_id"]],
                                          finished=row["run_id"] in batch["summary"]
                                          and batch["summary"][row["run_id"]].get("status") != "error")
        return out

    supplementary = mapping(SUPPLEMENTARY)
    new = mapping(NEW)
    if "floor_sensitivity" in batches:
        floor = expansions(FLOOR)
        for row in batches["floor_sensitivity"]["plan"]:
            ck.need(row["run_id"] in floor and json.loads(json.dumps(floor[row["run_id"]]["overrides"])) == json.loads(row["overrides"]),
                    f"floor_sensitivity: {row['run_id']} differs from {FLOOR.name}")

    # Derived prices: P0 platform thresholds T1/T2 (main) and L3 frontier upper ends (l3_frontiers).
    derived = dict(platform_deploy_P0={}, fixed=[], l3=[], driver=None)
    main_batch = batches.get("main")
    thresholds = {}
    for fam in ("B1", "B2"):
        row = next((r for r in (main_batch or {}).get("plan", []) if r["experiment"] == "frontier_platform_deploy" and r["lens"] == "platform"
                    and json.loads(r["overrides"])["cost"] == bases[fam] and json.loads(r["overrides"])["policy"]["case"] == "P0_48e"), None)
        s = main_batch["summary"].get(row["run_id"], {}) if row else {}
        thresholds[fam] = number(s.get("required_uplift_usd_per_mwh"))
        derived["platform_deploy_P0"][fam] = dict(run_id=row and row["run_id"], required=thresholds[fam],
                                                  proven=boolean(s.get("bracket_proven")))
    t1, t2 = thresholds["B1"], thresholds["B2"]
    for name in ("fixed_manufacturing", "new_fixed"):
        for row in batches.get(name, {}).get("plan", []):
            exp, o = row["experiment"], json.loads(row["overrides"])
            fam = "B2" if exp.startswith("fixed_b2") or exp == "new_f_delta_curve_b2" else "B1"
            t = thresholds[fam]
            if exp.startswith("fixed_"):
                allowed = [NEW_FIXED_OFFSETS["cap"]] if exp.endswith("delta150") else [None if t is None else t + NEW_FIXED_OFFSETS["near"]]
            elif exp == "new_f_delta_curve_b1":
                allowed = [] if t1 is None else [t1 + d for d in NEW_FIXED_OFFSETS["curve"] if t1 + d < NEW_FIXED_OFFSETS["cap"]]
            elif exp == "new_f_delta_curve_b2":
                allowed = list(NEW_FIXED_OFFSETS["b2_curve"])
            else:
                allowed = [None if t1 is None else t1 + NEW_FIXED_OFFSETS["near"], NEW_FIXED_OFFSETS["cap"]]
            ok = any(close(uplift(row), a) for a in allowed)
            ck.need(ok, f"{name}: {row['run_id']} uplift {uplift(row)} not in {allowed}")
            derived["fixed"].append(dict(batch=name, run_id=row["run_id"], family=fam, uplift=uplift(row), allowed=allowed, matches=ok))
    l3_batch = batches.get("l3_frontiers")
    for case, cell in min_cells.items():
        th = l3_cell_threshold(l3_batch, cell)
        rec = min_support.get(case, {})
        want = None if th is None or th["required"] is None else th["required"] + L3_MARGIN
        used = rec.get("uplift_used")
        item = dict(case=case, kind="l3_min_support", l3_frontier=th, uplift_rule=want, uplift_used=used,
                    official_uplift=rec.get("official_uplift"), run_present=bool(rec),
                    matches_rule=close(used, want))
        if is_view_layout:
            ck.need(item["matches_rule"] or (want is None and not rec), f"min_support_{case}: uplift {used}, rule gives {want}")
        derived["l3"].append(item)
    for row in batches.get("new_l3", {}).get("plan", []):
        o = json.loads(row["overrides"])
        case = next((c for c, run in min_cells.items() if run["overrides"]["cost"] == o["cost"]
                     and run["overrides"]["public_support"] == o["public_support"]), None)
        th = l3_cell_threshold(l3_batch, min_cells[case]) if case else None
        want = None if th is None or th["required"] is None else th["required"] + L3_MARGIN
        ok = close(uplift(row), want)
        years = json.loads(row["resolved_config"]).get("criterion", {}).get("consecutive_years")
        ck.need(ok and years == 10, f"new_l3: {row['run_id']} uplift {uplift(row)} (rule {want}), consecutive_years {years}")
        derived["l3"].append(dict(case=case, kind="new_l3", run_id=row["run_id"], l3_frontier=th, uplift_rule=want,
                                  uplift_used=uplift(row), consecutive_years=years, matches_rule=ok))
    driver_path = base.parent / "derived_prices.json"
    if is_view_layout and driver_path.exists():
        driver = json.loads(ck.track(driver_path).read_text())
        derived["driver"] = driver
        p0 = driver.get("platform_deploy_P0", {})
        ck.need(close(p0.get("B1"), t1) and close(p0.get("B2"), t2), f"derived_prices.json P0 thresholds {p0} differ from main {t1}, {t2}")
        for item in derived["l3"]:
            if item["kind"] == "l3_min_support":
                # the driver names cells as run_all.L3_CELLS (s2040 is low20_s2040 there)
                rec = driver.get("l3_frontier", {}).get(DRIVER_CELL.get(item["case"], item["case"]), {})
                ck.need(close(rec.get("uplift_used"), item["uplift_rule"]) or rec.get("uplift_used") is item["uplift_rule"] is None,
                        f"derived_prices.json {item['case']} uplift {rec.get('uplift_used')}, rule {item['uplift_rule']}")

    # L3 frontiers: classification and every unresolved L3 frontier, wherever it ran.
    l3_counts, l3_unresolved = Counter(), []
    for name, batch in batches.items():
        for row in batch["plan"]:
            if not row["frontier"] or json.loads(row["frontier"]).get("target") != "l3":
                continue
            s = batch["summary"].get(row["run_id"], {})
            cls = l3_class(row, s) if s else "not_finished"
            if name == "l3_frontiers":
                l3_counts[cls] += 1
            if cls in ("unresolved", "not_finished"):
                o = json.loads(row["overrides"])
                l3_unresolved.append(dict(batch=name, run_id=row["run_id"], cost=o.get("cost"),
                                          sunset_year=o.get("public_support", {}).get("sunset_year"), state=cls,
                                          required_uplift=number(s.get("required_uplift_usd_per_mwh")),
                                          uplift_below=number(s.get("uplift_below_usd_per_mwh")),
                                          undecided_at=number(s.get("undecided_at")), n_undecided=number(s.get("n_undecided"))))

    stage_ids = {}
    for batch in batches.values():
        for sname, s in batch["stages"].items():
            stage_ids[sname] = s["execution_identity_sha256"]
    if snapshot is None:
        composite = dict(git_commit=commit, git_dirty=dirty, stages=dict(sorted(stage_ids.items())))
        snapshot_sha = hashlib.sha256(json.dumps(composite, sort_keys=True).encode()).hexdigest()
    finished = [m for m in list(seen.values()) + list(supplementary.values()) if m["finished"]]
    errors = [dict(batch=b["record"]["name"], **e) for b in batches.values() for e in b["record"]["errors"]]
    official_records = [batches[n]["record"] for n in OFFICIAL + SUPPLEMENTARY if n in batches]
    record = dict(
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        passed=not ck.problems,
        problems=ck.problems,
        layout=str(base),
        frozen_snapshot=dict(
            git_commit=commit, git_commits_recorded=git_commits, git_dirty=dirty,
            git_dirty_paths=next((m.get("git_dirty_paths") for m in metas.values() if m.get("git_dirty_paths") is not None), None),
            code_snapshot=snapshot,
            snapshot_identity_sha256=snapshot_sha,
            snapshot_identity_definition=(
                "the frozen snapshot's own identity" if snapshot else
                "sha256 of JSON {git_commit, git_dirty, stages: {stage: execution identity sha256}} (sorted keys)"),
            stage_execution_identity_sha256=stage_ids or None,
            live_code_evidence=evidence,
            live_repo_matches_batch_code=live_code,
            identities_recomputed_from_live_repo=False,
        ),
        official_experiments=len(official),
        official_cases=len(seen),
        supplemental_cases=len(supplementary),
        completed_optimization_cases=len(finished),
        n_errors=len(errors),
        errors=errors,
        l3_classification_counts=dict(l3_counts),
        l3_unresolved=l3_unresolved,
        l3_min_support_cells=min_support,
        derived_prices=derived,
        source_scenarios=str(SCENARIOS),
        source_scenarios_sha256=file_hash(SCENARIOS),
        resolved_config_differences_from_live_definitions=dict(config_differences),
        official_case_mapping=seen,
        supplemental_case_mapping=supplementary,
        new_cases=dict(
            expected=sum(EXPECTED_RUNS[n] for n in NEW) if is_view_layout else 0,
            present=len(new),
            finished=sum(m["finished"] for m in new.values()),
            n_error=sum(batches[n]["record"]["n_error"] for n in NEW if n in batches),
            batches=[batches[n]["record"] for n in NEW if n in batches],
            mapping=new,
            note="new cases of the 25d rerun; not official or supplementary cases" if is_view_layout else "not in this layout",
        ),
        batches=official_records,
        sources_sha256=ck.hashes,
        script_sha256=file_hash(Path(__file__)),
        interpretation=(
            "Completion means each planned case has a summary row, saved evidence and an unchanged execution identity "
            "traceable to one code commit. It does not imply every frontier met requested precision or every saved plan "
            "was proved globally optimal; unresolved L3 frontiers are listed in l3_unresolved. New 25d cases are reported "
            "under new_cases and are not counted as official or supplementary."
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "final_verification.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False, default=str) + "\n")
    print(json.dumps(dict(passed=record["passed"], n_problems=len(ck.problems), problems=ck.problems[:20],
                          official_cases=len(seen), supplemental_cases=len(supplementary),
                          completed_optimization_cases=len(finished), n_errors=len(errors),
                          batch_counts={n: b["record"]["n_planned"] for n, b in batches.items()},
                          new_cases={k: record["new_cases"][k] for k in ("expected", "present", "finished", "n_error")},
                          l3_classification_counts=record["l3_classification_counts"],
                          n_l3_unresolved=len(l3_unresolved), live_repo_matches_batch_code=live_code,
                          resolved_config_differences=dict(config_differences), output=str(path)), indent=1, default=str))
    sys.exit(0 if record["passed"] else 1)


if __name__ == "__main__":
    main()

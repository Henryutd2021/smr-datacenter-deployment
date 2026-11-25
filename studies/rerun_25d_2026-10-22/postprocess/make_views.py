"""Build per-batch views of the 25d stages (no solves, no edits to the stage directories).

Each view directory holds plan.csv, summary.csv and summary.partial.jsonl filtered to its experiments (rows unchanged,
except that a minimum-support view renames its one run to l3_min_support-0000, one run per case),
symlinks to the run directories, a copy of the source stage's execution_identity.json (two-stage views keep both) and
an experiments_meta.json whose status is done only when every source stage finished done with an unchanged execution
identity and the view has its expected run count. Stages still running or missing are reported and their views skipped.

Usage: python make_views.py [--base RUN_DIR]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_check  # noqa: E402
from layout import EXPECTED_RUNS, MIN_SUPPORT_CELLS, RUN, VIEW_SOURCES, rel  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage_state(stage: Path) -> dict:
    meta_path = stage / "experiments_meta.json"
    if not meta_path.exists():
        return dict(ready=False, reason="missing")
    meta = json.loads(meta_path.read_text())
    ok = (meta.get("status") == "done" and meta.get("execution_identity_unchanged") is True
          and meta.get("execution_identity_end_sha256") == meta.get("execution_identity_sha256")
          and sha((stage / "plan.csv").read_bytes()) == meta.get("plan_sha256"))
    identity = json.loads((stage / "execution_identity.json").read_text())
    # the record hashes to its digest, or is its documented published edit (code_check.identity_ok)
    ok = ok and code_check.identity_ok(identity) and identity["sha256"] == meta["execution_identity_sha256"]
    return dict(ready=ok, reason="" if ok else f"status={meta.get('status')}", meta=meta)


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def csv_text(columns: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def build_view(name: str, run: Path, out: Path, states: dict) -> dict:
    sources = VIEW_SOURCES[name]
    blocked = [s for s, _ in sources if not states[s]["ready"]]
    if blocked:
        return dict(view=name, built=False, waiting_for=blocked)
    rename = {}
    if name.removeprefix("min_support_") in MIN_SUPPORT_CELLS:   # the stage3 cell with this case's tier, rate and sunset year
        tier, rate, sunset = MIN_SUPPORT_CELLS[name.removeprefix("min_support_")]
        _, rows = read_rows(run / "stage3_l3" / "plan.csv")
        hits = [r["run_id"] for r in rows if r["experiment"] == "l3_min_support"
                and (o := json.loads(r["overrides"]))["cost"]["tier"] == tier
                and o["cost"]["learning"].get("system_lr", {}).get("learning_rate") == rate
                and o["public_support"]["sunset_year"] == sunset]
        if len(hits) != 1:
            return dict(view=name, built=False, missing=f"{len(hits)} stage3 cells match {tier}/{rate}/{sunset}")
        rename = {hits[0]: "l3_min_support-0000"}
    view = out / name
    view.mkdir(parents=True, exist_ok=True)
    plan_cols, sum_cols, plan, summ, partial, identities, links = None, [], [], [], [], {}, {}
    for stage, experiments in sources:
        sdir = run / stage
        keep = set(experiments)
        cols, rows = read_rows(sdir / "plan.csv")
        plan_cols = plan_cols or cols
        chosen = [r for r in rows if r["experiment"] in keep and (not rename or r["run_id"] in rename)]
        scols, srows = read_rows(sdir / "summary.csv")
        sum_cols += [c for c in scols if c not in sum_cols]
        ids = {r["run_id"] for r in chosen}
        prow = [json.loads(line) for line in (sdir / "summary.partial.jsonl").read_text().splitlines() if line.strip()]
        for r in chosen:
            links[rename.get(r["run_id"], r["run_id"])] = sdir / r["run_id"]
        for rows_, src in ((plan, chosen), (summ, [r for r in srows if r["run_id"] in ids]), (partial, [r for r in prow if r["run_id"] in ids])):
            for r in src:
                r = dict(r)
                if r["run_id"] in rename:
                    r["source_run_id"] = r["run_id"]
                    r["run_id"] = rename[r["run_id"]]
                rows_.append(r)
        identities[stage] = json.loads((sdir / "execution_identity.json").read_text())
    if rename:
        plan_cols = plan_cols + ["source_run_id"]
        sum_cols = sum_cols + ["source_run_id"]
    plan_text = csv_text(plan_cols, plan)
    (view / "plan.csv").write_text(plan_text)
    (view / "summary.csv").write_text(csv_text(sum_cols, summ))
    (view / "summary.partial.jsonl").write_text("".join(json.dumps(r) + "\n" for r in partial))
    for run_id, target in links.items():
        link = view / run_id
        if link.is_symlink() or link.exists():
            link.unlink()
        if target.exists():
            link.symlink_to(target)
    if len(identities) == 1:
        identity = next(iter(identities.values()))
    else:
        identity = dict(stages=identities)
        identity["sha256"] = sha(json.dumps(identities, sort_keys=True, default=str).encode())
    (view / "execution_identity.json").write_text(json.dumps(identity, indent=1, default=str))
    expected = EXPECTED_RUNS[name]
    n_error = sum(1 for r in summ if r.get("status") == "error")
    stage_metas = {s: states[s]["meta"] for s, _ in sources}
    first = stage_metas[sources[0][0]]
    done = len(plan) == len(summ) == expected
    meta = dict(status="done" if done else "incomplete", view_of=name, experiments=[e for _, ex in sources for e in ex],
                n_runs=len(plan), n_done=len(summ), n_error=n_error, expected_runs=expected,
                plan_sha256=sha(plan_text.encode()), execution_identity_sha256=identity["sha256"],
                execution_identity_end_sha256=identity["sha256"], execution_identity_unchanged=True,
                git_commit=first.get("git_commit"), git_dirty=first.get("git_dirty"),
                source_stages={s: dict(path=rel(run / s), status=m.get("status"), n_runs=m.get("n_runs"), n_error=m.get("n_error"),
                                       execution_identity_sha256=m.get("execution_identity_sha256"), plan_sha256=m.get("plan_sha256"),
                                       workers=m.get("workers"), wall_s=m.get("wall_s"))
                               for s, m in stage_metas.items()},
                renamed_runs=rename or None,
                note="view built by make_views.py; the source stages' own experiments_meta.json files are the provenance record")
    (view / "experiments_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return dict(view=name, built=True, status=meta["status"], n_runs=len(plan), expected=expected, n_error=n_error)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=RUN)
    args = ap.parse_args()
    run = args.base
    stages = sorted({s for src in VIEW_SOURCES.values() for s, _ in src})
    states = {s: stage_state(run / s) for s in stages}
    for s, st in states.items():
        print(f"stage {s}: {'ready' if st['ready'] else 'not ready (' + st['reason'] + ')'}")
    report = [build_view(name, run, run / "views", states) for name in VIEW_SOURCES]
    for r in report:
        print(json.dumps(r))
    (run / "views").mkdir(exist_ok=True)
    (run / "views" / "views_report.json").write_text(json.dumps(dict(stages={s: {k: v for k, v in st.items() if k != "meta"}
                                                                            for s, st in states.items()}, views=report), indent=1))


if __name__ == "__main__":
    main()

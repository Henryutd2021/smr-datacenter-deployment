"""Check the stage-4 batches (run_stage4.py) on their own: each finished done with an unchanged execution identity, the
recorded plan, no errors, from a clean commit, with the current code accepted as the batch code (the fingerprint
evidence of code_check.py, which covers every stage-4 run), and the expected runs of scenarios_stage4.yaml. Stage 4 ran
from a later commit than stages 1-3, one that added two configuration keys at no-op defaults, so it is kept out of
verify_batches.py. Writes analysis/stage4_verification.json (passed false and exit 1 on a problem).

Usage: python stage4_check.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_check  # noqa: E402
from layout import ANALYSIS, ROOT, RUN  # noqa: E402

STAGES = {"stage4_fixed": 8, "stage4_l3": 5}


def main() -> None:
    problems, record = [], {}
    sys.path.insert(0, str(ROOT / "src"))
    from smr_dc_learning.commercialization import experiments
    expected = {r["run_id"]: r for n, s in experiments.load_scenarios(RUN / "scenarios_stage4.yaml").items()
                for r in experiments.expand(n, s)}
    for stage, n in STAGES.items():
        d = RUN / stage
        meta_path = d / "experiments_meta.json"
        if not meta_path.exists():
            problems.append(f"{stage}: missing")
            continue
        meta = json.loads(meta_path.read_text())
        plan = list(csv.DictReader(open(d / "plan.csv")))
        summ = list(csv.DictReader(open(d / "summary.csv"))) if (d / "summary.csv").exists() else []
        commit = meta.get("git_commit")
        ok = dict(done=meta.get("status") == "done", identity_unchanged=meta.get("execution_identity_unchanged") is True,
                  plan_sha=hashlib.sha256((d / "plan.csv").read_bytes()).hexdigest() == meta.get("plan_sha256"),
                  n_runs=len(plan) == len(summ) == n, no_errors=not any(r.get("status") == "error" for r in summ),
                  clean_commit=bool(commit) and meta.get("git_dirty") is False,
                  live_code_is_commit=bool(commit) and code_check.acceptance()["accepted"],
                  expected_runs=all(r["run_id"] in expected and r["experiment"] == expected[r["run_id"]]["experiment"] for r in plan))
        problems += [f"{stage}: {k}" for k, v in ok.items() if not v]
        record[stage] = dict(checks=ok, git_commit=commit, status=meta.get("status"), n_runs=len(plan), n_done=len(summ),
                             workers=meta.get("workers"), wall_s=meta.get("wall_s"))
    out = dict(passed=not problems, problems=problems, stages=record)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    (ANALYSIS / "stage4_verification.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, default=str))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()

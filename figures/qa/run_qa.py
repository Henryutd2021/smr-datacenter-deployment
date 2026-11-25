"""Audit exported figures: PDF checks (size, fonts, sizes, bold, text colour, text collisions), blank bands, axis
alignment and CVD sheets. Compact figures (tokens "compact.figures") must also keep interior blank bands within
compact.max_blank_mm and have no near-miss axis edges; for the others these two are only reported.

    python qa/run_qa.py                  # every PDF in out/main and out/ed
    python qa/run_qa.py fig2 ed3         # names starting with these prefixes
Writes qa/report.txt and qa/cvd/<name>.png; exits with status 1 if any check fails.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from figkit import qa  # noqa: E402

if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if not a.startswith("--")]
    pdfs = sorted((ROOT / "out/main").glob("*.pdf")) + sorted((ROOT / "out/ed").glob("*.pdf"))
    if want:
        pdfs = [p for p in pdfs if any(p.stem.startswith(w) for w in want)]
    pdfs = [p for p in pdfs if not p.stem.startswith("fig1")]  # Fig. 1 is a PowerPoint slide and is not audited here
    tokens = json.loads((ROOT / "tokens/tokens.json").read_text())
    max_blank = tokens.get("compact", {}).get("max_blank_mm", 3.0)
    MAX_OUTER = tokens.get("compact", {}).get("max_outer_mm", 0.6)
    res = []
    for p in pdfs:
        lay = p.parent.parent / "layout" / f"{p.stem}.json"
        layout = json.loads(lay.read_text()) if lay.exists() else dict(compact=False, axes=[])
        r = qa.audit_pdf(p, compact=layout["compact"])
        r["compact"] = layout["compact"]
        png = p.with_suffix(".png")
        if png.exists():
            r["blank_mm"] = qa.blank_bands(png)
        misses = qa.near_misses(layout["axes"])
        if png.exists():
            r["outer_mm"] = qa.outer_margins(png)
            if layout["compact"]:
                r["issues"] += [f"outer blank {k} {v} mm > {MAX_OUTER} mm" for k, v in zip(("left", "right", "top", "bottom"),
                                                                                         r["outer_mm"]) if v > MAX_OUTER]
        if layout["compact"]:
            r["issues"] += [f"blank band {b} mm {k} > {max_blank} mm" for b, k in zip(r.get("blank_mm", ()), ("across", "down"))
                            if b > max_blank]
            r["issues"] += misses
        res.append(r)
    (HERE / "cvd").mkdir(exist_ok=True)
    if "--no-cvd" not in sys.argv:
        for p in pdfs:
            png = p.with_suffix(".png")
            if png.exists():
                qa.cvd_sheet(png, HERE / "cvd" / png.name)
    lint = qa.lint_cells(ROOT / "cells")
    txt = qa.report(res)
    txt += "\ncells lint: " + ("OK" if not lint else f"{len(lint)} hard-coded mark sizes") + "".join(f"\n    - {x}" for x in lint)
    if not want:
        (HERE / "report.txt").write_text(txt + "\n")
    print(txt)
    sys.exit(1 if any(r["issues"] for r in res) or lint else 0)

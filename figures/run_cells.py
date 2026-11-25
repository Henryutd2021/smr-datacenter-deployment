"""Figure runner: execute the setup cell and then the named cells of cells/*.py (working directory: figures/).

    python run_cells.py fig3 fig4        # draw two figures
    python run_cells.py --all            # every cell, in file order
"""
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cells() -> list[tuple[str, str]]:
    out = []
    for f in sorted((HERE / "cells").glob("*.py")):
        for c in re.split(r"^# %% ", f.read_text(), flags=re.M)[1:]:
            name, body = c.split("\n", 1)
            out.append((name.strip(), body))
    return out


if __name__ == "__main__":
    import os
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    allc = cells()
    named = dict(allc)
    want = [n for n, _ in allc if n != "setup"] if "--all" in sys.argv else [a for a in sys.argv[1:] if not a.startswith("--")]
    g: dict = {"__name__": "__cells__"}
    exec(compile(named["setup"], "setup", "exec"), g)
    for n in want:
        t = time.time()
        g["K"].style.use_roles(n)                # role-based colours: no-op without FIG_ROLES
        exec(compile(named[n], n, "exec"), g)
        print(f"ok {n} ({time.time() - t:.1f} s)", flush=True)

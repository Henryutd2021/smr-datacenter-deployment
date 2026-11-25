"""Figure data for Fig. 3b (run after extract.py; read-only, like extract.py).

Fig3b_effective_learning_rate_compare  whole-plant learning rate (cost reduction from one further doubling of
                                       experience) for the reference component curve and for 10% system learning,
                                       both from the model's effective_learning_rates.csv (same algorithm)

Checks: the reference rows equal Fig3c_effective_learning_rate; both cases are reproduced to 0.05 percentage points
by an independent forward-doubling computation on the ED4 cost curves; the endpoints quoted in the figure are
13.0% -> 6.1% (system 10%) and 3.2% -> 1.6% (reference).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import extract as X
import figdata as F

OUT = X.OUT
CASES = {"L0_component_base": ("Component learning, reference", "Component, reference rates"),
         "L5_system_10pct": ("System learning 10%", "System learning 10%")}


def sd(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv")


def forward_doubling(curves: pd.DataFrame, rep: str, x: np.ndarray) -> np.ndarray:
    """1 - C(2x)/C(x) with log-log interpolation of the plotted cost curve."""
    q = curves[curves.representation == rep].sort_values("cum_gwe")
    f = lambda v: np.exp(np.interp(np.log(v), np.log(q.cum_gwe), np.log(q.plant_cost_usd_per_kw)))  # noqa: E731
    return 1 - f(2 * x) / f(x)


def fig3b_lr_compare():
    eff = F.learning()["eff"]
    cols = ["plant", "actual_cumulative_gwe", "forward_doubling_lr", "plant_cost_usd_per_kw"]
    parts = []
    for case, (label, _) in CASES.items():
        q = eff[eff.case == case][cols].sort_values("actual_cumulative_gwe").copy()
        q.insert(0, "learning", label)
        parts.append(q)
    df = pd.concat(parts, ignore_index=True)
    # the reference rows are the published Fig. 3 learning-rate track
    ref = df[df.learning == CASES["L0_component_base"][0]]
    pub = sd("Fig3c_effective_learning_rate").sort_values("actual_cumulative_gwe")
    assert np.allclose(ref.forward_doubling_lr.to_numpy(), pub.forward_doubling_lr.to_numpy(), atol=1e-6)
    # independent check on the ED4 cost curves
    curves = sd("ED4_learning_curves")
    for case, (label, rep) in CASES.items():
        q = df[df.learning == label]
        x = q.actual_cumulative_gwe.to_numpy()
        ok = x * 2 <= curves.cum_gwe.max()
        alt = forward_doubling(curves, rep, x[ok])
        assert np.abs(alt - q.forward_doubling_lr.to_numpy()[ok]).max() < 5e-4, (case, alt, q.forward_doubling_lr)
    ends = {}
    for label in df.learning.unique():
        q = df[df.learning == label]
        first = float(q.forward_doubling_lr.iloc[0])
        near = float(q.iloc[(q.actual_cumulative_gwe - 100).abs().argmin()].forward_doubling_lr)
        ends[label] = (round(first * 100, 1), round(near * 100, 1))
    assert ends["System learning 10%"] == (13.0, 6.1), ends
    assert ends["Component learning, reference"] == (3.2, 1.6), ends
    X.put("Fig3b_effective_learning_rate_compare", df)
    return {"fig3b_lr_ends_pct": ends}


if __name__ == "__main__":
    num = fig3b_lr_compare()
    (OUT.parent / "numbers_fig3.json").write_text(json.dumps(num, indent=1))
    print(num)

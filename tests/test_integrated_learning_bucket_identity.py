"""Turning learning off changes rates, never the physical capital allocation."""

import pytest

from smr_dc_learning.integrated.learning_state import apply_learning_case
from smr_dc_learning.learning.aggregate import ComponentSet, CostComponent


def components():
    def component(name, cost, rate, clock):
        return CostComponent(name, 21, "equipment", name, cost, 1 - rate, clock,
                             0., rate, 2 * rate, "test", 1.)
    return ComponentSet("ipwr77", 1, [component("factory", 100., .1, "factory"),
                                     component("labor", 30., .05, "site"),
                                     component("material", 10., 0., "none")])


@pytest.mark.parametrize("case,kwargs", [("none", {}), ("low", {}),
                                          ("base", {"factory_lr_multiplier": 0.})])
def test_zero_factory_learning_preserves_factory_capital_bucket(case, kwargs):
    original = components()
    changed = apply_learning_case(original, case, **kwargs)
    assert changed.factory_cost(1) == pytest.approx(100.)
    assert changed.factory_cost(16) == pytest.approx(100.)
    assert changed.onsite_cost(1) == pytest.approx(40.)
    assert changed.factory_share() == pytest.approx(100 / 140)
    assert changed.get("factory").bucket == "factory"
    assert original.get("factory").k == pytest.approx(.9)
    if case in ("none", "low"):
        assert changed.onsite_cost(16) == pytest.approx(40.)
    else:
        assert changed.onsite_cost(16) < 40.


def test_learning_can_resume_after_none_without_losing_factory_identity():
    original = components()
    stopped = apply_learning_case(original, "none")
    restarted = apply_learning_case(stopped, "high")
    assert restarted.get("factory").clock == "factory"
    assert restarted.factory_cost(2) == pytest.approx(80.)
    assert restarted.onsite_cost(2) == pytest.approx(37.)

"""The design package: variables, expressions, tiered constraints."""
from __future__ import annotations

import pytest

from ulzy3d.design import Measure, fixed, free, pinned


def test_expr_constraint_with_slack():
    R, t = fixed(22.5), free(0, 120)
    R.name, t.name = "R", "twist"
    c = (t / (2 * R) <= 2.0).named("rate")
    env = {"R": 22.5, "twist": 45.0}
    assert c.tier == "algebra" and c.check(env, None) == []
    assert c.slack(env, None) == pytest.approx(1.0)
    assert c.check({"R": 22.5, "twist": 99.0}, None)


def test_measure_strict_and_tiered():
    c = (Measure("hoop", "section", lambda env, b: b) > 3.4).because("3.5 nominal")
    assert (c.name, c.tier, c.why) == ("hoop", "section", "3.5 nominal")
    assert c.check({}, 3.458) == [] and c.check({}, 3.4)
    assert c.slack({}, 3.458) == pytest.approx(0.058)


def test_kinds_of_var():
    assert not fixed(1.0).searched and free(0, 1).searched
    p = pinned(75.0, 0, 120, step=1)
    assert p.searched and p.value == 75.0


def test_expr_vars_and_constraint_exprs():
    a, b = fixed(1.0), free(0, 2)
    a.name, b.name = "a", "b"
    e = (a + 2 * b - 1) / 3
    assert e.vars() == {a, b}
    c = a < b
    assert set().union(*(x.vars() for x in c.exprs)) == {a, b}
    assert c.check({"a": 1.0, "b": 1.0}, None) == ["1.00 >= 1.00"]
    assert c.check({"a": 1.0, "b": 2.0}, None) == []


def test_no_truthiness_on_vars():
    x = None
    assert (x or free(0, 1)).searched


def test_error_shows_both_sides():
    t = free(0, 120)
    t.name = "t"
    assert (t <= 2.0).check({"t": 2.2}, None) == ["2.20 > 2.00"]

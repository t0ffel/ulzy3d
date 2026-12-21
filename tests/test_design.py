"""The design package: variables, expressions, tiered constraints."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from ulzy3d.design import (Constraint, Measure, calc, choice, choose, derived, fixed, free, limit,
                           override, pinned, rules)
from ulzy3d.limits import DEFAULT_LIMITS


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


# --- Design, solve, lock ---------------------------------------------------------------

import json  # noqa: E402

from ulzy3d.design import Design, Infeasible, maximize, minimize, scan  # noqa: E402


def toy(x=None, **kw):
    x, cap = x or free(0, 10, step=0.5), fixed(6.3)
    return Design("toy", {"x": x, "cap": cap}, maximize(x), build=lambda d, env: None,
                  constraints=[(x <= cap).named("cap")], **kw)


def test_maximize_floors_and_names_what_binds():
    s = toy().solve()
    assert s.env["x"] == 6.0 and s.binding == ["cap"]


def test_free_maximize_walks_down_to_the_top_feasible_value_past_a_hole():
    """Most is the highest value that passes: a hole below it does not mislead the search, as
    bisection from the low end would be (it passes 0, fails 5 and settles under it)."""
    x = free(0, 10, step=1.0)
    hole = Constraint("hole", "algebra", lambda env, b: ["x is 5"] if env["x"] == 5 else [])
    s = Design("toy", {"x": x}, maximize(x), build=lambda d, env: None,
               constraints=[hole, (x <= 8.0).named("cap")]).solve()
    assert s.env["x"] == 8.0 and s.headroom == {"x_max": 8.0} and s.binding == ["cap"]


def test_free_minimize_walks_up_to_the_least_feasible_value_past_a_hole():
    x = free(0, 10, step=1.0)
    hole = Constraint("hole", "algebra", lambda env, b: ["x is 5"] if env["x"] == 5 else [])
    s = Design("toy", {"x": x}, minimize(x), build=lambda d, env: None,
               constraints=[hole, (x >= 2.0).named("floor")]).solve()
    assert s.env["x"] == 2.0 and s.headroom == {"x_min": 2.0} and s.binding == ["floor"]


def test_free_at_the_end_of_its_range_binds_nothing():
    s = toy(free(0, 6, step=0.5)).solve()
    assert s.env["x"] == 6.0 and s.binding == []


def test_free_with_no_feasible_value_names_the_range():
    with pytest.raises(Infeasible, match=r"no x in 7-10.*cap"):
        toy(free(7, 10, step=0.5)).solve()


def test_pinned_builds_at_its_value_and_reports_headroom():
    s = toy(pinned(5.0, 0, 10, step=0.5)).solve()
    assert s.env["x"] == 5.0 and s.headroom == {"x_max": 6.0}


def test_pinned_headroom_is_searched_from_the_pin_not_from_lo():
    x = pinned(7.0, 0, 10, step=1.0)
    hole = Constraint("hole", "algebra", lambda env, b: ["x is 3"] if env["x"] == 3 else [])
    s = Design("toy", {"x": x}, maximize(x), build=lambda d, env: None,
               constraints=[hole, (x <= 8.0).named("cap")]).solve()
    assert s.env["x"] == 7.0 and s.headroom == {"x_max": 8.0}


def test_pinned_infeasible_raises():
    with pytest.raises(Infeasible, match="cap"):
        toy(pinned(8.0, 0, 10, step=0.5)).solve()


def test_nothing_searched_evaluates_or_raises():
    assert toy(fixed(5.0)).solve().env["x"] == 5.0
    with pytest.raises(Infeasible, match="cap"):
        toy(fixed(7.0)).solve()


def test_two_searched_or_a_missing_var_are_refused():
    x, y = free(0, 1), free(0, 1)
    with pytest.raises(ValueError, match="searched"):
        Design("t", {"x": x, "y": y}, maximize(x), build=lambda d, e: None)
    with pytest.raises(ValueError, match="not in vars"):
        Design("t", {"x": x}, maximize(x), build=lambda d, e: None, constraints=[x <= y])


def test_lock_round_trip_keeps_other_variants(tmp_path):
    f = tmp_path / "solved.lock"
    toy(lock_file=f).solve().write_lock()
    toy(lock_file=f, variant="other").solve().write_lock()
    assert toy(lock_file=f).lock().env["x"] == 6.0
    assert json.loads(f.read_text()).keys() == {"base", "other"}


def test_missing_lock_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="make solve"):
        toy(lock_file=tmp_path / "none.lock").lock()


def test_lock_refuses_a_stale_pin(tmp_path):
    f = tmp_path / "solved.lock"
    toy(pinned(5.0, 0, 10, step=0.5), lock_file=f).solve().write_lock()
    assert toy(pinned(5.0, 0, 10, step=0.5), lock_file=f).lock().env["x"] == 5.0
    with pytest.raises(ValueError, match=r"stale.*x.*4.*5.*make solve FIG=toy"):
        toy(pinned(4.0, 0, 10, step=0.5), lock_file=f).lock()


def test_missing_lock_names_the_figure(tmp_path):
    with pytest.raises(FileNotFoundError, match="make solve FIG=toy"):
        toy(lock_file=tmp_path / "none.lock").lock()


def test_pinned_outside_its_range_is_refused():
    with pytest.raises(ValueError, match="outside"):
        pinned(11.0, 0, 10)


def test_explain_shape_for_a_pinned_solution():
    out = toy(pinned(5.0, 0, 10, step=0.5, why="tested")).solve().explain()
    assert "x = 5  [pinned]  x_max=6  tested" in out
    assert "cap [algebra]" in out and "(binds past x_max)" in out
    assert "(binding)" in toy().solve().explain()


def test_scan_lists_errors_per_value():
    assert [bool(e) for _, e in scan(toy(), [5, 7])] == [False, True]


# -- where the numbers come from ----------------------------------------------------------

def sourced(**kw):
    x, layer = free(0, 10, step=1.0), limit(DEFAULT_LIMITS, "layer", "mm")
    v = {"x": x, "look": choice(3.0), "wall": override(1.6, DEFAULT_LIMITS.min_xy_wall, "mm"),
         "layer": layer, "half": derived(layer / 2), "twice": derived(x * 2)}
    return Design("s", v, maximize(x), lambda d, e: None, [(x <= 4).named("cap")], **kw)


def test_derived_follows_limits_and_the_searched_value(tmp_path):
    d = sourced(lock_file=tmp_path / "solved.lock")
    s = d.solve()
    assert s.env["half"] == DEFAULT_LIMITS.layer / 2 and s.env["twice"] == 8.0
    s.write_lock()
    assert d.lock().env == s.env


def test_derived_must_follow_what_it_uses():
    a = fixed(1.0)
    with pytest.raises(ValueError, match="b is derived from a"):
        Design("d", {"b": derived(a * 2), "a": a}, maximize(a), lambda d, e: None)


def test_explain_keeps_choices_apart_from_physical_limits():
    d = sourced()
    d.constraints.append(Constraint("thin", "algebra", lambda e, b: []).on("evidence"))
    parts = [p.splitlines() for p in d.solve().explain().split("\n\n")[1:]]
    names = {head.split(":")[0]: [line.split()[0] for line in body] for head, *body in parts}
    assert names == {"SOLVED": ["x"], "DESIGN CHOICES": ["look", "wall"],
                     "PHYSICAL LIMITS": ["layer", "thin"],
                     "COMPUTED from the others": ["half", "twice"],
                     "NOT SAID where from": ["cap"]}
    out = d.solve().explain()
    assert "wall = 1.6 mm  [override of 1.2 mm]" in out
    assert "thin [algebra, a print failed]" in out


@pytest.mark.parametrize("x, sense", [
    (free(0, 10, step=1.0), maximize), (pinned(2.0, 0, 10, step=1.0), maximize),
    (free(-10, 0, step=1.0), minimize)])
def test_binding_is_what_gives_way_first_not_all_that_fails_a_step_on(x, sense):
    sign = 1 if sense is maximize else -1
    cons = [(sign * x <= 4.6).named("late"), (sign * x <= 4.3).named("early")]
    s = Design("b", {"x": x}, sense(x), lambda d, e: None, cons).solve()
    assert list(s.headroom.values()) == [sign * 4.0] and s.binding == ["early"]


def locked_toy(f, wall=1.6, hi=10, step=1.0, most=4.0, extra=()):
    """x as large as `most` lets it; the piece is x itself."""
    x = free(0, hi, step=step)
    size = Measure("size", "section", lambda e, b: b) <= most
    return Design("l", {"x": x, "wall": choice(wall)}, maximize(x), lambda d, e: e["x"],
                  [size, *extra], lock_file=f)


@pytest.mark.parametrize("change, named", [
    ({"wall": 1.2}, r"wall 1\.6 -> 1\.2"), ({"hi": 20}, "to 10 -> 20"),
    ({"step": 0.5}, r"step 1\.0 -> 0\.5"), ({"most": 3.0}, "size section <= 4 -> section <= 3"),
    ({"extra": [Constraint("new", "algebra", lambda e, b: [])]}, "new absent -> algebra")])
def test_a_lock_solved_for_another_design_is_refused(tmp_path, change, named):
    f = tmp_path / "solved.lock"
    locked_toy(f).solve().write_lock()
    assert locked_toy(f).lock().env == {"x": 4.0, "wall": 1.6}
    with pytest.raises(ValueError, match=f"stale lock.*{named}.*make solve"):
        locked_toy(f, **change).lock()
    locked_toy(f, **change).solve().write_lock()
    locked_toy(f, **change).lock()


def test_a_lock_that_does_not_say_what_it_was_solved_for_is_refused(tmp_path):
    f = tmp_path / "solved.lock"
    f.write_text('{"base": {"x": 4.0, "x_max": 4.0, "binding": ["size"]}}')
    with pytest.raises(ValueError, match="stale lock"):
        locked_toy(f).lock()


# -- traps --------------------------------------------------------------------------------

def test_an_objective_on_another_variable_than_the_searched_is_refused():
    def d(goal, **v):
        return Design("g", v, goal, lambda d, e: None)
    x, y = free(0, 10, step=1.0), choice(3.0)
    with pytest.raises(ValueError, match="maximize y.*not searched.*nothing of x"):
        d(maximize(y), x=x, y=y)
    with pytest.raises(ValueError, match="objective's variable is not in vars"):
        d(maximize(free(0, 1)), x=x)
    d(maximize(y), y=y)                                     # nothing searched: only checked


@pytest.mark.parametrize("hole", range(3, 9))
@pytest.mark.parametrize("sign, sense", [(1, maximize), (-1, minimize)])
def test_pinned_headroom_ends_at_the_first_hole_wherever_it_is(hole, sign, sense):
    x = pinned(sign * 2.0, *sorted((0, sign * 10)), step=1.0)
    gap = Constraint("gap", "algebra", lambda e, b: ["gap"] * (abs(e["x"] * sign - hole) < 0.2))
    s = Design("h", {"x": x}, sense(x), lambda d, e: None, [gap]).solve()
    assert list(s.headroom.values()) == [sign * (hole - 1.0)] and s.binding == ["gap"]


def test_the_answer_holds_at_every_tier_and_meshes_are_built_only_where_sections_hold(tmp_path):
    asked = []

    def solid(e, b):
        asked.append(e["x"])
        return e["x"]
    x = free(0, 10, step=1.0)
    d = Design("m", {"x": x}, maximize(x), lambda d, e: "piece",
               [Measure("slice", "section", lambda e, b: e["x"]) <= 7,
                Measure("solid", "mesh", solid) <= 5], lock_file=tmp_path / "solved.lock")
    s = d.solve()
    assert s.env["x"] == 5.0 and s.binding == ["solid"] and max(asked) == 7.0
    assert not d.feasible(s.env, "mesh")
    quick = d.solve("section")
    assert quick.env["x"] == 7.0
    with pytest.raises(ValueError, match="solved up to section only"):
        quick.write_lock()
    s.write_lock()
    assert d.lock().env == s.env


def test_an_algebra_rule_changed_makes_the_lock_stale(tmp_path):
    def d(least):
        x, wall = free(0, 10, step=1.0), choice(1.6)
        return Design("a", {"x": x, "wall": wall}, maximize(x), lambda d, e: None,
                      [(x <= 4).named("cap"), (wall / 2 >= least).named("floor")],
                      lock_file=tmp_path / "solved.lock")
    d(0.5).solve().write_lock()
    assert d(0.5).lock().env["x"] == 4.0
    with pytest.raises(ValueError, match=r"floor algebra \(wall / 2\) >= 0\.5 -> .*>= 0\.6"):
        d(0.6).lock()


def test_a_limit_used_only_inside_a_rule_makes_the_lock_stale(tmp_path):
    def d(**kw):
        x, lim = free(0, 60, step=1.0), replace(DEFAULT_LIMITS, **kw)
        return Design("a", {"x": x}, maximize(x), lambda d, e: None,
                      [Constraint("slope", "algebra",
                                  lambda e, b: ["steep"] if e["x"] > lim.max_slope_deg else [])],
                      lock_file=tmp_path / "solved.lock", limits=lim)
    d().solve().write_lock()
    assert d().lock().env["x"] == 45.0
    with pytest.raises(ValueError, match="stale lock.*max_slope_deg 45.0 -> 20"):
        d(max_slope_deg=20).lock()


# -- room ---------------------------------------------------------------------------------

def roomy():
    x, a, loose = free(0, 10, step=1.0), choice(1.0, "mm"), choice(2.0)
    half = derived(a / 2)
    inverse = Constraint("domain", "section", lambda e, b: [] if b else ["no"])

    def build(d, e):
        if e["a"] < 0.5:
            raise ValueError("math domain error")
        return True
    return Design("r", {"x": x, "a": a, "loose": loose, "half": half}, maximize(x), build,
                  [(x <= 4).named("cap"), (half <= 0.6).named("top"), inverse,
                   Constraint("solid", "mesh", lambda e, b: [] if e["loose"] < 3 else ["no"])])


def test_room_is_how_far_each_number_goes_alone_and_what_stops_it():
    room = roomy().solve().room()
    assert list(room) == ["a", "loose"]                 # not the solved, nor the derived
    a, loose = room["a"], room["loose"]
    assert a.hi == pytest.approx(1.2, abs=0.02) and a.hi <= 1.2 and a.above == ["top"]
    assert a.lo == pytest.approx(0.5, abs=0.05) and a.lo >= 0.5 and a.below == ["cannot be built"]
    assert loose.lo is loose.hi is None                 # the mesh's rules are not asked


def test_room_with_none_left_is_the_value_itself():
    x, a = free(0, 10, step=1.0), choice(1.0)
    s = Design("r", {"x": x, "a": a}, maximize(x), lambda d, e: None,
               [(a <= 1).named("top"), (a >= 1).named("floor")]).solve()
    r = s.room()["a"]
    assert (r.lo, r.hi, r.below, r.above) == (1.0, 1.0, ["floor"], ["top"])


def test_room_names_the_algebra_rule_where_what_it_refuses_cannot_be_built():
    n = choice(6, step=1)
    d = Design("n", {"n": n}, minimize(n), lambda d, e: 1 / e["n"],
               [Constraint("slice", "section", lambda e, b: []), (n >= 1).named("whole")])
    r = d.solve().room()["n"]
    assert (r.lo, r.below) == (1, ["whole"])


def test_explain_shows_room_only_when_asked():
    s = roomy().solve()
    assert "ROOM" not in s.explain()
    out = s.explain(room=True).split("ROOM")[1]
    assert "a = 1 mm" in out and "top" in out and "only the built piece's rules may stop them: loose" in out
    assert "NOT asked" in out


def test_room_of_a_number_with_a_step_goes_by_whole_steps():
    n = choice(6, step=2)
    even = Constraint("even", "algebra", lambda e, b: ["odd"] if e["n"] % 2 else [])

    def room(*more):
        return Design("n", {"n": n}, minimize(n), lambda d, e: None, [even, *more]).solve().room()["n"]
    r = room((n <= 9).named("top"), (n >= 3).named("floor"))
    assert (r.lo, r.below, r.hi, r.above) == (4, ["floor"], 8, ["top"])
    assert room().lo is room().hi is None               # down to 0 and up to double


# -- worked out by a function, in sections, refused by name ---------------------------------

def whole_layers(x, layer):
    return math.ceil(x / layer) * layer


def test_calc_is_a_number_by_any_function_and_says_which():
    a, layer = choice(1.1), fixed(0.5)
    up = derived(calc(whole_layers, a + 0.1, layer))
    d = Design("c", {"a": a, "layer": layer, "up": up}, minimize(a), lambda d, e: None,
               [(calc(whole_layers, a, 0.5) <= 2).named("top")])
    assert d.solve().env["up"] == 1.5
    assert d.constraints[0].text() == "algebra whole_layers(a, 0.5) <= 2"
    with pytest.raises(ValueError, match="up is derived from (a|layer)"):     # either: a set
        Design("c", {"up": up, "a": a, "layer": layer}, minimize(a), lambda d, e: None)


def sectioned(sections):
    a, b, lay = choice(1.0, "mm"), choice(2.0), limit(DEFAULT_LIMITS, "layer", "mm")
    v = {"layer": lay, "a": a, "b": b, "c": derived(a * 2)}
    return Design("s", v, minimize(a), lambda d, e: None,
                  [(a <= 1.5).named("cap").on("physical"), (b <= 3).named("look").on("design")],
                  sections=sections)


def test_explain_prints_by_the_designs_own_sections():
    s = sectioned({"Yours": ("a",), "Settled": ("b",), "Worked out: c": ("c",),
                   "Limits": ("layer",)}).solve()
    short, full = s.explain(room=True), s.explain(room=True, all=True)
    assert "c = 2  [derived]" not in short and "layer = " not in short
    assert "2 more variables" in short and "more variables" not in full
    heads = [full.index(h) for h in ("\nYours", "\nSettled", "\nWorked out: c", "\nLimits",
                                     "look [algebra]", "cap [algebra]")]
    assert heads == sorted(heads) and "a = 1 mm  [choice]" in full
    assert "a = 1 mm  from" in short.split("ROOM")[1] and "b = 2" not in short.split("ROOM")[1]
    assert "b = 2  from" in full.split("ROOM")[1]


@pytest.mark.parametrize("sections", [
    {"Yours": ("a", "b", "c")}, {"Yours": ("a", "b", "c", "layer"), "More": ("a",)},
    {"Yours": ("a", "b", "c", "layer", "d")}])
def test_every_variable_is_in_exactly_one_section(sections):
    with pytest.raises(ValueError, match="sections"):
        sectioned(sections)


def refusing(a=1.0, build=lambda d, e: "piece", **kw):
    v = {"a": (n := choice(a)), "root": derived(calc(math.sqrt, n))}
    return Design("f", v, minimize(n), build,
                  [Constraint("solid", "mesh", lambda e, b: [] if b else ["hollow"]),
                   Constraint("slice", "section", lambda e, b: ["thin"] if e["a"] > 3 else []),
                   (n <= 9).named("cap")], **kw)


def test_refused_names_the_rule_and_goes_no_further_than_the_tier_that_fails():
    built = []

    def build(d, e):
        built.append(e["a"])
        return "piece"
    assert refusing(build=build).refused() == [] and built == [1.0]
    assert refusing(5.0, lambda d, e: None).refused() == ["slice: thin"]     # "solid" not asked
    assert refusing(20.0, build).refused() == ["cap: 20.00 > 9.00"] and built == [1.0]
    assert refusing(1.0, lambda d, e: None).refused("section") == []
    with pytest.raises(Infeasible, match="slice: thin$"):
        refusing(5.0, lambda d, e: None).solve()


def test_what_cannot_be_built_is_one_refusal_not_an_error():
    def build(d, e):
        raise ZeroDivisionError("no size")
    assert refusing(build=build).refused() == ["cannot be built: no size"]
    assert refusing().refused(a=-1.0)[0].startswith("cannot be built: ")     # in the env already


def searching(build=lambda d, e: e["x"], top=6.0, mesh_top=99.0):
    x, a = free(0, 10, step=1.0), choice(1.0)
    return Design("q", {"x": x, "a": a}, maximize(x), build,
                  [Constraint("narrow", "section", lambda e, b: ["thin"] if b * e["a"] > top else []),
                   Constraint("whole", "mesh", lambda e, b: ["in two"] if b > mesh_top else [])])


def test_refused_solves_what_is_searched_first():
    assert searching().refused() == []                              # 10 fails, 6 holds
    assert searching().refused(a=2.0) == []                         # 3 does
    assert searching(top=-1.0).refused() == ["narrow: thin"]        # none does
    assert searching(mesh_top=5.0).refused() == ["whole: in two"]   # at the 6 the sections give
    assert searching(mesh_top=5.0).refused("section") == []


def test_refused_takes_a_given_value_as_it_is():
    assert searching().refused(x=7.0) == ["narrow: thin"]


def test_a_value_that_cannot_be_built_is_one_that_fails():
    def build(d, e):
        if e["x"] > 4:
            raise ValueError("no size")
        return e["x"]
    s = searching(build).solve()
    assert s.env["x"] == 4 and s.binding == ["cannot be built"]

    def never(d, e):
        raise ZeroDivisionError("no size")
    assert searching(never).refused() == ["cannot be built: no size"]
    with pytest.raises(Infeasible, match="cannot be built: no size") as e:
        searching(never).solve()
    assert e.value.errors == ["cannot be built: no size"]


def capped(build):
    x, a = free(0, 10, step=1.0), choice(1.0)
    return Design("c", {"x": x, "a": a}, maximize(x), build,
                  [(a <= 9).named("cap"), Constraint("slice", "section", lambda e, b: [])])


def test_an_algebra_rule_is_named_though_the_build_it_stopped_would_raise():
    def build(d, e):
        if e["a"] > 9:
            raise ValueError("math domain error")
        return e["x"]
    d = capped(build)
    assert d.refused(a=20.0) == d.refused(a=20.0, x=0.0) == ["cap: 20.00 > 9.00"]


def test_solve_names_the_algebra_rule_where_the_build_it_stopped_raises():
    x = free(0, 10, step=1.0)

    def build(d, e):
        if e["x"] > 4:
            raise ValueError("no size")
        return e["x"]
    d = Design("c", {"x": x}, maximize(x), build,
               [(x <= 4).named("cap"), Constraint("slice", "section", lambda e, b: [])])
    assert d.solve().binding == ["cap"]
    never = Design("n", {"x": (y := free(0, 10, step=1.0))}, maximize(y), build,
                   [(y <= -1).named("cap"), Constraint("slice", "section", lambda e, b: [])])
    with pytest.raises(Infeasible, match="cap: 0.00 > -1.00") as e:
        never.solve()
    assert e.value.errors == ["cap: 0.00 > -1.00"]


def test_a_failing_algebra_rule_is_the_same_answer_found_or_given():
    d = capped(lambda d, e: e["x"])
    assert d.refused(a=20.0) == d.refused(a=20.0, x=0.0) == ["cap: 20.00 > 9.00"]


def test_a_lock_bears_another_machines_rounding_of_what_is_derived_only(tmp_path):
    f = tmp_path / "solved.lock"
    refusing(lock_file=f).solve().write_lock()

    def off(name, by):
        data = json.loads(f.read_text())
        data["base"]["solved_for"]["values"][name] *= 1 + by
        (g := tmp_path / "off.lock").write_text(json.dumps(data))
        return refusing(lock_file=g).lock()
    assert off("root", 1e-9).env["root"] == 1.0
    for name, by in (("root", 1e-3), ("a", 1e-9)):
        with pytest.raises(ValueError, match="stale lock"):
            off(name, by)


def test_choose_sets_what_was_picked_and_refuses_the_rest_by_name():
    v = {"a": choice(1.0), "b": override(2.0, 1.2), "c": derived(3.0), "l": limit(DEFAULT_LIMITS, "layer")}
    choose("toy", v, {"a": 5.0, "b": 6.0})
    assert [(v[k].lo, v[k].hi, v[k].value) for k in "ab"] == [(5.0,) * 3, (6.0,) * 3]
    for k in ("c", "l", "nope"):
        with pytest.raises(ValueError, match=rf"toy: '{k}' is no choice; those are \['a', 'b'\]"):
            choose("toy", v, {k: 1.0})


def test_prints_names_the_part(monkeypatch):
    asked, strict = [], replace(DEFAULT_LIMITS, max_slope_deg=20)

    def check_piece(built, limits):
        asked.append(limits)
        return {"lid": ["steep"], "box": []}
    monkeypatch.setattr(rules, "check_piece", check_piece)
    assert rules.prints(strict)({}, None) == ["lid: steep"]
    assert asked == [strict]

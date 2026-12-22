"""The prayer wheel. Its mechanism and printability are checked in checks/."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import Manifold

from figures.soyombo_mantra import model as f
from figures.soyombo_mantra.design import DESIGN, Drawings, design
from figures.soyombo_mantra.letters import SYLLABLES, UNDER
from ulzy3d.drawings import Mark
from ulzy3d.emblem import FLAME

E = DESIGN.lock().env


def off(a, b) -> float:
    return (a - b).area() + (b - a).area()


# ------------------------------------------------------------------ what it shows

@pytest.mark.parametrize("k", range(7))
def test_syllables_come_in_reading_order(k):
    """After k turns of the dial clockwise the k-th is in the window, upright, and nothing else."""
    s, u = SYLLABLES[k % 6], UNDER[k % 6]
    want = (s.place(*s.on_ring(E["letter_height_mm"] / 2)).translate((0, E["letters_from_middle_mm"]))
            + u.place(*u.on_ring(E["latin_height_mm"] / 2)).translate((0, E["latin_from_middle_mm"])))
    assert off(f.PIECE.in_window(k), want) < 0.05


def test_it_stands_still_for_a_third_of_a_turn_and_moves_for_the_rest():
    still = f.PIECE.in_window(0)
    assert all(off(f.PIECE.in_window(t), still) < 0.05 for t in (-0.16, 0.16))
    assert off(f.PIECE.in_window(0.3), still) > 5


def test_one_change_of_filament_colours_all_that_stands_on_the_wheel():
    g = f.PIECE.geneva
    wheel, lid = (f.PIECE.solids()[k] for k in ("wheel", "lid"))
    top = E["wheel_thickness_mm"]
    letters = off(wheel.slice(top + 0.05), f.PIECE.outlines.letters.translate(_moved("wheel")) + g.dots().translate(
        _moved("wheel")))
    assert letters < 0.1 and wheel.slice(top - 0.05).area() > 1000
    assert lid.slice(E["lid_thickness_mm"] + 0.05).area() == pytest.approx(f.PIECE.outlines.moon.area(), rel=0.01)


def _moved(name):
    """From where a part is in the figure to where it is printed."""
    a, b = f.PIECE.assembled()[name].bounding_box(), f.PIECE.solids()[name].bounding_box()
    return b[0] - a[0], b[1] - a[1]


# ------------------------------------------------------------------ what it is

def test_names_match_the_solids():
    p = f.PIECE
    assert p.part_names() == list(p.solids()) == list(p.assembled()) == ["case", "wheel", "dial", "lid"]


def test_size():
    x0, y0, z0, x1, y1, z1 = f.PIECE.assembled()["case"].bounding_box()
    assert (x1 - x0, y1 - y0) == (pytest.approx(83.2, abs=0.1), pytest.approx(114.9, abs=0.3))
    assert f.PIECE.assembled()["dial"].bounding_box()[5] - z0 == pytest.approx(15.6)


def test_parts_lie_apart_on_the_bed():
    boxes = [m.bounding_box() for m in f.PIECE.solids().values()]
    assert all(b[2] == pytest.approx(0, abs=1e-6) for b in boxes)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert max(max(a[k], b[k]) - min(a[k + 3], b[k + 3]) for k in (0, 1)) >= 4.99


def test_a_cord_passes_through_the_flame():
    cord = Manifold.cylinder(60, E["cord_hole"] / 2 - 0.05, -1, 48, True).translate((*f.PIECE.outlines.hang_at, 0))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.assembled().values())


def test_letters_do_not_rub_on_the_lid():
    g = f.PIECE.geneva
    assert E["letter_relief_mm"] < E["dot_height_mm"] < g.lid_z - g.wheel_z


def test_summary_builds_nothing():
    p = type(f.PIECE)(f.PIECE.geneva, None, None)
    assert p.summary().startswith("soyombo_mantra: ") and p.part_names()


# ------------------------------------------------------------------ the design

def test_every_number_and_rule_says_what_it_rests_on():
    for k, v in DESIGN.vars.items():
        assert v.source != "fixed" and v.why, k
    for c in DESIGN.constraints:
        assert c.basis != "unsaid" and c.why, c.name


def test_lock_is_todays_solution():
    assert E == pytest.approx(DESIGN.solve("section").env, rel=1e-9)


@pytest.mark.slow
def test_lock_meets_every_rule():
    assert DESIGN.refused(**E) == []


def test_the_ratchet_lands_whatever_the_play():
    """More play asks for more slack, by itself."""
    loose = design(choices={"dial_gap_mm": 0.3})._env()
    assert loose["slack_deg"] > E["slack_deg"] >= f.PIECE.geneva.lag_deg


def test_bigger_letters_make_a_bigger_disc():
    env = design(choices={"letter_height_mm": 11.4})._env()
    assert E["case_radius_mm"] + 0.9 < env["case_radius_mm"] < E["case_radius_mm"] + 1.3


@pytest.mark.slow
@pytest.mark.parametrize("choices", [{"letter_height_mm": 12.0}, {"sun_radius_mm": 12.6},
                                     {"finger_lines": 3, "tab_lines": 3}, {"finger_lines": 5, "tab_lines": 5}], ids=str)
def test_what_is_free_to_change_can_be_changed(choices):
    assert design(choices=choices).refused() == []


def moved(mark, by):
    m, unit = FLAME.marks[mark], FLAME.marks["ring"].r
    at = Mark((m.at[0] + by[0] * unit, m.at[1] + by[1] * unit), m.r)
    return Drawings(flame=replace(FLAME, marks={**FLAME.marks, mark: at}))


SPOILED = [     # only what a user can do: set a choice, or redraw
    ({"window_spare_mm": 0.3}, "one syllable in the window"),
    ({"finger_deg": 50.0}, "one syllable in the window"),
    ({"window_bevel_mm": 1.2}, "read aslant"),
    (moved("cord", (0.05, 0)), "hangs upright"),
    ({"letter_relief_mm": 0.8}, "dots over letters"),
    ({"floor_mm": 1.3}, "whole layers"),
    ({"moon_relief_mm": 0.0}, "whole layers"),
    ({"lock_gap_mm": 0.1}, "geneva invariants"),
    ({"pin_radius_mm": 0.0}, "geneva invariants"),
    ({"latin_height_mm": 2.6}, "letters wide enough"),
    ({"window_bevel_mm": 3.0}, "window and moon on the lid"),
    ({"flame_scale": 0.15}, "wall round the cord"),
    ({"cord_hole_bevel_mm": 1.2}, "wall round the cord"),
    ({"flame_overlap_mm": 16.0}, "cord clear of the case"),
    ({"line_gap_mm": 0.5}, "lines apart"),
    ({"scallop_depth_mm": 4.4}, "scallops open out"),
    ({"pit_from_middle_mm": 7.0}, "dial's grip"),
    ({"sun_stands_out_mm": 3.0}, "dial's grip"),
    ({"scallops": 12, "scallop_radius_mm": 2.0, "scallop_depth_mm": 1.0}, "dial's grip"),
    ({"sun_radius_mm": 16.0}, "prints without supports"),
    ({"finger_lines": 3.5}, "whole numbers"),
    (moved("foot", (0, 0.05)), "drawings keep what they must"),
    ({"flame_overlap_mm": 0.0}, "flame joined"),
    ({"lid_gap_mm": 0.8}, "geneva works"),
    ({"cone_gap_mm": 1.6}, "geneva works"),
]


@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED, ids=[f"{i}-{rule}" for i, (_, rule) in enumerate(SPOILED)])
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule):
    """The rule alone is asked: the mechanism's takes long."""
    d = design(choices=change) if isinstance(change, dict) else design(draw=change)
    c, env = next(c for c in d.constraints if c.name == rule), d._env()
    assert c.check(env, None if c.tier == "algebra" else d.build(d, env))


def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule in SPOILED} == {c.name for c in DESIGN.constraints}


@pytest.mark.parametrize("choices", [{"dial_off_middle_mm": 1.0}, {"pin_radius_mm": 6.0}, {"letter_height_mm": 60.0},
                                     {"flame_scale": 0.0}, {"finger_lines": 0}, {"wheel_thickness_mm": 0.0},
                                     {"floor_mm": 0.0}, {"scallop_depth_mm": 5.0}, {"latin_height_mm": 0.0}], ids=str)
def test_extreme_settings_are_refused_but_never_an_error(choices):
    d = design(choices=choices)
    rules = {c.name for c in d.constraints} | {"cannot be built"}
    errs = d.refused()
    assert errs and all(e.split(":")[0] in rules for e in errs)


def test_lock_is_stale_when_redrawn():
    with pytest.raises(ValueError, match="stale lock"):
        design(draw=moved("cord", (0.05, 0))).lock()


def test_the_flame_is_as_high_as_the_case():
    """No step between them."""
    case = f.PIECE.assembled()["case"]
    assert case.bounding_box()[5] == pytest.approx(f.PIECE.geneva.top) and np.isclose(f.PIECE.geneva.top, 7.6)

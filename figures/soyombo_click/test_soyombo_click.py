"""The clicking Soyombo. What it shares with the spinner is tested there, its mechanism in
tests/test_click.py, its click and printability also in checks/."""
import numpy as np
import pytest
from manifold3d import CrossSection, Manifold

from figures.soyombo_click import model as f
from figures.soyombo_click.design import DESIGN, design
from figures.soyombo_click.face import ringed
from ulzy3d import plate
from ulzy3d.ornaments import MEANDER

E = DESIGN.lock().env


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids())


def test_sun_is_an_open_ring():
    hole = Manifold.cylinder(20, E["hole_radius_mm"] - 0.1).translate((0, 0, -5))
    assert all((hole ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())


def test_flame_and_moon_go_round_with_the_ring_alone():
    c, s = f.PIECE.click, f.PIECE.solids()
    assert s["sun"].bounding_box()[3] < c.outer_r < s["body"].bounding_box()[3]


def test_hangs_upright():
    body = f.PIECE.solids()["body"]
    assert np.hypot(*plate.centre_of_mass(plate.from_manifold(body))[:2]) < 0.1


# ------------------------------------------------------------------ the meander

def test_ringed_keeps_lengths_round_the_middle():
    bar = CrossSection.square((1, 0.1)).translate((0, -0.05))
    got = ringed(bar, 10, 16.0)
    size = 2 * np.pi * 16 / 10
    assert got.num_contour() == 2
    assert got.area() == pytest.approx(2 * np.pi * 16 * 0.1 * size, rel=2e-3)
    assert got.bounds()[3] == pytest.approx(16 + 0.05 * size, abs=0.01)


def test_ringed_puts_the_top_outside_and_runs_clockwise():
    left_top = CrossSection.square((0.2, 0.1)).translate((0.1, 0))
    x0, y0, x1, y1 = (ringed(left_top, 4, 16.0) ^ CrossSection.square((99, 99))).bounds()
    assert np.hypot(x1, y1) > 16 and x0 > 0.5 and y0 > x1 * 0.8


def test_meander_is_there_and_the_same_all_round():
    face, n = f.PIECE.face, int(E["meander_repeats"])
    size = np.pi * (f.PIECE.click.bore_r + f.PIECE.click.face_r) / n
    assert face.area() == pytest.approx(n * MEANDER.ground()[0].area() * size ** 2, rel=0.02)
    sun = f.PIECE.solids()["sun"]
    assert f.PIECE.click.hub().volume() - sun.volume() == pytest.approx(face.area() * f.PIECE.depth, rel=1e-3)
    turned = face.rotate(360 / n)
    assert (face - turned).area() + (turned - face).area() < 0.01


# ------------------------------------------------------------------ the design

def test_every_number_and_rule_says_what_it_rests_on():
    for k, v in DESIGN.vars.items():
        assert v.source != "fixed" and v.why, k
    for c in DESIGN.constraints:
        assert c.basis != "unsaid" and c.why, c.name


@pytest.mark.slow
def test_lock_meets_every_rule():
    assert DESIGN.refused(**E) == []


@pytest.mark.parametrize("choices", [{"finger_lines": 3}, {"finger_lines": 5}, {"clicks": 30},
                                     {"sun_radius_mm": 25.0}])
def test_what_is_free_to_change_is(choices):
    assert design(choices=choices).refused() == []


@pytest.mark.parametrize("change, rule, upto", [
    (dict(clicks=35), "click invariants", "section"),
    (dict(finger_lines=2), "click invariants", "section"),
    (dict(ring_gap_mm=0.1), "click invariants", "section"),
    (dict(clicks=34.5), "whole numbers", "algebra"),
    (dict(finger_lines=3.5), "whole numbers", "algebra"),
    (dict(meander_repeats=7), "meander leaves a rim", "section"),
    (dict(meander_repeats=18), "meander wide enough", "section"),
    (dict(catch_mm=-0.4), "front closed", "mesh"),
    (dict(catch_mm=0.0), "it clicks", "mesh"),
    (dict(flame_distance_mm=6.0), "webs join", "mesh"),
], ids=lambda x: x if isinstance(x, str) else "")
def test_a_setting_breaks_the_rule_behind_it(change, rule, upto):
    d = design(choices=change)
    errs = d.feasible(d._env(), upto)
    assert rule in {e.split(":")[0] for e in errs}, errs

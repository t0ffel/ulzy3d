"""The ball Soyombo. Its socket and printability are checked in checks/."""
from itertools import combinations

import numpy as np
import pytest

from figures.soyombo_ball import model as f
from ulzy3d import plate
from ulzy3d.limits import DEFAULT_LIMITS

WALL = DEFAULT_LIMITS.min_xy_wall
MID = f.SOCKET.height / 2


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids()) == list(f.PIECE.assembled())


# part: volume, surface area. What the closed figure is today, recorded at e3da103.
SHAPES = {
    "body": (7443.282974, 5962.053571),
    "cap": (2635.828989, 3208.453634),
    "sun1": (6727.283125, 2432.992118),
    "sun2": (6727.283125, 2432.992118),
    "pin": (355.036467, 315.896825),
}


def test_shapes_are_todays():
    got = {n: (m.volume(), m.surface_area()) for n, m in f.PIECE.assembled().items()}
    assert got.keys() == SHAPES.keys()
    for part, want in SHAPES.items():
        assert got[part] == pytest.approx(want, rel=1e-5), part


# ------------------------------------------------------------------ on the plate

def test_loose_parts_lie_apart_on_the_bed():
    parts = f.PIECE.solids()
    for (a, p), (b, q) in combinations(parts.items(), 2):
        assert p.min_gap(q, 2 * f.SPACE) >= f.SPACE - 0.01, (a, b)
    for name, p in parts.items():
        assert p.bounding_box()[2] == pytest.approx(0, abs=1e-5), name
        assert p.slice(0.1).area() > 40, name             # sticks to the bed


def test_printed_parts_are_those_of_the_closed_figure():
    for name, p in f.PIECE.solids().items():
        assert p.volume() == pytest.approx(f.PIECE.assembled()[name].volume(), rel=1e-5), name


# ------------------------------------------------------------------ the sun

def test_closed_parts_do_not_overlap():
    """Cap and body touch at the rim, the halves of the sun where they meet."""
    for (a, p), (b, q) in combinations(f.PIECE.assembled().items(), 2):
        assert (p ^ q).volume() < 1e-3, (a, b)


def test_pin_is_a_push_fit_that_lines_up_the_halves():
    parts = f.PIECE.assembled()
    halves, pin = parts["sun1"] + parts["sun2"], parts["pin"]

    def hits(q):
        return (q ^ halves).volume() > 1e-3
    assert not hits(pin)
    assert 0 < halves.min_gap(pin, 1.0) <= f.PLAY
    assert hits(pin.rotate((0, 0, 4))) and hits(pin.rotate((0, 0, -4)))
    for way in (1, -1):                                   # both halves reach well over it
        assert hits(pin.translate((0, 0, way)))
    assert f.BALL_R - f.PIN_DEEP - f.PIN_R - f.BAND_CUT >= WALL


def test_meander_is_level_with_the_ball():
    """Sunk relief: nothing stands out, and no cut is deeper than the ground."""
    ball = f.PIECE.ball()
    assert (ball - f.Manifold.sphere(f.BALL_R + 0.01, 256)).volume() < 1e-3
    crust = f.Manifold.sphere(f.BALL_R, f.SEGMENTS) - f.Manifold.sphere(f.BALL_R - f.BAND_CUT, f.SEGMENTS)
    assert 0.02 < (f.band_ground() ^ crust).volume() / crust.volume() < 0.25
    below = f.band_ground() ^ f.Manifold.sphere(f.BALL_R - f.BAND_CUT - 0.02, f.SEGMENTS)
    assert below.volume() < 1e-3


def test_meander_runs_on_from_one_half_to_the_other():
    """It repeats all the way round, across both seams."""
    assert f.BAND_N % 2 == 0
    shell = f.Manifold.sphere(f.BALL_R - 0.1, 256) - f.Manifold.sphere(f.BALL_R - 0.4, 256)
    # clear of the seams' own chamfers; the band runs about the y axis
    band = shell ^ f.Manifold.cube((99, 8, 99), True)
    ground = band - f.PIECE.ball()
    turned = ground.rotate((0, 360 / f.BAND_N, 0))
    assert ground.volume() > 10
    assert (ground - turned).volume() < 0.1 * ground.volume()


def test_rays_point_up_and_stay_clear_of_flame_and_moon():
    cap, around = f.PIECE.assembled()["cap"], f.ridged_flame() + f.ridged_moon() + f.webs()
    assert cap.bounding_box()[4] == pytest.approx(f.R + f.RAY_LONG, abs=0.01)
    for deg in range(0, int(f.SOCKET.turn) + 1, 3):       # also while it is turned shut
        assert cap.rotate((0, 0, deg)).min_gap(around, 1.0) >= f.SOCKET.lift


# ------------------------------------------------------------------ flame and moon

def test_flame_and_moon_rise_to_a_ridge():
    flame, moon = f.ridged_flame(), f.ridged_moon()
    for m in (flame, moon):
        assert m.slice(f.EDGE - 0.1).area() == pytest.approx(m.slice(0.1).area(), rel=1e-2)
        assert m.bounding_box()[5] > f.EDGE + 1.5
    thick = f.MOON_IN[0] - f.MOON_OUT[0]
    assert moon.bounding_box()[5] == pytest.approx(f.EDGE + f.SLOPE * thick / 2, abs=0.05)


def test_hangs_upright_by_a_hole_in_the_flame():
    x, y = f.hang_place()
    parts = [plate.from_manifold(m) for m in f.PIECE.assembled().values()]
    mass = np.array([plate.volume(p) for p in parts])
    cx, cy, _ = mass @ np.array([plate.centre_of_mass(p) for p in parts]) / mass.sum()
    assert y > cy and abs(np.degrees(np.arctan2(x - cx, y - cy))) < 1.5
    cord = f.Manifold.cylinder(30, f.HANG_R - 0.05).translate((x, y, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.assembled().values())
    around = f.CrossSection.circle(f.HANG_R + f.HANG_BEVEL + WALL, 64).translate((x, y))
    assert (around - f.flame_section()).area() < 1e-6     # a full wall all round


def test_webs_are_strong_enough():
    """To the flame and to the moon."""
    ring = f.CrossSection.circle(f.R + 0.8, 256) - f.CrossSection.circle(f.R + 0.7, 256)
    cut = [c.area() / 0.1 for c in (f.webs().slice(1.0) ^ ring).decompose()]
    assert len(cut) == 2
    assert min(cut) >= 5 * WALL

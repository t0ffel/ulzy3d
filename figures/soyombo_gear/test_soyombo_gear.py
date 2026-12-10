"""The geared Soyombo. Its gears and printability are checked in checks/."""
import numpy as np
import pytest

from figures.soyombo_gear import model as f
from ulzy3d import plate
from ulzy3d.limits import DEFAULT_LIMITS

WALL = DEFAULT_LIMITS.min_xy_wall
BEAD = 0.42     # mm, a line of plastic


@pytest.mark.slow
def test_turns_balanced_about_the_sun():
    body = f.PIECE.parts()[f.PIECE.part_names().index("body")]
    assert np.hypot(*plate.centre_of_mass(body)[:2]) < 0.3


@pytest.mark.slow
def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids())


@pytest.mark.slow
def test_sun_is_a_hole():
    hole = f.Manifold.cylinder(20, f.GEARS.bore_r - 0.1).translate((0, 0, -5))
    assert all((hole ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())


@pytest.mark.slow
def test_flame_sun_and_moon_stand_apart_on_the_front():
    """Above the struts three islands, as in the emblem: flame, ring, moon."""
    body = f.PIECE.solids()["body"]
    assert len(body.slice(f.WEB_H - 0.1).decompose()) == 1
    assert len(body.slice(f.WEB_H + 0.1).decompose()) == 3


@pytest.mark.slow
def test_hangs_upright_by_the_flames_bushing():
    x, y = f.bushing_places()[-1]
    assert x == 0 and y > f.R                             # over the sun, the centre of mass
    cord = f.Manifold.cylinder(20, f.HEX / 2 - 0.05).translate((x, y, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())


def test_bushings_have_walls_and_stand_on_the_front():
    assert f.COLLAR_R - f.HEX / np.sqrt(3) >= WALL - 0.01     # at the hexagon's corners
    *moon, flame = f.bushing_places()
    for section, places in ((f.moon_section() + f.cog_teeth(), moon), (f.flame_section(), [flame])):
        for p in places:
            collar = f.CrossSection.circle(f.COLLAR_R, 64).translate(p)
            assert (collar - section.offset(-f.BEVEL)).area() < 1e-6


def test_moon_is_even_its_teeth_wide_enough():
    moon = f.moon_section() + f.cog_teeth()
    assert (moon - moon.mirror((1, 0))).area() < 1e-3
    assert 2 * (f.COG_TIP - f.BEVEL) >= WALL
    between = 2 * f.MOON_OUT[1] * np.sin(np.radians(f.COG_DEG / 2)) - 2 * f.COG_FOOT
    assert between > BEAD


@pytest.mark.parametrize("section", [f.moon_section, f.flame_section])
def test_engraved_line_leaves_a_rim(section):
    line = f.engraved_line(section())
    assert line.area() > 0
    assert (line - section().offset(-f.BEVEL - BEAD)).area() < 1e-6


def test_webs_are_strong_enough():
    """One strut to the flame and three to the moon."""
    ring = f.CrossSection.circle(f.R + 0.8, 256) - f.CrossSection.circle(f.R + 0.7, 256)
    cut = [c.area() / 0.1 for c in (f.webs().slice(1.0) ^ ring).decompose()]
    assert len(cut) == 4
    assert min(cut) >= 4 * WALL

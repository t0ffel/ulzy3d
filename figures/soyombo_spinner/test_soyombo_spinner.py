"""The Soyombo spinner. Its bearing and printability are checked in checks/."""
import numpy as np
import pytest
from manifold3d import JoinType

from figures.soyombo_spinner import model as f
from ulzy3d import plate
from ulzy3d.emblem import FLAME
from ulzy3d.limits import DEFAULT_LIMITS


def test_spins_balanced_about_the_sun():
    body = f.PIECE.parts()[f.PIECE.part_names().index("body")]
    assert np.hypot(*plate.centre_of_mass(body)[:2]) < 0.3


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids())


# part: volume, surface area
SHAPES = {
    "body": (10556.197933, 8237.621932),
    "inner": (1880.824144, 1942.670574),
    "roller0": (142.112464, 202.910164),
}


def test_shapes_are_todays():
    solids = f.PIECE.solids()
    for part, want in SHAPES.items():
        got = solids[part].volume(), solids[part].surface_area()
        assert got == pytest.approx(want, rel=1e-5), part


def test_sun_is_a_hole():
    hole = f.Manifold.cylinder(20, f.BEARING.bore_r - 0.1).translate((0, 0, -5))
    assert all((hole ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())
    assert f.BEARING.bore_r > f.R / 2


def test_flame_sun_and_moon_stand_apart_on_the_front():
    """Above the webs three islands, as in the emblem: flame, race, moon."""
    body = f.PIECE.solids()["body"]
    assert len(body.slice(f.WEB_H - 0.1).decompose()) == 1
    assert len(body.slice(f.WEB_H + 0.1).decompose()) == 3


def test_moon_horns_end_below_the_suns_centre():
    (_, _, _, top) = f.moon_section().bounds()
    assert -f.R / 3 < top < 0


def test_flame_is_the_drawing_off_the_race():
    flame, (_, foot) = f.flame_section(), FLAME.marks["foot"].at
    assert flame.area() == pytest.approx(FLAME.outline.area() * f.FLAME_SCALE ** 2)
    assert flame.bounds()[1] == pytest.approx(f.R + f.FLAME_GAP, abs=0.01)
    assert f.BULB == pytest.approx(-foot)


def test_flame_has_three_tongues_the_middle_one_tallest():
    flame = f.flame_section()
    x0, y0, x1, y1 = flame.bounds()

    def tongues(y):
        return len((flame ^ f.CrossSection.square((100, 0.1)).translate((-50, y))).decompose())
    middle = flame ^ f.CrossSection.square((0.3 * (x1 - x0), 99)).translate((-0.15 * (x1 - x0), y0))
    side_tip = (flame - middle).bounds()[3]
    assert middle.bounds()[3] == y1 > side_tip + 5
    assert tongues(side_tip - 2) == 3 and tongues(side_tip + 1) == 1


def test_hangs_upright_by_a_hole_in_the_flame():
    hole = f.eyelet().slice(f.FLAT / 2)
    x0, y0, x1, y1 = hole.bounds()
    assert x0 == pytest.approx(-x1) and y0 > f.R          # over the sun, the centre of mass
    cord = f.Manifold.cylinder(20, 1.0).translate((0, y0 + f.EYE_R, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())
    around = hole.offset(f.EYE_EDGE + DEFAULT_LIMITS.min_xy_wall, JoinType.Round)
    flame = f.flame_section().offset(-f.BEVEL)
    assert (around - flame).area() < 1e-6                 # a full wall all round, bevels aside
    assert (around ^ f.flame_ornament()).area() < 1e-6


ORNAMENTS = [(f.moon_section, f.moon_scroll), (f.flame_section, f.flame_ornament)]
BEAD = 0.42     # mm, a line of plastic


@pytest.mark.parametrize("section, ornament", ORNAMENTS)
def test_engraving_leaves_a_rim(section, ornament):
    """At least a line of the front between the ornament and the bevel."""
    assert (ornament() - section().offset(-f.BEVEL - BEAD)).area() < 1e-6


@pytest.mark.parametrize("section, ornament", ORNAMENTS)
def test_engraving_leaves_no_slivers(section, ornament):
    """Whatever stands between the grooves is wide enough to print, but for the tips of the
    wedges where two grooves part."""
    front = section().offset(-f.BEVEL) - ornament()
    printed = front.offset(-BEAD / 2, JoinType.Round).offset(BEAD / 2 + 0.01, JoinType.Round)
    near = ornament().offset(2 * BEAD, JoinType.Round)        # not the horns' own points
    assert max((c.area() for c in ((front - printed) ^ near).decompose()), default=0) < 0.15


def test_moon_scroll_is_even_and_shrinks_towards_the_horns():
    scroll = f.moon_scroll()
    assert (scroll - scroll.mirror((1, 0))).area() < 1e-3
    _, thick = f.moon_chart(np.column_stack([np.linspace(0, 4, 9), np.zeros(9)]))
    assert (np.diff(thick) < 0).all()


def test_moon_chart_spans_the_moon():
    u = np.linspace(-3, 3, 13)
    for v, (y, r) in ((-0.5, f.MOON_OUT), (0.5, f.MOON_IN)):
        p, _ = f.moon_chart(np.column_stack([u, np.full_like(u, v)]))
        assert np.hypot(p[:, 0], p[:, 1] - y) == pytest.approx(r)


def test_webs_are_strong_enough():
    """Under the engraving they are load-bearing, and wide where the gaps are cut across."""
    assert f.WEB_H - f.ENGRAVE >= DEFAULT_LIMITS.load_z_wall
    ring = f.CrossSection.circle(f.R + 0.8, 256) - f.CrossSection.circle(f.R + 0.7, 256)
    cut = [c.area() / 0.1 for c in (f.webs().slice(1.0) ^ ring).decompose()]
    assert len(cut) == 2                                  # to the flame and to the moon
    assert min(cut) >= 5 * DEFAULT_LIMITS.min_xy_wall


def test_bunched_rollers_leave_no_roller_wide_hole():
    assert f.BEARING.bunched_gap < 2 * f.BEARING.r_max

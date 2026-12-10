"""The flat Soyombo. Its bearing and printability are checked with the whole catalogue's."""
import numpy as np
import pytest

from ulzy3d import SOYOMBO_FLAT
from ulzy3d import soyombo_flat as f
from ulzy3d.limits import DEFAULT_LIMITS


def centre_of_mass(part):
    v, t = part
    a, b, c = v[t].transpose(1, 0, 2)
    w = np.einsum("ij,ij->i", a, np.cross(b, c))
    return ((a + b + c) / 4 * w[:, None]).sum(0) / w.sum()


def test_spins_balanced_about_the_sun():
    body = SOYOMBO_FLAT.parts()[SOYOMBO_FLAT.part_names().index("body")]
    assert np.hypot(*centre_of_mass(body)[:2]) < 0.3


def test_names_match_the_solids():
    assert SOYOMBO_FLAT.part_names() == list(SOYOMBO_FLAT.solids())


def test_sun_is_a_hole():
    hole = f.Manifold.cylinder(20, f.BEARING.bore_r - 0.1).translate((0, 0, -5))
    assert all((hole ^ m).volume() < 1e-6 for m in SOYOMBO_FLAT.solids().values())
    assert f.BEARING.bore_r > f.R / 2


def test_flame_sun_and_moon_stand_apart_on_the_front():
    """Above the webs three islands, as in the emblem: flame, race, moon."""
    body = SOYOMBO_FLAT.solids()["body"]
    assert len(body.slice(f.WEB_H - 0.1).decompose()) == 1
    assert len(body.slice(f.WEB_H + 0.1).decompose()) == 3


def test_moon_horns_end_below_the_suns_centre():
    (_, _, _, top) = f.moon_section().bounds()
    assert -f.R / 3 < top < 0


def test_flame_has_three_tongues_the_middle_one_tallest():
    flame = f.flame_section()
    x0, y0, x1, y1 = flame.bounds()

    def tongues(y):
        return flame ^ f.CrossSection.square((100, 0.1)).translate((-50, y))
    side_tip = y0 + (f.BULB + 74) * f.FLAME_SCALE
    assert len(tongues(side_tip - 2).decompose()) == 3
    assert len(tongues(side_tip + 1).decompose()) == 1


def test_webs_are_strong_enough():
    assert f.WEB_H >= DEFAULT_LIMITS.load_z_wall
    assert 2 * min(f.WEB_MOON, f.WEB_FLAME) >= 5 * DEFAULT_LIMITS.min_xy_wall
    assert f.webs().volume() == pytest.approx(f.webs().slice(1.0).area() * f.WEB_H)

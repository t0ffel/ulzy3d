"""A meander cut into a ball: round its middle, or over the top of a dome."""
import math

import numpy as np
import pytest
from manifold3d import Manifold

from balls import BAND_WALL, cross, squares, toy_ball, wave
from ulzy3d.band import band_ground, band_ground_over, band_thin
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.ornaments import MEANDER

WALL = DEFAULT_LIMITS.min_xy_wall
R, N, BAND = 22.5, 6, MEANDER.ground()


def depth_at(cut, z):
    """mm, the cut's deepest at height z, on a ball of radius R."""
    p = np.vstack(cut.slice(z).to_polygons())
    return R - np.sqrt((p ** 2).sum(1) + z * z).min()


@pytest.mark.parametrize("depth", [0.4, 0.7, 1.2])
@pytest.mark.parametrize("z", [-4.4, -3.5, -2.0, 0.0, 2.0, 3.5])
def test_the_ground_is_as_deep_as_asked_at_every_height(depth, z):
    cut = band_ground(R, BAND, N, depth, 50.0, segments=192)
    assert depth_at(cut, z) == pytest.approx(depth, abs=0.015)


def test_the_band_runs_all_the_way_round_and_repeats():
    cut = band_ground(R, BAND, N, 0.7, 50.0, segments=192)
    assert len(cut.decompose()) == N
    turned = cut.rotate((0, 0, 360 / N))
    assert (cut - turned).volume() + (turned - cut).volume() < 0.01 * cut.volume()


def test_a_ground_that_runs_on_leaves_no_skin():
    """Cut tile by tile, a wall of nothing would stand between two."""
    ground = band_ground_over(15.0, wave(0.07).ground(), 6, 0.7, 50.0, segments=192)
    assert len(ground.decompose()) == 2             # above the wave and below it


def test_a_ground_that_runs_on_leaves_no_skin_right_round():
    ground = band_ground(R, wave(0.07).ground(), N, 0.7, 50.0, segments=192)
    assert len(ground.decompose()) == 2             # above and below


@pytest.mark.parametrize("cutter", [band_ground, band_ground_over])
@pytest.mark.parametrize("n, wall", [(6, 78.0), (2, 70.0)])     # the edge is 12.4 deg up at 6 repeats, 35 at 2
def test_walls_too_steep_to_reach_the_ground_are_refused(cutter, n, wall):
    with pytest.raises(ValueError, match="never reaches"):
        cutter(R, BAND, n, 0.7, wall, segments=96)


@pytest.mark.parametrize("cutter", [band_ground, band_ground_over])
@pytest.mark.parametrize("depth", [-0.5, R, 30.0])
def test_a_depth_no_ball_has_is_refused_by_name(cutter, depth):
    with pytest.raises(ValueError, match=f"depth.*{depth:g}"):
        cutter(R, BAND, N, depth, 50.0, segments=96)


def test_a_depth_of_nothing_cuts_nothing():
    """A way to ask for no band."""
    cut = band_ground(R, BAND, N, 0.0, 50.0, segments=192)
    assert (cut ^ Manifold.sphere(R, 192)).volume() < 0.01


def test_a_band_is_as_thin_as_its_thinnest_line():
    """The meander's lines and grooves are a cell wide: 1.278 mm at the band's edge."""
    wall = 1.278
    assert not band_thin(15.0, BAND, 6, wall - 0.01)
    errs = band_thin(15.0, BAND, 6, wall + 0.01)
    assert {e.split(":")[0] for e in errs} == {"line", "groove"}
    assert band_thin(15.0, BAND, 8, WALL)
    assert not band_thin(15.0, wave(0.07).ground(), 6, WALL)
    steep = band_thin(15.0, wave(0.1).ground(), 6, WALL)
    assert steep and all(e.startswith("groove") for e in steep)     # 1.03 mm at its crests


def test_band_is_raised_round_the_middle_of_the_ground_only():
    banded = toy_ball(cross(), inset=0.8, band=squares(), band_depth=0.4)
    a, cut = banded.assembled(), banded.features["band"]
    assert len(a["ground"].decompose()) == 1
    assert len(cut.decompose()) == 1                   # its ground runs on from period to period
    assert (cut ^ a["ink"]).volume() < 1e-6
    cell = 2 * math.pi * 12.0 / 24                    # mm of equator per cell
    plain = toy_ball(cross(), inset=0.8).assembled()
    taken = plain["ground"].volume() - a["ground"].volume()
    assert taken == pytest.approx(6 * 10 * cell ** 2 * 0.4, rel=0.15)   # 10 ground cells each
    _, _, z0, _, _, z1 = cut.bounding_box()
    assert 1.2 * cell < -z0 < z1 < 1.6 * cell         # lower walls laid back


def test_band_walls_do_not_overhang():
    """In the band, no face looks down steeper than its walls are laid back: BAND_WALL from
    flat."""
    banded = toy_ball(cross(), inset=0.8, band=squares(), band_depth=0.6)
    _, _, z0, _, _, z1 = banded.features["band"].bounding_box()
    mesh = banded.assembled()["ground"].to_mesh()
    v, t = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    keep = (size > 1e-6) & (tri[:, :, 2].min(1) > z0 - 0.01) & (tri[:, :, 2].max(1) < z1 + 0.01)
    nz = n[keep, 2] / size[keep]
    assert nz.min() >= -math.cos(math.radians(BAND_WALL)) - 0.02

"""The printability check sees what it should, and catches bad shapes. It is run on every
figure in checks/test_every_figure.py."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import Manifold, OpType

from ulzy3d import plate
from ulzy3d.chain import Chain
from ulzy3d.fidget import TwistFidget
from ulzy3d.joints import ScrewSlideJoint
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.ornaments import ORNAMENT1_SECTION
from ulzy3d.printcheck import check_piece, floating, mesh_overhangs, overhangs, problems
from printing import LAYER

B1 = Chain(ORNAMENT1_SECTION)      # with its box clasp


@pytest.fixture(scope="module")
def b1_overhangs():
    return dict(zip(B1.part_names(), B1.overhangs(LAYER)))


def spans(found, kind):
    return sorted({round(o.span, 2) for o in found if o.kind == kind})


def test_check_sees_cavity_roof_bridge(b1_overhangs):
    assert spans(b1_overhangs["box"], "bridge") == [pytest.approx(B1.clasp.CAV_W, abs=0.01)]


def test_check_sees_barb_cantilevers(b1_overhangs):
    assert spans(b1_overhangs["tongue"], "cantilever") == [pytest.approx(B1.clasp.BARB_H, abs=0.01)]


def test_check_sees_hinge_pin_and_hole(b1_overhangs):
    link = b1_overhangs["link0"]
    assert spans(link, "pin") == [pytest.approx(B1.SEG + 2 * B1.AXIAL_GAP, abs=0.01)]
    assert spans(link, "hole") == [pytest.approx(B1.PIN_HOLE_R, abs=0.01)]


# ------------------------------------------- the check catches bad shapes

def block(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def faces(m):
    return overhangs(plate.from_manifold(m), LAYER)


def wedge(deg):
    """A block with its +x side cut away by a plane leaning deg from vertical."""
    cut = Manifold.cube((12, 20, 30), True).rotate((0, deg, 0)).translate((10, 5, 0))
    return block(0, 10, 0, 10, 0, 10) - cut


def test_flags_long_cantilever():
    shelf = block(0, 5, 0, 5, 0, 4) + block(5, 10, 0, 5, 3, 4)  # 5 mm shelf in the air
    assert spans(faces(shelf), "cantilever") == [pytest.approx(5.0)]
    assert problems(faces(shelf))


def test_flags_long_bridge():
    arch = block(0, 30, 0, 5, 0, 4) - block(2, 28, -1, 6, -1, 3)  # 26 mm roof between two posts
    assert spans(faces(arch), "bridge") == [pytest.approx(26.0)]
    assert problems(faces(arch))


def test_flags_shallow_slope():
    found = faces(wedge(60))
    assert spans(found, "slope") == [pytest.approx(60.0)], [str(o) for o in found]
    assert problems(found)


def test_accepts_45_degree_slope():
    assert not problems(faces(wedge(45)))


def test_tells_pins_and_holes_from_slopes():
    """A pin across a gap, a hole through a wall: round, all the way down to flat."""
    post = block(0, 4, 0, 4, 0, 6)
    pin = (Manifold.cylinder(10, 0.8, 0.8, 64).rotate((-90, 0, 0)).translate((2, 0, 3))
           + block(0, 4, 10, 14, 0, 6))
    assert spans(faces(post + pin), "pin") == [pytest.approx(6.0, abs=0.01)]
    holed = post - Manifold.cylinder(6, 1.2, 1.2, 64).rotate((-90, 0, 0)).translate((2, -1, 3))
    found = faces(holed)
    assert spans(found, "hole") == [pytest.approx(1.2, abs=0.01)] and not problems(found)


# ------------------------------------------- ... and bad meshes


def cone(deg, z=0.0):
    """A cone frustum from z up, widening at deg from vertical."""
    h = 3.0
    return plate.from_manifold(
        Manifold.cylinder(h, 5.0, 5.0 + h * np.tan(np.radians(deg)), 256).translate((0, 0, z)))


def test_mesh_slope_is_measured_from_vertical():
    for deg in (30, 60):                      # it starts on the bed, and counts all the same
        (o,) = mesh_overhangs(cone(deg), LAYER)
        assert o.kind == "slope" and o.span == pytest.approx(deg, abs=0.1)
    assert not problems(mesh_overhangs(cone(44.9), LAYER))
    assert problems(mesh_overhangs(cone(46), LAYER))


def test_flags_flat_underside_of_a_mesh_but_not_the_bed():
    post = block(0, 5, 0, 5, 0, 4)
    assert not mesh_overhangs(plate.from_manifold(post), LAYER)
    (o,) = mesh_overhangs(plate.from_manifold(post + block(4, 10, 0, 5, 3, 4)), LAYER)
    assert o.kind == "cantilever" and o.span == pytest.approx(5) and o.z == pytest.approx(3)
    assert problems([o])


def test_short_flat_shelf_of_a_mesh_prints():
    """A ledge within max_cantilever of the wall below it, as the step of a roller."""
    post = block(0, 5, 0, 5, 0, 4)
    (o,) = mesh_overhangs(plate.from_manifold(post + block(4, 6, 0, 5, 3, 4)), LAYER)
    assert o.kind == "cantilever" and o.span == pytest.approx(1.0)
    assert not problems([o])


def test_flags_island_that_starts_in_mid_air():
    hook = block(0, 2, 0, 5, 0, 6) + block(0, 8, 0, 5, 5, 6) + block(6, 8, 0, 5, 2, 6)
    (o,) = floating(plate.from_manifold(hook), LAYER)     # its tip, long before the arm
    assert o.kind == "floating" and o.z == pytest.approx(2.1) and o.span == pytest.approx(10)
    assert problems([o])
    assert floating(cone(0, z=1.0), LAYER)                # a whole part off the bed


def test_refuses_a_mesh_that_is_no_solid():
    v, t = cone(0)
    with pytest.raises(ValueError, match="open"):
        floating((v, t[:-1]), LAYER)
    with pytest.raises(ValueError, match="inside out"):
        floating((v, t[:, ::-1]), LAYER)


# ------------------------------------------- the whole check

def fidget(profile):
    return TwistFidget("new", profile, ScrewSlideJoint(height=20.0, n_wedges=6))


def test_new_fidget_is_checked_with_no_code_of_its_own():
    assert not check_piece(fidget([(8, 0), (10, 6), (8, 12), (5, 20)]))
    bad = check_piece(fidget([(8, 0), (8, 8), (14, 10), (5, 20)]))     # a brim, ~70 deg
    assert set(bad) == {f"wedge{k}" for k in range(6)}
    assert all("slope" in p[0] for p in bad.values())


@pytest.mark.slow
def test_limits_decide():
    tight = replace(DEFAULT_LIMITS, max_bridge=1.0)
    assert any("bridge" in p for p in check_piece(B1, tight)["box"])
    mesh = fidget([(8, 0), (10, 6), (8, 12), (5, 20)])
    assert not check_piece(mesh)
    assert check_piece(mesh, replace(DEFAULT_LIMITS, max_slope_deg=10.0))


# ------------------------------------------- with supports

class Supported:
    """A ball on a small flat foot: its lower half overhangs, its upper half prints."""
    name = "supported"

    def __init__(self, supported_below=None, ledge=False):
        ball = Manifold.sphere(10, 96) ^ Manifold.cube((30, 30, 30), True).translate((0, 0, 6.5))
        if ledge:                            # a flat shelf high up, which supports do not reach
            ball += Manifold.cube((14, 4, 2)).translate((0, -2, 6))
        self.ball = ball.translate((0, 0, 8.5))     # foot 8.5 below the centre: ~58 deg there
        if supported_below is not None:
            self.supported_below = supported_below

    def part_names(self):
        return ["ball"]

    def parts(self):
        return [plate.from_manifold(self.ball)]


def test_supports_hold_what_lies_below_their_height():
    assert check_piece(Supported())                       # the lower dome overhangs
    assert not check_piece(Supported(supported_below=8.5))   # up to the equator: held
    assert check_piece(Supported(supported_below=1.0))    # not high enough: over 45 deg to 1.4 mm


def test_above_the_supports_everything_is_still_checked():
    (bad,) = check_piece(Supported(supported_below=8.5, ledge=True)).values()
    assert any("cantilever" in p for p in bad)


# ------------------------------------------------------------------ bridges between round walls

def test_a_ring_over_round_openings_is_all_bridges():
    """A bearing's cage: each worst point lies near the middle of its round opening, about as far
    from the whole wall, so which point of it is nearest is chance."""
    ring = lambda h: Manifold.cylinder(h, 19.4, 19.4, 160) - Manifold.cylinder(h, 16.3, 16.3, 160)
    opening = Manifold.cylinder(7.2, 3.235, 3.235, 64).translate((17.85, 0, 0))
    cage = ring(8.0) - Manifold.batch_boolean(
        [opening.rotate((0, 0, k * 360 / 14)) for k in range(14)], OpType.Add)
    found = [o for o in overhangs(plate.from_manifold(cage)) if o.kind != "slope"]
    assert [o.kind for o in found] == ["bridge"] * 14
    assert all(6.0 < o.span < 6.8 for o in found)


def test_a_slab_in_a_corner_of_two_walls_is_no_bridge():
    walls = (Manifold.cube((10, 1, 5)).translate((1.5, 0, 0)) + Manifold.cube((1, 10, 5)).translate((0, 1.5, 0)))
    part = walls + Manifold.cube((8, 8, 1)).translate((0, 0, 5))
    found = overhangs(plate.from_manifold(part))
    assert [o.kind for o in found if o.kind != "slope"] == ["cantilever"]

"""The ball's steps: a sphere, a sign projected through a chart, a screw, the seam. Built one
step at a time, they give what ScrewBall gives."""
import math

import numpy as np
import pytest
from manifold3d import CrossSection

from ulzy3d.ball import Orthographic, Screw, Sphere, Stereographic, carry, project
from ulzy3d.screwball import ScrewBall


def cross():
    """A toy ornament: a plus sign, one piece, its ground one piece with the hoop."""
    arm = CrossSection.square((1.6, 0.3), center=True)
    return arm + arm.rotate(90)


def ringed_cut():
    ring = CrossSection.circle(1.0, 96) - CrossSection.circle(0.6, 96)
    return ring - CrossSection.square((0.2, 3), center=True).translate((0, 1.5))


TOY = ScrewBall("toy", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60, segments=96)
SWEPT = ScrewBall("s", ringed_cut(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                  segments=96, inset=0.8, rings=(0.6, 1.0), sweep=0.3)


def stepwise(b: ScrewBall):
    return carry(project(b.ink, Orthographic(b.steep), Sphere(b.radius, b.foot_r, b.segments),
                         b.inset * b.radius),
                 Screw.through(Sphere(b.radius, b.foot_r), b.twist, b.divisions),
                 b.gap, b.sweep, b.wall)


def test_seam_sections_are_screwballs():  # TOY and SWEPT built both ways
    for b in (TOY, SWEPT):
        s = stepwise(b)
        for k in ("ink", "hole", "ground"):
            assert s.sections[k].area() == b.sections[k].area()
            assert s.sections[k].num_vert() == b.sections[k].num_vert()
            assert all(np.array_equal(p, q) for p, q in
                       zip(s.sections[k].to_polygons(), b.sections[k].to_polygons()))
        assert s.lattice == b.lattice


def test_seam_sides_are_screwballs():
    s = stepwise(TOY)
    assert s.top.sphere.solid().volume() == TOY.ball.volume()
    assert s.inside().volume() == (TOY.ball ^ TOY._extruded(TOY.sections["ink"])).volume()
    assert s.outside().volume() == (TOY.ball - TOY._extruded(TOY.sections["hole"])).volume()
    assert s.top.sphere.supported_below == TOY.supported_below


def test_stereographic_keeps_the_edge_and_has_a_limit_at_the_centre():
    f = lambda r: Stereographic().radial(np.asarray(r, float), 18.81, 22.5)  # noqa: E731
    assert f([18.81])[0] == pytest.approx(18.81, abs=1e-9)
    assert np.isfinite(f([0.0])[0]) and f([0.0])[0] == 0.0
    assert f([1e-6])[0] / 1e-6 == pytest.approx(
        22.5 / (18.81 / (2 * math.tan(math.asin(18.81 / 22.5) / 2))), rel=1e-4)
    assert np.all(np.diff(f(np.linspace(0, 18.81, 50))) > 0)


def test_screw_through_matches_screwball():
    s = Screw.through(Sphere(12.0, 5.0), 60.0)
    assert s.rate == TOY.rate and s.turned(3.0) == TOY.turned(3.0)
    z = np.linspace(-13.0, 13.0, 100001)
    assert np.array_equal(s.turned(z), TOY.turned(z))

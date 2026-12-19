"""The ball's steps: a sphere, a sign projected through a chart, a screw, the seam, its parts.
ScrewBall is now composed of these, so comparing them with it proves nothing: the golden mesh
hashes (test_golden.py) are what hold the composition to the ball as it was. These check what
each step is on its own."""
import math

import numpy as np
import pytest
from manifold3d import CrossSection, Manifold

from ulzy3d.ball import (REACH, BallFigure, Orthographic, Part, Screw, Sphere, Stereographic,
                         carry, project)


def cross():
    """A toy ornament: a plus sign, one piece, its ground one piece with the hoop."""
    arm = CrossSection.square((1.6, 0.3), center=True)
    return arm + arm.rotate(90)


def toy_seam(chart=Orthographic()):
    sphere = Sphere(12.0, 5.0, 96)
    return carry(project(cross(), chart, sphere, 0.92 * 12.0),
                 Screw.through(sphere, 60.0, 60), 0.2)


def test_seam_parts_lie_each_on_its_side_and_fill_the_ball_but_the_gap():
    s = toy_seam()
    ink, ground = s.part("ink"), s.part("ground")
    a, b = ink.solid(), ground.solid()
    ball = s.top.sphere.solid().volume()
    assert (a ^ b).volume() < 1e-6
    assert (a - ink.side).volume() < 1e-6
    assert (b - ground.side).volume() < 0.01    # the sphere's facets and the section's circle
    assert 0 < ball - a.volume() - b.volume() < 0.05 * ball
    with pytest.raises(ValueError, match="hoop"):
        s.part("hoop")


def test_part_refuses_an_addition_outside_its_side():
    side = Manifold.cube((2, 2, 2))
    p = Part("probe", side, side)
    with pytest.raises(ValueError, match="'probe'"):
        p.add(Manifold.cube((3, 3, 3)))


def test_part_applies_adds_then_cuts_in_order():
    a = Manifold.cube((2, 2, 2)); b = Manifold.cube((1, 1, 1))  # noqa: E702
    assert Part("p", a, a).cut(b).add(b).solid().volume() == pytest.approx(7.0)  # adds first


def test_stereographic_keeps_the_edge_and_has_a_limit_at_the_centre():
    f = lambda r: Stereographic().radial(np.asarray(r, float), 18.81, 22.5)  # noqa: E731
    assert f([18.81])[0] == pytest.approx(18.81, abs=1e-9)
    assert np.isfinite(f([0.0])[0]) and f([0.0])[0] == 0.0
    assert f([1e-6])[0] / 1e-6 == pytest.approx(
        22.5 / (18.81 / (2 * math.tan(math.asin(18.81 / 22.5) / 2))), rel=1e-4)
    assert np.all(np.diff(f(np.linspace(0, 18.81, 50))) > 0)


def test_stereographic_scalars_are_plain_floats():
    s = toy_seam(Stereographic())
    assert type(s.lattice.wall_r) is float and type(s.top.seam_r(0.5)) is float
    assert s.lattice.wall_r == pytest.approx(0.92 * 12.0 + 0.5)       # the edge stays


def test_screw_through_turns_by_the_twist_over_the_sphere():
    s = Screw.through(Sphere(12.0, 5.0), 60.0)
    assert s.rate == 60.0 / 24.0
    assert (s.start, s.height) == (-12.0 - REACH, 2 * (12.0 + REACH))
    assert s.turned(-12.0) == pytest.approx(s.rate * REACH)
    assert s.turned(12.0) - s.turned(-12.0) == pytest.approx(60.0)


def test_figure_makes_its_parts_when_first_asked_for_and_once():
    s, made = toy_seam(), []

    def make():
        made.append(1)
        return [s.part("ink"), s.part("ground")], {"none": Manifold()}
    fig = BallFigure("toy", s.top.sphere, s.top, s.screw, s, make)
    assert fig.seam.sections and not made
    assert fig.part_names() == ["ink", "ground"] and list(fig.features) == ["none"]
    fig.assembled()
    fig.members
    assert made == [1]

"""Chain itself: sizing, ring model, building. What every bracelet must pass is in
checks/test_every_chain.py."""
import math

import pytest

from ulzy3d.chain import Chain
from ulzy3d.clasps import BoxClasp, LatchClasp, ToggleClasp
from ulzy3d.joints.solids import gap, is_solid, overlap
from ulzy3d.ornaments import ORNAMENT1_SECTION, ORNAMENT2_HALF, ORNAMENT2_SECTION
from printing import MIN_GAP

MEANDER = Chain(ORNAMENT1_SECTION)
SPIRALS = Chain(ORNAMENT2_SECTION, links=7, clasp=LatchClasp)


def test_derived_constants_follow_subclass_overrides():
    class Thick(Chain):
        T = 4.0
    c = Thick(MEANDER.SECTION)
    assert c.ZC == pytest.approx(c.T / 2), "hinge axis stays at old mid-thickness"


def test_clasp_is_pluggable_and_sizes_the_chain():
    """Same section, different clasps: the links absorb the clasp's length."""
    chains = [Chain(MEANDER.SECTION, clasp=k) for k in (BoxClasp, ToggleClasp, LatchClasp)]
    for c in chains:
        assert c.inner_fit() == pytest.approx(chains[0].inner_fit(), abs=1.0)
        assert c.closed_length() == pytest.approx(c.LINKS * c.PITCH + c.CLASP_SPAN)
    assert chains[1].L > chains[0].L, "shorter clasp, longer links"


def test_ring_model_matches_regular_polygon():
    """All sides equal: the ring is a regular polygon around the wrist circle."""
    n, s = MEANDER.SEGMENTS, 25.0
    apothem = s / (2 * math.tan(math.pi / n))
    assert MEANDER.inner_fit([s] * n) == pytest.approx(2 * math.pi * (apothem - MEANDER.T / 2))
    assert MEANDER.hinge_turns() and sum(MEANDER.hinge_turns()) == pytest.approx(360)


@pytest.mark.parametrize("sides", [[17.8] * 10 + [22.3], [32.5] * 6 + [15.9],
                                   [10.0] * 4 + [35.0]])  # last: centre outside the ring
def test_ring_closes_with_every_side_its_length(sides):
    pts = Chain._ring(sides)
    for i, s in enumerate(sides):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(s)


def test_odd_clasp_fits_less_than_regular():
    """Same perimeter, one side longer or shorter: the wrist circle shrinks."""
    n, s = SPIRALS.SEGMENTS, 18.0
    regular = SPIRALS.inner_fit([s] * n)
    for d in (5.0, -5.0):
        sides = [s - d / (n - 1)] * (n - 1) + [s + d]
        assert SPIRALS.inner_fit(sides) < regular - 0.1


@pytest.mark.parametrize("mirror_odd", [False, True])
def test_equal_links_are_built_once_and_placed_on_their_hinges(mirror_odd):
    built = []

    class Counting(Chain):
        def link(self, xc_left, mirror=False):
            built.append(mirror)
            return super().link(xc_left, mirror)
    section, clasp = (ORNAMENT2_HALF, LatchClasp) if mirror_odd else (MEANDER.SECTION, BoxClasp)
    c = Counting(section, links=6, mirror_odd=mirror_odd, clasp=clasp)
    links = c.build()[1:-1]
    assert built == ([False, True] if mirror_odd else [False])
    for i in (2, 3):                          # copies sit where a link built in place would
        direct = Chain.link(c, c.hinge_axes()[i], mirror=mirror_odd and i % 2 == 1)
        assert links[i].volume() == pytest.approx(direct.volume())
        assert overlap(links[i], direct) == pytest.approx(direct.volume())


def test_mirror_odd_and_split_hinge_column():
    """Chain still supports alternating mirrored half-links whose shared middle stem
    leaves an open bottom channel (row 7 of ORNAMENT2_HALF)."""
    half = Chain(ORNAMENT2_HALF, name="half", links=6, mirror_odd=True, clasp=LatchClasp)
    plain, flipped = half.tile(), half.tile(mirror=True)
    assert (plain - flipped).volume() > 1, "mirror changed nothing"
    back = flipped.mirror((1, 0, 0)).translate((half.L, 0, 0))   # about x = L / 2
    assert (plain - back).volume() < 1e-6 and (back - plain).volume() < 1e-6
    ps = half.build()[:3]  # catch, even link, odd mirrored link (open row-7 joint)
    assert all(is_solid(p) for p in ps)
    for p, q in zip(ps, ps[1:]):
        assert overlap(p, q) < 1e-6 and gap(p, q) >= MIN_GAP - 1e-6

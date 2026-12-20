"""ScrewLattice, a twisted extrusion against its outside, and `narrow`, which finds what is thinner
than a wall in its sections."""
import math

import pytest
from manifold3d import CrossSection

from ulzy3d.joints import ScrewLattice
from ulzy3d.joints.lattice import _thickest, narrow


def test_lattice_gap_is_widened_for_the_helix():
    j = ScrewLattice(rate=2.0, gap=0.2, wall_r=10.0)
    assert j.helix_deg(10.0) == pytest.approx(math.degrees(math.atan(math.radians(2.0) * 10)))
    assert j.xy_gap * math.cos(math.radians(j.helix_deg(10.0))) == pytest.approx(0.2)
    assert ScrewLattice(rate=0.0, gap=0.2).xy_gap == pytest.approx(0.2)


def test_lattice_invariants_catch_steep_helix_and_small_gap():
    assert not ScrewLattice(rate=2.0, gap=0.2, wall_r=10.0).check_invariants()
    assert any("helix" in e for e in ScrewLattice(rate=6.0, wall_r=10.0).check_invariants())
    assert any("gap" in e for e in ScrewLattice(gap=0.1).check_invariants())


def test_narrow_finds_a_neck():
    wide = CrossSection.square((10, 4))
    necked = wide + CrossSection.square((3, 1.0)).translate((10, 1.5)) \
        + CrossSection.square((10, 4)).translate((13, 0))
    assert not narrow(wide, 1.2)
    assert narrow(necked, 1.2)
    assert not narrow(necked, 0.8)


def test_narrow_finds_a_free_end_but_not_a_corner():
    """A strip that ends, narrower than a wall, does not fall in two when thinned: it only gets
    shorter. Opened, it is lost whole; a corner loses a cusp, which is passed down to 40 deg."""
    block = CrossSection.square((10, 4))
    def stub(w, h):
        return block + CrossSection.square((w, h)).translate((5 - w / 2, 4))
    def tip(deg):
        return CrossSection([[(0, 0), (10, 0), (5, 5 / math.tan(math.radians(deg) / 2))]])
    assert not narrow(block, 1.6) and not narrow(stub(2.0, 5), 1.6)
    assert not narrow(tip(50), 1.6) and not narrow(tip(60), 1.6)
    for cs in (stub(0.6, 5), stub(1.5, 6), tip(30)):
        errs = narrow(cs, 1.6)
        assert errs and "free end" in errs[0], errs
    assert not narrow(stub(0.6, 5), 0.5)
    assert not narrow(tip(30), 1.6, corner=25)


def test_a_hair_on_an_outline_is_not_taken_for_thickness():
    """A cusp cut from the naslakh ball's ground, a hair 1 um long at its tip. Clipper turns the
    hair inside out when the outline is drawn in, into area outside it: read as thickness, 0.36 mm
    came out 0.88, a disc larger than the whole cusp."""
    cusp = [(-9.974113, -6.910483), (-10.061789, -6.964509), (-9.400643, -6.896266),
            (-8.935641, -7.371166), (-8.936068, -7.369909), (-8.935636, -7.371171),
            (-8.935633, -7.371174), (-9.099102, -6.886792), (-9.230342, -6.487840),
            (-9.377217, -6.566925), (-9.577840, -6.678560), (-9.776830, -6.793050)]
    bare = cusp[:4] + cusp[7:]
    want = _thickest(CrossSection([bare]), 0.765)
    assert 0.3 < want < 0.4
    assert _thickest(CrossSection([cusp]), 0.765) == pytest.approx(want, abs=0.01)

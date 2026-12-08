"""Printability without a printer: overhangs and bridges of the flat-printed pieces."""
import math

import pytest
from build123d import Box, Cylinder, Pos, Rot

from buryad.bracelets import BRACELETS
from buryad.printcheck import overhangs
from printing import LAYER

B1 = BRACELETS["bracelet1"]

MAX_SLOPE_DEG = 45.0    # sloped faces: at most this far from vertical without support
MAX_BRIDGE = 15.0       # mm, PLA with part cooling bridges this cleanly
MAX_CANTILEVER = 1.5    # mm, flat overhang held on one side (~4 line widths) before it droops
MAX_HOLE_R = 3.0        # mm, horizontal holes up to ~6 mm across need no support


def problems(found):
    limits = {"bridge": MAX_BRIDGE, "pin": MAX_BRIDGE, "cantilever": MAX_CANTILEVER,
              "hole": MAX_HOLE_R, "slope": MAX_SLOPE_DEG + 0.01}
    return [str(o) for o in found if not o.span <= limits.get(o.kind, -1)]  # 'other' always fails


@pytest.fixture(scope="module")
def pieces(b):
    return b.build()


def test_overhangs_are_printable(b, pieces):
    bad = {name: problems(overhangs(p, LAYER)) for name, p in zip(b.piece_names(), pieces)}
    assert not any(bad.values()), {k: v for k, v in bad.items() if v}


@pytest.fixture(scope="module")
def b1_overhangs():
    return {name: overhangs(p, LAYER) for name, p in zip(B1.piece_names(), B1.build())}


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

def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def test_flags_long_cantilever():
    shelf = box(0, 5, 0, 5, 0, 4) + box(5, 10, 0, 5, 3, 4)  # 5 mm shelf in the air
    assert spans(overhangs(shelf, LAYER), "cantilever") == [pytest.approx(5.0)]
    assert problems(overhangs(shelf, LAYER))


def test_flags_long_bridge():
    arch = box(0, 30, 0, 5, 0, 4) - box(2, 28, -1, 6, -1, 3)  # 26 mm roof between two posts
    assert spans(overhangs(arch, LAYER), "bridge") == [pytest.approx(26.0)]
    assert problems(overhangs(arch, LAYER))


def wedge(deg):
    """Block whose +x side overhangs outward, deg from vertical."""
    return box(0, 10, 0, 10, 0, 10) - Pos(10, 5, 0) * Rot(0, deg, 0) * Box(12, 20, 30)


def test_slope_is_measured_from_vertical():
    for deg in (30, 60):
        assert spans(overhangs(wedge(deg), LAYER), "slope") == [pytest.approx(deg)]


def test_flags_shallow_slope():
    assert problems(overhangs(wedge(60), LAYER))
    assert not problems(overhangs(wedge(30), LAYER))


def test_trimmed_knuckle_is_a_slope_not_a_pin():
    """A horizontal cylinder cut off by the bed is judged by its steepest printed
    point; its true bottom in the air makes it a pin."""
    knuckle = Pos(0, 0, 1.8) * Rot(90, 0, 0) * Cylinder(2.35, 5) & box(-3, 3, -3, 3, 0, 3.6)
    found = overhangs(knuckle, LAYER)
    assert {o.kind for o in found} == {"slope"}  # one face each side of the seam
    assert max(o.span for o in found) == pytest.approx(math.degrees(math.asin(1.6 / 2.35)))
    rod = Pos(0, 0, 3) * Rot(90, 0, 0) * Cylinder(1, 5)
    assert [o.kind for o in overhangs(rod, LAYER)] == ["pin"]

"""Clasps on their own. The mechanics of every bracelet's clasp are in checks/test_every_clasp.py."""
import pytest

from ulzy3d.chain import Chain
from ulzy3d.clasps import BoxClasp, Frame, LatchClasp, ToggleClasp
from ulzy3d.joints import RevoluteHinge
from ulzy3d.joints.solids import bounds, is_solid
from ulzy3d.ornaments import ORNAMENT1_SECTION


@pytest.mark.parametrize("kind", [BoxClasp, ToggleClasp, LatchClasp])
def test_clasp_needs_only_a_frame(kind):
    """No chain: a hand-made Frame gives a complete clasp, as long as its class says."""
    frame = Frame(W=15.0, MODULE=3.0, SECTION=("###", "#.#", "#.#", "#.#", "###"),
                  hinge=RevoluteHinge(), CHAMFER=0.3, BED_CHAMFER=0.2)
    k = kind(frame)
    start, end = k.start(0.0), k.end(0.0)
    assert is_solid(start) and is_solid(end)
    assert -bounds(start)[0] == pytest.approx(kind.length(), abs=1e-3)


def test_box_derived_constants_follow_subclass_overrides():
    class LongBox(BoxClasp):
        BOX_LEN = 20.0
    c = Chain(ORNAMENT1_SECTION, clasp=LongBox).clasp
    assert c.CAV_L == pytest.approx(c.BOX_LEN - c.END_WALL), "clasp cavity ignores BOX_LEN"
    assert c.BARB_X == pytest.approx(c.TONGUE_L - 0.4 - c.BARB_LEN)
    assert c.WIN_Z[1] == c.CAV_TOP

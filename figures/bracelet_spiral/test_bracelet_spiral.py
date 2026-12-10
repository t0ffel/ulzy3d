import pytest

from figures.bracelet_spiral.model import PIECE
from ulzy3d.clasps import LatchClasp
from ulzy3d.grid import framed
from ulzy3d.ornaments import ORNAMENT2


def test_clasp():
    assert isinstance(PIECE.clasp, LatchClasp)


def test_preserves_unbroken_twin_spiral_channel():
    """Full paired spirals of ornament #2, keeping row 7's continuous
    bottom channel unbroken underneath the thin central stem (column 7)."""
    assert PIECE.SECTION == framed(ORNAMENT2)
    assert PIECE.SECTION[7] == "#" + "." * 13 + "#"
    assert all(PIECE.SECTION[r][7] == "#" for r in range(7))


def test_twin_spirals_dominate_hinge_mass():
    """Full twin-spiral links cut the solid hinge-divider share below a quarter
    of each link pitch (was ~48% with half-period links)."""
    openwork = (PIECE.NCOLS - 2) * PIECE.MODULE
    solid = PIECE.PITCH - openwork
    assert solid == pytest.approx(PIECE.KNUCKLE_R + PIECE.D + PIECE.HINGE_WALL, abs=0.05)
    assert openwork > 3.0 * solid

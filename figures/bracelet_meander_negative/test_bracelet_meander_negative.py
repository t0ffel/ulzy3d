"""The negative against the positive it is cut from, with a box clasp as bracelet_meander has."""
import pytest

from figures.bracelet_meander_negative.model import PIECE
from ulzy3d.chain import Chain
from ulzy3d.clasps import BoxClasp, ToggleClasp
from ulzy3d.grid import negative
from ulzy3d.ornaments import ORNAMENT1_SECTION

POSITIVE = Chain(ORNAMENT1_SECTION, clasp=BoxClasp)


def test_clasp():
    assert isinstance(PIECE.clasp, ToggleClasp)


def test_is_the_background_of_the_positive():
    assert PIECE.SECTION == negative(POSITIVE.SECTION)


def test_same_fit_as_the_positive():
    """Same wrist fit; this one is longer, since its short clasp flattens the ring less than
    a link-long box."""
    assert PIECE.inner_fit() == pytest.approx(POSITIVE.inner_fit(), abs=0.5)
    assert PIECE.closed_length() > POSITIVE.closed_length()


def test_is_lighter_than_the_positive():
    """The negative uses less material, overall and per mm of link (its shorter toggle clasp
    makes its links, and so its strokes, bigger, and the ring longer: a short clasp flattens
    it less)."""
    p1, p2 = POSITIVE.build(), PIECE.build()
    assert sum(p.volume() for p in p2) < sum(p.volume() for p in p1)
    v1, v2 = (sum(p.volume() for p in ps[1:-1]) / (b.LINKS * b.L)
              for b, ps in ((POSITIVE, p1), (PIECE, p2)))
    assert v2 < 0.95 * v1

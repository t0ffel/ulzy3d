"""The mantra's syllables as drawn: all there, in order, and of lines that print."""
import pytest
from manifold3d import JoinType

from figures.soyombo_mantra.letters import SYLLABLES, UNDER
from ulzy3d.flat.solids import LINE


def test_six_in_reading_order():
    names = ["1_om", "2_ma", "3_ni", "4_pa", "5_dme", "6_hum"]
    assert [s.name for s in SYLLABLES] == names
    assert [s.name for s in UNDER] == [f"{n}_latin" for n in names]


@pytest.mark.parametrize("s, high", [(s, 10.4) for s in SYLLABLES] + [(s, 3.4) for s in UNDER],
                         ids=lambda x: getattr(x, "name", ""))
def test_prints_raised(s, high):
    g = s.place(*s.on_ring(high / 2))
    x0, y0, x1, y1 = g.bounds()
    assert s.check() == [] and -high / 2 - 0.01 < y0 and y1 < high / 2 + 0.01 and x1 - x0 <= 10.6
    wide = g.offset(-LINE / 2, JoinType.Round, 2, 32).offset(LINE / 2 + 0.01, JoinType.Round, 2, 32)
    assert (g - wide).area() < 0.015 * g.area()


@pytest.mark.parametrize("which", [SYLLABLES, UNDER], ids=["tibetan", "latin"])
def test_all_at_one_size(which):
    """Set as one line of type: one circle for all."""
    assert len({s.marks["ring"].r for s in which}) == 1

from figures.bracelet_meander.model import PIECE
from ulzy3d.clasps import BoxClasp


def test_clasp():
    assert isinstance(PIECE.clasp, BoxClasp)


def test_section_is_framed():
    s = PIECE.SECTION
    assert set(s[0]) == {"#"} and set(s[-1]) == {"#"}
    assert all(row[0] == "#" and row[-1] == "#" for row in s)

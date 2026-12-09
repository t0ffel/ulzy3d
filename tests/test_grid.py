"""Ornament grids and bracelet sections: pure data, no CAD."""
from collections import Counter

import pytest

from buryad.bracelets import BRACELETS
from buryad.grid import col_runs, connected, framed, rects
from buryad.ornaments import ORNAMENT2, ORNAMENT2_HALF
from conftest import cells

B1, B2, B3 = (BRACELETS[n] for n in ("bracelet1", "bracelet2", "bracelet3"))


@pytest.mark.parametrize("grid", [
    B1.SECTION,
    B2.SECTION,
    B3.SECTION,
    ["#"],
    ["###", "###"],
    ["...", "..."],
    ["#.#", "###", "#.#"],
])
def test_rects_cover_solid_cells_exactly(grid):
    covered = Counter()
    for k, h, col, n in rects(grid):
        for r in range(k, k + h):
            for c in range(col, col + n):
                covered[(r, c)] += 1
    assert set(covered) == cells(grid)
    assert all(v == 1 for v in covered.values()), "rectangles overlap"


def test_section_is_one_connected_piece(b):
    solid = cells(b.SECTION)
    seen, stack = set(), [next(iter(solid))]
    while stack:
        k, j = stack.pop()
        if (k, j) in seen:
            continue
        seen.add((k, j))
        stack += [p for p in ((k + 1, j), (k - 1, j), (k, j + 1), (k, j - 1)) if p in solid]
    assert seen == solid, "openwork section would fall apart"


def test_hinge_columns_are_solid(b):
    """Knuckles attach along the first and last column of every link."""
    assert all(row[0] == "#" and row[-1] == "#" for row in b.SECTION)


def test_bracelet1_section_is_framed():
    s = B1.SECTION
    assert set(s[0]) == {"#"} and set(s[-1]) == {"#"}
    assert all(row[0] == "#" and row[-1] == "#" for row in s)


def test_bracelet2_is_the_background_of_bracelet1():
    """bracelet2's solid = bracelet1's cut-through cells inside its frame, nothing else."""
    s1, s2 = B1.SECTION, B2.SECTION
    inside = {(k, j) for k in range(1, len(s1) - 1) for j in range(1, len(s1[0]) - 1)}
    assert {(k + 1, j + 1) for k, j in cells(s2)} == cells(s1, ".") & inside
    assert {(k + 1, j + 1) for k, j in cells(s2, ".")} == cells(s1) & inside


def test_bracelet3_preserves_unbroken_twin_spiral_channel():
    """bracelet3 uses full paired spirals of ornament #2, keeping row 7's continuous
    bottom channel unbroken underneath the thin central stem (column 7)."""
    assert B3.SECTION == framed(ORNAMENT2)
    assert B3.SECTION[7] == "#" + "." * 13 + "#"
    assert all(B3.SECTION[r][7] == "#" for r in range(7))


def test_ornament2_mirrored_halves_rebuild_ornament2_exactly():
    """ORNAMENT2_HALF keeps row 7 open, so pairing it with its mirror rebuilds
    ORNAMENT2 with no closed-cell exception."""
    period = [a + b[::-1][1:] for a, b in zip(ORNAMENT2_HALF, ORNAMENT2_HALF)]
    assert [r[:-1] for r in period] == ORNAMENT2
    assert col_runs([r[-1] for r in ORNAMENT2_HALF]) == [(0, 7), (8, 1)]
    assert connected(B1.SECTION, drop={(r, B1.NCOLS - 1) for r in range(2, 5)})
    assert not connected(B2.SECTION, drop={(r, B2.NCOLS - 1) for r in range(1, 4)})

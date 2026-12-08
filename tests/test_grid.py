"""Ornament grids and bracelet sections: pure data, no CAD."""
from collections import Counter

import pytest

from buryad.bracelets import BRACELETS
from buryad.grid import rects
from conftest import cells

B1, B2 = BRACELETS["bracelet1"], BRACELETS["bracelet2"]


@pytest.mark.parametrize("grid", [
    B1.SECTION,
    B2.SECTION,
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

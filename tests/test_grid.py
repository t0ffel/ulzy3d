"""Ornament grids: pure data, no CAD."""
from collections import Counter

import pytest

from ulzy3d.grid import col_runs, connected, negative, rects
from ulzy3d.ornaments import ORNAMENT1_SECTION, ORNAMENT2, ORNAMENT2_HALF, ORNAMENT2_SECTION

NEGATIVE = negative(ORNAMENT1_SECTION)


def cells(grid, ch="#"):
    return {(k, j) for k, row in enumerate(grid) for j, c in enumerate(row) if c == ch}


@pytest.mark.parametrize("grid", [
    ORNAMENT1_SECTION,
    NEGATIVE,
    ORNAMENT2_SECTION,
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


def test_ornament2_mirrored_halves_rebuild_ornament2_exactly():
    """ORNAMENT2_HALF keeps row 7 open, so pairing it with its mirror rebuilds
    ORNAMENT2 with no closed-cell exception."""
    period = [a + b[::-1][1:] for a, b in zip(ORNAMENT2_HALF, ORNAMENT2_HALF)]
    assert [r[:-1] for r in period] == ORNAMENT2
    assert col_runs([r[-1] for r in ORNAMENT2_HALF]) == [(0, 7), (8, 1)]
    assert connected(ORNAMENT1_SECTION, drop={(r, len(ORNAMENT1_SECTION[0]) - 1) for r in range(2, 5)})
    assert not connected(NEGATIVE, drop={(r, len(NEGATIVE[0]) - 1) for r in range(1, 4)})


def test_negative_is_the_background_inside_the_frame():
    """Its solid = the section's cut-through cells inside its frame, nothing else."""
    s = ORNAMENT1_SECTION
    inside = {(k, j) for k in range(1, len(s) - 1) for j in range(1, len(s[0]) - 1)}
    assert {(k + 1, j + 1) for k, j in cells(NEGATIVE)} == cells(s, ".") & inside
    assert {(k + 1, j + 1) for k, j in cells(NEGATIVE, ".")} == cells(s) & inside


@pytest.mark.parametrize("solid, whole", [
    (["#.#", "###"], True), (["#.#", "#.#"], False), (["#.", ".#"], False), (["..."], False)])
def test_connected(solid, whole):
    assert connected(solid) == whole

"""Tests for bracelet2: negative of bracelet1's ornament, same size, hinges and clasp."""
import subprocess
import sys
from collections import Counter

import pytest
from build123d import Pos, Rot

import bracelet1 as b1
import bracelet2 as b2
from tests.test_bracelet1 import BEND_DEG, MIN_GAP, ROOT, bodies, cells, read_stl


def interior(grid):
    return {(k, j) for k in range(1, len(grid) - 1) for j in range(1, len(grid[0]) - 1)}


def test_section_is_negative_of_bracelet1():
    inside = interior(b1.SECTION)
    assert cells(b2.SECTION) & inside == cells(b1.SECTION, ".") & inside
    assert cells(b2.SECTION, ".") == cells(b1.SECTION) & inside


def test_negative_is_an_involution():
    assert b2.negative(b2.SECTION) == b1.SECTION


def test_same_grid_and_frame():
    assert len(b2.SECTION) == b1.NROWS and {len(r) for r in b2.SECTION} == {b1.NCOLS}
    assert set(b2.SECTION[0]) == {"#"} and set(b2.SECTION[-1]) == {"#"}
    assert all(row[0] == "#" and row[-1] == "#" for row in b2.SECTION)


def test_section_is_one_connected_piece():
    solid = cells(b2.SECTION)
    seen, stack = set(), [next(iter(solid))]
    while stack:
        k, j = stack.pop()
        if (k, j) in seen:
            continue
        seen.add((k, j))
        stack += [p for p in ((k + 1, j), (k - 1, j), (k, j + 1), (k, j - 1)) if p in solid]
    assert seen == solid, "openwork section would fall apart"


@pytest.fixture(scope="module")
def pieces():
    return b2.build()


@pytest.fixture(scope="module")
def ref():
    return b1.build()


def test_same_size_and_clasp_as_bracelet1(pieces, ref):
    assert len(pieces) == len(ref) == b1.LINKS + 2
    for p, q in zip(pieces, ref):
        assert p.bounding_box().size == pytest.approx(q.bounding_box().size, abs=1e-6)
    for i in (0, -1):  # box and tongue are identical
        assert (pieces[i] - ref[i]).volume < 1e-6 and (ref[i] - pieces[i]).volume < 1e-6


def test_links_differ_from_bracelet1(pieces, ref):
    for p, q in zip(pieces[1:-1], ref[1:-1]):
        assert (p - q).volume > 1.0 and (q - p).volume > 1.0


def test_each_piece_is_one_valid_solid(pieces):
    for i, p in enumerate(pieces):
        assert p.is_valid, i
        assert len(p.solids()) == 1, i


def test_neighbours_have_print_clearance(pieces):
    for i, (p, q) in enumerate(zip(pieces, pieces[1:])):
        assert (p & q).volume < 1e-6, f"pieces {i},{i + 1} overlap"
        assert p.distance_to(q) >= MIN_GAP - 1e-6, f"pieces {i},{i + 1} would fuse"


@pytest.mark.parametrize("angle", [BEND_DEG + 5, -(BEND_DEG + 5)])
def test_hinges_bend_enough_to_close_ring(pieces, angle):
    xs = [-b1.D] + [i * b1.PITCH + b1.L + b1.D for i in range(b1.LINKS)]
    for i, xc in enumerate(xs):
        turn = Pos(xc, 0, b1.ZC) * Rot(0, angle, 0) * Pos(-xc, 0, -b1.ZC)
        assert (pieces[i] & (turn * pieces[i + 1])).volume < 1e-6, f"hinge {i} jams"


def test_script_exports_printable_files(tmp_path):
    out = tmp_path / "bracelet"
    subprocess.run([sys.executable, str(ROOT / "bracelet2.py"), "--no-show", "--out", str(out)],
                   check=True, cwd=tmp_path, capture_output=True, timeout=600)
    assert out.with_suffix(".step").stat().st_size > 0
    tris = read_stl(out.with_suffix(".stl"))
    edges = Counter((t[i], t[(i + 1) % 3]) for t in tris for i in range(3))
    unmatched = [e for e, c in edges.items() if c != 1 or edges[(e[1], e[0])] != 1]
    assert not unmatched, f"{len(unmatched)} non-manifold/open edges"
    assert bodies(tris) == b1.LINKS + 2

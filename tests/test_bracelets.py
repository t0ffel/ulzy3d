"""Tests for every bracelet: motif/parameter sanity, geometry, print-in-place and clasp,
plus bracelet-specific checks at the end."""
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from build123d import Pos, Rot

import bracelet1
import bracelet2
from chain import Chain, rects

BRACELETS = [bracelet1, bracelet2]

ROOT = Path(__file__).resolve().parent.parent

MIN_XY_WALL = 1.2     # mm, ~3 perimeters with a 0.4 mm nozzle
MIN_Z_WALL = 0.4      # mm, 2 layers at 0.2 mm
MIN_GAP = 0.2         # mm, smallest print-in-place clearance that won't fuse
BEND_DEG = 360 / (Chain.LINKS + 1)  # bend per hinge to close the ring (clasp is rigid)
WRIST_RANGE = (160, 220)        # mm, plausible closed circumference


# ---------------------------------------------------------------- unit tests

@pytest.fixture(scope="module", params=BRACELETS, ids=lambda m: m.__name__)
def b(request):
    return request.param


def cells(grid, ch="#"):
    return {(k, j) for k, row in enumerate(grid) for j, c in enumerate(row) if c == ch}


@pytest.mark.parametrize("grid", [
    bracelet1.SECTION,
    bracelet2.SECTION,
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


def test_hinge_parameters(b):
    assert b.PIN_HOLE_R - b.PIN_R >= MIN_GAP
    assert b.EDGE_GAP >= MIN_GAP and b.AXIAL_GAP >= MIN_GAP
    assert b.ZC - b.PIN_HOLE_R >= MIN_Z_WALL, "knuckle wall above/below hole too thin"


def test_clasp_parameters(b):
    slot = b.TONGUE_W - 2 * b.PRONG_W
    assert slot >= 2 * b.BARB_H, "prongs have no room to flex inward"
    assert b.BARB_H > b.FIT, "barbs would not reach the windows"
    assert b.WIN_X[1] - b.WIN_X[0] > b.BARB_LEN, "window shorter than barb"
    assert b.WIN_Z[0] < b.BARB_Z[0] and b.BARB_Z[1] < b.WIN_Z[1], "window must hold barb vertically"
    assert b.TONGUE_L < b.CAV_L


def test_printable_walls(b):
    for name in ("MODULE", "SIDE_WALL", "END_WALL", "PRONG_W"):
        assert getattr(b, name) >= MIN_XY_WALL, name
    assert b.T - b.CAV_TOP >= MIN_Z_WALL, "box roof too thin"
    assert b.WIN_Z[0] >= MIN_Z_WALL, "strip under window too thin"


def test_closed_length_fits_a_wrist(b):
    assert WRIST_RANGE[0] <= b.closed_length() <= WRIST_RANGE[1]


def test_sized_for_wrist(b):
    """Worn ring (flat links -> polygon) leaves EASE around a WRIST-sized circle."""
    slack = b.inner_fit(b.closed_length()) - b.WRIST
    assert slack == pytest.approx(b.EASE, abs=1.0)
    assert 8 <= slack <= 25, "too tight to slip on, or loose enough to fall off"


def test_ring_perimeter_roundtrip(b):
    assert b.inner_fit(b.ring_perimeter(170.0)) == pytest.approx(170.0)


# ------------------------------------------------------------ geometry tests

@pytest.fixture(scope="module")
def pieces(b):
    return b.build()


def test_piece_count(b, pieces):
    assert len(pieces) == b.LINKS + 2


def test_each_piece_is_one_valid_solid(pieces):
    for i, p in enumerate(pieces):
        assert p.is_valid, i
        assert len(p.solids()) == 1, i


def test_pieces_are_flat_and_flush(b, pieces):
    for i, p in enumerate(pieces):
        bb = p.bounding_box()
        assert bb.min.Z == pytest.approx(0, abs=1e-6), i
        assert bb.max.Z == pytest.approx(b.T, abs=1e-6), i
        assert bb.min.Y == pytest.approx(0, abs=1e-6) and bb.max.Y == pytest.approx(b.W, abs=1e-6)


def test_neighbours_have_print_clearance(pieces):
    for i, (p, q) in enumerate(zip(pieces, pieces[1:])):
        assert (p & q).volume < 1e-6, f"pieces {i},{i + 1} overlap"
        assert p.distance_to(q) >= MIN_GAP - 1e-6, f"pieces {i},{i + 1} would fuse"


def test_non_neighbours_are_apart(pieces):
    for i in range(len(pieces) - 2):
        assert pieces[i].distance_to(pieces[i + 2]) > 1.0


def hinge_xs(b):
    """Hinge axis x between piece i and i+1 = right edge of piece i's body + D."""
    xs = [-b.D]  # box <-> link0
    xs += [i * b.PITCH + b.L + b.D for i in range(b.LINKS)]
    return xs


@pytest.mark.parametrize("angle", [BEND_DEG + 5, -(BEND_DEG + 5)])
def test_hinges_bend_enough_to_close_ring(b, pieces, angle):
    for i, xc in enumerate(hinge_xs(b)):
        turn = Pos(xc, 0, b.ZC) * Rot(0, angle, 0) * Pos(-xc, 0, -b.ZC)
        moved = turn * pieces[i + 1]
        assert (pieces[i] & moved).volume < 1e-6, f"hinge {i} jams at {angle:.0f} deg"


def test_clasp_closed_without_interference(b, pieces):
    box_, tongue = b.closed_clasp(pieces)
    assert (box_ & tongue).volume < 1e-6


def test_clasp_holds_when_pulled(b, pieces):
    box_, tongue = b.closed_clasp(pieces)
    assert ((Pos(0.3, 0, 0) * box_) & tongue).volume > 0.05, "barbs do not catch"


def test_clasp_barbs_must_flex_to_enter(b, pieces):
    box_, tongue = b.closed_clasp(pieces)
    # box pulled back (+x) until its mouth walls sit over the middle of the barbs
    half_in = b.BARB_X + b.BARB_LEN / 2
    assert ((Pos(half_in, 0, 0) * box_) & tongue).volume > 0, "no snap: barbs never touch"


def test_clasp_tongue_slides_in_when_prongs_flex(b, pieces):
    box_, _ = b.closed_clasp(pieces)
    bare = b.clasp_tongue(b.LINKS * b.PITCH, barbs=False)
    # dx = how far the box is still pulled back (+x) from fully closed
    for dx in (b.TONGUE_L - 1, b.TONGUE_L / 2, 2.0, 0.5, 0.0):
        assert ((Pos(dx, 0, 0) * box_) & bare).volume < 1e-6, f"tongue jams at {dx:.1f}"


# ------------------------------------------------------ clasp assembly sim

SQUEEZE_STEP = 0.1                    # mm, resolution of prong deflection search
PLA_MAX_STRAIN = 0.02                 # repeated-flex limit for PLA (~yield/2)


@pytest.fixture(scope="module")
def assembly(b, pieces):
    """Slide the tongue into the box; record the prong squeeze needed at each depth.

    dx = how far the box is still pulled back (+x) from fully closed.
    Returns [(dx, squeeze)], squeeze = None if no allowed squeeze avoids collision.
    """
    box_, _ = b.closed_clasp(pieces)
    room = (b.TONGUE_W - 2 * b.PRONG_W) / 2  # each prong can move at most this far
    steps = [round(i * SQUEEZE_STEP, 3) for i in range(int(room / SQUEEZE_STEP) + 1)]
    tongues = {}

    def tongue(sq):
        if sq not in tongues:
            tongues[sq] = b.clasp_tongue(b.LINKS * b.PITCH, squeeze=sq)
        return tongues[sq]

    profile, sq = [], 0.0
    dx = b.TONGUE_L + 0.5
    while dx >= -1e-9:
        moved = Pos(dx, 0, 0) * box_
        need = None
        for s in steps:  # smallest squeeze that clears the box
            if (moved & tongue(s)).volume < 1e-6:
                need = s
                break
        profile.append((round(dx, 3), need))
        dx -= 0.25
    return profile


def test_assembly_never_jams(assembly):
    stuck = [dx for dx, need in assembly if need is None]
    assert not stuck, f"tongue cannot pass at dx={stuck}"


def test_assembly_requires_snap(assembly):
    assert max(need for _, need in assembly) > 0, "prongs never flex: clasp would not hold"


def test_assembly_latches_relaxed(assembly):
    dx, need = assembly[-1]
    assert dx == pytest.approx(0) and need == 0, "prongs stay squeezed when closed: no latch"


def test_assembly_flex_is_safe_for_pla(b, assembly):
    deflection = max(need for _, need in assembly)
    length = b.TONGUE_L - b.ROOT
    strain = 1.5 * deflection * b.PRONG_W / length ** 2  # cantilever tip load
    assert deflection <= b.BARB_H + 1e-6
    assert strain <= PLA_MAX_STRAIN, f"prong strain {strain:.1%} would crack PLA"


def test_clasp_releases_when_barbs_pressed(b, pieces):
    box_, _ = b.closed_clasp(pieces)
    pressed = b.clasp_tongue(b.LINKS * b.PITCH, squeeze=b.BARB_H)
    for dx in (0.0, 0.3, 1.0, b.BARB_X, b.TONGUE_L / 2, b.TONGUE_L):
        assert ((Pos(dx, 0, 0) * box_) & pressed).volume < 1e-6, f"cannot release at {dx:.1f}"


# --------------------------------------------------------- integration test

def read_stl(path):
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n, "not a binary STL"
    tris = []
    for i in range(n):
        v = struct.unpack("<9f", data[84 + 50 * i + 12: 84 + 50 * i + 48])
        tris.append(tuple(tuple(round(c, 3) for c in v[j:j + 3]) for j in (0, 3, 6)))
    return tris


def bodies(tris):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, c, d in tris:
        for v in (c, d):
            parent[find(v)] = find(a)
    return len({find(v) for t in tris for v in t})


def test_script_exports_printable_files(b, tmp_path):
    out = tmp_path / "bracelet"
    subprocess.run([sys.executable, str(ROOT / f"{b.__name__}.py"), "--no-show", "--out", str(out)],
                   check=True, cwd=tmp_path, capture_output=True, timeout=600)
    stl, step = out.with_suffix(".stl"), out.with_suffix(".step")
    assert step.stat().st_size > 0
    tris = read_stl(stl)
    assert len(tris) > 1000
    edges = Counter((t[i], t[(i + 1) % 3]) for t in tris for i in range(3))
    unmatched = [e for e, c in edges.items() if c != 1 or edges[(e[1], e[0])] != 1]
    assert not unmatched, f"{len(unmatched)} non-manifold/open edges"
    assert bodies(tris) == b.LINKS + 2


# ------------------------------------------------------ bracelet-specific

def test_bracelet1_section_is_framed():
    s = bracelet1.SECTION
    assert set(s[0]) == {"#"} and set(s[-1]) == {"#"}
    assert all(row[0] == "#" and row[-1] == "#" for row in s)


def test_bracelet2_is_the_background_of_bracelet1():
    """bracelet2's solid = bracelet1's cut-through cells inside its frame, nothing else."""
    s1, s2 = bracelet1.SECTION, bracelet2.SECTION
    inside = {(k, j) for k in range(1, len(s1) - 1) for j in range(1, len(s1[0]) - 1)}
    assert {(k + 1, j + 1) for k, j in cells(s2)} == cells(s1, ".") & inside
    assert {(k + 1, j + 1) for k, j in cells(s2, ".")} == cells(s1) & inside


def test_bracelet2_same_length_as_bracelet1():
    assert bracelet2.closed_length() == pytest.approx(bracelet1.closed_length(), abs=0.5)
    assert bracelet2.L == pytest.approx(bracelet1.L, abs=0.2)


def test_bracelet2_is_lighter():
    v1 = sum(p.volume for p in bracelet1.build())
    v2 = sum(p.volume for p in bracelet2.build())
    assert v2 < 0.9 * v1

"""Every bracelet: parameter sanity, geometry, print-in-place hinges, clasp closure.

Clasp-specific mechanics (snap, toggle, latch) are in test_every_clasp.py; Chain itself is in
tests/test_chain.py."""
import pytest
from build123d import Compound, Kind, Plane, Pos, Rot, offset, section

from ulzy3d import plate
from ulzy3d.chain import Chain
from ulzy3d.grid import connected
from ulzy3d.ornaments import ORNAMENT1_SECTION
from printing import LAYER, LOAD_Z_WALL, MIN_BED_CONTACT, MIN_GAP, MIN_XY_WALL, PIN_CLEARANCE
from stl import bodies, read_stl

CHAMFER_NZ = (0.3, 0.95)  # |normal.Z| of a sloped (chamfer) face
WRIST_RANGE = (160, 220)        # mm, plausible closed circumference


# ------------------------------------------------------------------- section

def test_section_is_one_connected_piece(b):
    assert connected(b.SECTION), "openwork section would fall apart"


def test_hinge_columns_are_solid(b):
    """Knuckles attach along the first and last column of every link."""
    assert all(row[0] == "#" and row[-1] == "#" for row in b.SECTION)


# ---------------------------------------------------------------- unit tests

def test_hinge_parameters(b):
    assert b.EDGE_GAP >= MIN_GAP and b.AXIAL_GAP >= MIN_GAP


def test_pin_clearance_survives_layer_quantisation(b):
    assert b.PIN_HOLE_R - b.PIN_R >= PIN_CLEARANCE, "pin will fuse to the hole roof"


def test_knuckle_skin_is_load_bearing(b):
    assert b.ZC - b.PIN_HOLE_R >= LOAD_Z_WALL, f"knuckle skin {b.ZC - b.PIN_HOLE_R:.2f} mm"


def test_printable_link_walls(b):
    assert b.MODULE >= MIN_XY_WALL


def test_closed_length_fits_a_wrist(b):
    assert WRIST_RANGE[0] <= b.closed_length() <= WRIST_RANGE[1]


def test_sized_for_wrist(b):
    """Worn ring (flat links -> polygon) leaves EASE around a WRIST-sized circle."""
    slack = b.inner_fit() - b.WRIST
    assert slack == pytest.approx(b.EASE, abs=1.0)
    assert 8 <= slack <= 25, "too tight to slip on, or loose enough to fall off"


# ------------------------------------------------------------ geometry tests

@pytest.fixture(scope="module")
def pieces(b):
    return b.build()


def test_piece_count_and_names(b, pieces):
    assert len(pieces) == b.LINKS + 2 == len(b.part_names())
    assert b.part_names()[0] == b.clasp.NAMES[0] and b.part_names()[-1] == b.clasp.NAMES[1]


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


@pytest.mark.parametrize("sign", [+1, -1])
def test_hinges_bend_enough_to_close_ring(b, pieces, sign):
    angle = sign * (max(b.hinge_turns()) + 5)  # worst bend per hinge when worn
    for i, xc in enumerate(b.hinge_axes()):
        turn = Pos(xc, 0, b.ZC) * Rot(0, angle, 0) * Pos(-xc, 0, -b.ZC)
        moved = turn * pieces[i + 1]
        assert (pieces[i] & moved).volume < 1e-6, f"hinge {i} jams at {angle:.0f} deg"


def test_clasp_closed_without_interference(b):
    start, end = b.closed_clasp()
    assert (start & end).volume < 1e-6


def test_clasp_holds_when_pulled(b):
    start, end = b.closed_clasp()
    assert ((Pos(b.clasp.PULL_SLACK, 0, 0) * start) & end).volume > 0.05, "clasp pulls apart"


def test_top_and_bottom_outline_chamfered(pieces):
    for i, p in enumerate(pieces):
        sloped = [f for f in p.faces() if f.geom_type.name == "PLANE"
                  and CHAMFER_NZ[0] < abs(f.normal_at().Z) < CHAMFER_NZ[1]]
        ups = sum(f.normal_at().Z > 0 for f in sloped)
        assert ups and len(sloped) - ups, f"piece {i}: no chamfer on top or bottom outline"


def test_meshes_are_accurate(b, pieces):
    """Tessellated finely enough to keep the volume."""
    for piece, part in zip(pieces, b.parts(), strict=True):
        assert plate.volume(part) == pytest.approx(piece.volume, rel=2e-3)


@pytest.mark.slow
def test_stl_survives_welding_to_a_micron(b, tmp_path):
    """As slicers do it: still closed, and still one body per piece."""
    plate.write_stl(b.parts(), tmp_path / "b.stl")
    stl = read_stl(tmp_path / "b.stl", decimals=3)
    assert len(stl[1]) > 1000
    plate.check_closed(stl)
    assert bodies(stl) == b.LINKS + 2


# ------------------------------------------------------ layer-by-layer checks
#
# Slice the printed plate at every layer centre, as a slicer would, and check
# the real geometry rather than the parameters that should produce it.

THIN_AREA = 0.3   # mm^2, thin regions smaller than this are corner rounding, not walls


PHASES = (0.0, LAYER / 2)  # mm, shift of the layer grid: other first-layer heights


def layer_zs(b, phase=0.0):
    zs = [phase + (k + 0.5) * LAYER for k in range(round(b.T / LAYER) + 1)]
    return [z for z in zs if z < b.T]


def layer_slice(part, z):
    """Cross-section at height z, moved down to z = 0 so slices can be compared."""
    return Pos(0, 0, -z) * section(part, section_by=Plane.XY.offset(z))


def thin_regions(sketch, width):
    """Parts of a slice narrower than width: the slice minus its morphological
    opening (shrink by width/2, grow back). Corner rounding is filtered by area."""
    r = width / 2 - 0.01
    out = []
    for f in sketch.faces():
        try:
            rest = (f - offset(offset(f, -r, kind=Kind.ARC), r, kind=Kind.ARC)).faces()
        except Exception:  # shrinking erased the whole face
            rest = [f]
        out += [g for g in rest if g.area > THIN_AREA]
    return out


def one_layer_gaps(b, pieces):
    """Voids exactly one layer tall between two neighbouring pieces (one below,
    the other above), at every layer-grid phase: a slicer bridges them shut and
    the print-in-place parts fuse (e.g. pin to hole). One-layer voids inside a
    single piece only round off its outline and are not reported.
    Returns [(z, x, y, mm^2)]."""
    found = []
    for phase in PHASES:
        zs = layer_zs(b, phase)
        per_piece = [[layer_slice(p, z) for p in pieces] for z in zs]
        union = [row[0].fuse(*row[1:]) for row in per_piece]  # one boolean per layer
        for k in range(len(zs) - 2):
            for i in range(len(pieces)):
                for j in (i - 1, i + 1):
                    if not 0 <= j < len(pieces):
                        continue
                    # drop edges where the slices only touch
                    both = (per_piece[k][i] & per_piece[k + 2][j]).faces()
                    if not both:
                        continue
                    for f in (Compound(both) - union[k + 1]).faces():
                        if f.area > 0.01:
                            c = f.center()
                            found.append((round(zs[k + 1], 2), round(c.X, 2),
                                          round(c.Y, 2), round(f.area, 3)))
    return found


@pytest.mark.slow
def test_no_one_layer_gaps(b, pieces):
    gaps = one_layer_gaps(b, pieces)
    assert not gaps, f"one-layer gaps would fuse (z, x, y, mm^2): {gaps}"


@pytest.mark.slow
def test_one_layer_gap_check_catches_tight_pin(b):
    """Negative control: the old 0.25 mm pin clearance must be caught."""
    class Tight(Chain):
        PIN_R = b.PIN_HOLE_R - 0.25
    tight = Tight(b.SECTION, links=b.LINKS, mirror_odd=b.MIRROR_ODD)
    assert one_layer_gaps(tight, tight.build()[:2])


def thin_walls(b, pieces):
    """Walls narrower than MIN_XY_WALL in any layer, except the pin itself
    (round, so narrow near its top and bottom) and the chamfered layers.
    Returns [(piece, z, x, y)]."""
    axes = b.hinge_axes()
    zs = [z for z in layer_zs(b) if b.BED_CHAMFER + LAYER < z < b.T - b.CHAMFER - LAYER]
    bad = []
    for i, p in enumerate(pieces):
        for z in zs:
            for f in thin_regions(layer_slice(p, z), MIN_XY_WALL):
                x = f.center().X
                if not any(abs(x - a) <= b.PIN_R + 0.05 for a in axes):
                    bad.append((i, round(z, 2), round(x, 2), round(f.center().Y, 2)))
    return bad


@pytest.mark.slow
def test_walls_are_printable_in_every_layer(b, pieces):
    bad = thin_walls(b, pieces)
    assert not bad, f"thin walls (piece, z, x, y): {bad[:10]}"


def test_first_layer_grips_the_bed(b, pieces):
    """The chamfered bottom outline still leaves every stroke >2 lines on the bed."""
    bad = [(i, round(f.center().X, 2), round(f.center().Y, 2)) for i, p in enumerate(pieces)
           for f in thin_regions(layer_slice(p, 0.01), MIN_BED_CONTACT)]
    assert not bad, f"narrow first layer (piece, x, y): {bad[:10]}"


@pytest.mark.slow
def test_thin_wall_check_catches_small_knuckle():
    """Negative control: the old 1.9 mm knuckle left 0.75 mm beyond the pin hole."""
    class Small(Chain):
        KNUCKLE_R = 1.9
    small = Small(ORNAMENT1_SECTION)
    assert thin_walls(small, small.build()[1:2])


def test_hinges_are_recessed_into_end_columns(b):
    """Knuckles recess into the links' end columns instead of adding 2*D on top of L."""
    assert b.PITCH < b.L + 2 * b.D - 2.0
    solid_between_motifs = b.PITCH - (b.L - 2 * b.MODULE)
    assert solid_between_motifs / b.PITCH <= 0.26

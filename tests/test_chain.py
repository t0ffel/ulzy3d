"""Every bracelet: parameter sanity, geometry, print-in-place hinges, clasp closure.

Clasp-specific mechanics (snap, toggle, latch) are in test_clasps.py."""
import math

import pytest
from build123d import Compound, Kind, Plane, Pos, Rot, mirror, offset, section

from ulzy3d.bracelets import BRACELETS
from ulzy3d.chain import Chain
from ulzy3d.clasps import BoxClasp, LatchClasp, ToggleClasp
from ulzy3d.ornaments import ORNAMENT2_HALF
from printing import LAYER, LOAD_Z_WALL, MIN_BED_CONTACT, MIN_GAP, MIN_XY_WALL, PIN_CLEARANCE

B1, B2, B3 = (BRACELETS[n] for n in ("bracelet1", "bracelet2", "bracelet3"))

CHAMFER_NZ = (0.3, 0.95)  # |normal.Z| of a sloped (chamfer) face
WRIST_RANGE = (160, 220)        # mm, plausible closed circumference


# ---------------------------------------------------------------- unit tests

def test_hinge_parameters(b):
    assert b.EDGE_GAP >= MIN_GAP and b.AXIAL_GAP >= MIN_GAP


def test_pin_clearance_survives_layer_quantisation(b):
    assert b.PIN_HOLE_R - b.PIN_R >= PIN_CLEARANCE, "pin will fuse to the hole roof"


def test_knuckle_skin_is_load_bearing(b):
    assert b.ZC - b.PIN_HOLE_R >= LOAD_Z_WALL, f"knuckle skin {b.ZC - b.PIN_HOLE_R:.2f} mm"


def test_derived_constants_follow_subclass_overrides():
    class Thick(Chain):
        T = 4.0
    c = Thick(B1.SECTION)
    assert c.ZC == pytest.approx(c.T / 2), "hinge axis stays at old mid-thickness"


def test_clasp_is_pluggable_and_sizes_the_chain():
    """Same section, different clasps: the links absorb the clasp's length."""
    chains = [Chain(B1.SECTION, clasp=k) for k in (BoxClasp, ToggleClasp, LatchClasp)]
    for c in chains:
        assert c.inner_fit() == pytest.approx(chains[0].inner_fit(), abs=1.0)
        assert c.closed_length() == pytest.approx(c.LINKS * c.PITCH + c.CLASP_SPAN)
    assert chains[1].L > chains[0].L, "shorter clasp, longer links"


def test_printable_link_walls(b):
    assert b.MODULE >= MIN_XY_WALL


def test_closed_length_fits_a_wrist(b):
    assert WRIST_RANGE[0] <= b.closed_length() <= WRIST_RANGE[1]


def test_sized_for_wrist(b):
    """Worn ring (flat links -> polygon) leaves EASE around a WRIST-sized circle."""
    slack = b.inner_fit() - b.WRIST
    assert slack == pytest.approx(b.EASE, abs=1.0)
    assert 8 <= slack <= 25, "too tight to slip on, or loose enough to fall off"


def test_ring_model_matches_regular_polygon():
    """All sides equal: the ring is a regular polygon around the wrist circle."""
    n, s = B1.SEGMENTS, 25.0
    apothem = s / (2 * math.tan(math.pi / n))
    assert B1.inner_fit([s] * n) == pytest.approx(2 * math.pi * (apothem - B1.T / 2))
    assert B1.hinge_turns() and sum(B1.hinge_turns()) == pytest.approx(360)


@pytest.mark.parametrize("sides", [[17.8] * 10 + [22.3], [32.5] * 6 + [15.9],
                                   [10.0] * 4 + [35.0]])  # last: centre outside the ring
def test_ring_closes_with_every_side_its_length(sides):
    pts = Chain._ring(sides)
    for i, s in enumerate(sides):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(s)


def test_odd_clasp_fits_less_than_regular():
    """Same perimeter, one side longer or shorter: the wrist circle shrinks."""
    n, s = B3.SEGMENTS, 18.0
    regular = B3.inner_fit([s] * n)
    for d in (5.0, -5.0):
        sides = [s - d / (n - 1)] * (n - 1) + [s + d]
        assert B3.inner_fit(sides) < regular - 0.1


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


@pytest.mark.parametrize("mirror_odd", [False, True])
def test_equal_links_are_built_once_and_placed_on_their_hinges(mirror_odd):
    built = []

    class Counting(Chain):
        def link(self, xc_left, mirror=False):
            built.append(mirror)
            return super().link(xc_left, mirror)
    section, clasp = (ORNAMENT2_HALF, LatchClasp) if mirror_odd else (B1.SECTION, BoxClasp)
    c = Counting(section, links=6, mirror_odd=mirror_odd, clasp=clasp)
    links = c.build()[1:-1]
    assert built == ([False, True] if mirror_odd else [False])
    for i in (2, 3):                          # copies sit where a link built in place would
        direct = Chain.link(c, c.hinge_axes()[i], mirror=mirror_odd and i % 2 == 1)
        assert links[i].volume == pytest.approx(direct.volume)
        assert (links[i] & direct).volume == pytest.approx(direct.volume)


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
    small = Small(B1.SECTION)
    assert thin_walls(small, small.build()[1:2])


# ------------------------------------------------------ bracelet-specific

def test_clasp_choice():
    assert isinstance(B1.clasp, BoxClasp)
    assert isinstance(B2.clasp, ToggleClasp)
    assert isinstance(B3.clasp, LatchClasp)


def test_bracelet2_same_fit_as_bracelet1():
    """Same wrist fit; bracelet2 is longer, since its short clasp flattens the ring
    less than bracelet1's link-long box."""
    assert B2.inner_fit() == pytest.approx(B1.inner_fit(), abs=0.5)
    assert B2.closed_length() > B1.closed_length()


def test_bracelet2_is_lighter():
    """The negative uses less material, overall and per mm of link (its shorter
    toggle clasp makes its links, and so its strokes, bigger than bracelet1's, and
    the ring longer: a short clasp flattens it less)."""
    p1, p2 = B1.build(), B2.build()
    assert sum(p.volume for p in p2) < sum(p.volume for p in p1)
    v1, v2 = (sum(p.volume for p in ps[1:-1]) / (b.LINKS * b.L) for b, ps in ((B1, p1), (B2, p2)))
    assert v2 < 0.95 * v1


def test_hinges_are_recessed_into_end_columns(b):
    """Knuckles recess into the links' end columns instead of adding 2*D on top of L."""
    assert b.PITCH < b.L + 2 * b.D - 2.0
    solid_between_motifs = b.PITCH - (b.L - 2 * b.MODULE)
    assert solid_between_motifs / b.PITCH <= 0.26


def test_bracelet3_twin_spirals_dominate_hinge_mass():
    """Full twin-spiral links cut bracelet3's solid hinge-divider share below a quarter
    of each link pitch (was ~48% with half-period links)."""
    openwork = (B3.NCOLS - 2) * B3.MODULE
    solid = B3.PITCH - openwork
    assert solid == pytest.approx(B3.KNUCKLE_R + B3.D + B3.HINGE_WALL, abs=0.05)
    assert openwork > 3.0 * solid


def test_mirror_odd_and_split_hinge_column():
    """Chain still supports alternating mirrored half-links whose shared middle stem
    leaves an open bottom channel (row 7 of ORNAMENT2_HALF)."""
    half = Chain(ORNAMENT2_HALF, name="half", links=6, mirror_odd=True, clasp=LatchClasp)
    plain, flipped = half.tile(), half.tile(mirror=True)
    assert (plain - flipped).volume > 1, "mirror changed nothing"
    back = mirror(flipped, Plane.YZ.offset(half.L / 2))
    assert (plain - back).volume < 1e-6 and (back - plain).volume < 1e-6
    ps = half.build()[:3]  # catch, even link, odd mirrored link (open row-7 joint)
    assert all(p.is_valid and len(p.solids()) == 1 for p in ps)
    for p, q in zip(ps, ps[1:]):
        assert (p & q).volume < 1e-6 and p.distance_to(q) >= MIN_GAP - 1e-6

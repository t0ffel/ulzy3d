"""Every bracelet: parameter sanity, geometry, print-in-place hinges and clasp."""
import pytest
from build123d import Compound, Kind, Plane, Pos, Rot, mirror, offset, section

from buryad.bracelets import BRACELETS
from buryad.chain import Chain

B1, B2, B3 = (BRACELETS[n] for n in ("bracelet1", "bracelet2", "bracelet3"))

LAYER = 0.2           # mm, layer height the model is designed for
MIN_XY_WALL = 1.2     # mm, ~3 perimeters with a 0.4 mm nozzle
MIN_Z_WALL = 0.4      # mm, 2 layers: unloaded horizontal skins
LOAD_Z_WALL = 3 * LAYER  # mm, load-bearing horizontal skins (knuckle, strip under window)
MIN_GAP = 0.2         # mm, smallest in-plane print-in-place clearance that won't fuse
PIN_CLEARANCE = 0.35  # mm, radial: a horizontal pin needs > 1.5 layers above and below
RELEASE_RECESS = 0.1  # mm, barb tip may sit at most this far inside the box wall
CHAMFER_NZ = (0.3, 0.95)  # |normal.Z| of a sloped (chamfer) face
WRIST_RANGE = (160, 220)        # mm, plausible closed circumference


# ---------------------------------------------------------------- unit tests

def test_hinge_parameters(b):
    assert b.EDGE_GAP >= MIN_GAP and b.AXIAL_GAP >= MIN_GAP


def test_pin_clearance_survives_layer_quantisation(b):
    assert b.PIN_HOLE_R - b.PIN_R >= PIN_CLEARANCE, "pin will fuse to the hole roof"


def test_knuckle_skin_is_load_bearing(b):
    assert b.ZC - b.PIN_HOLE_R >= LOAD_Z_WALL, f"knuckle skin {b.ZC - b.PIN_HOLE_R:.2f} mm"


def test_barbs_reachable_from_outside(b):
    recess = b.FIT + b.SIDE_WALL - b.BARB_H
    assert recess <= RELEASE_RECESS, f"barb tip {recess:.2f} mm inside the wall"


def test_derived_constants_follow_subclass_overrides():
    class Thick(Chain):
        T = 4.0
        BOX_LEN = 20.0
    c = Thick(B1.SECTION)
    assert c.ZC == pytest.approx(c.T / 2), "hinge axis stays at old mid-thickness"
    assert c.CAV_L == pytest.approx(c.BOX_LEN - c.END_WALL), "clasp cavity ignores BOX_LEN"
    assert c.BARB_X == pytest.approx(c.TONGUE_L - 0.4 - c.BARB_LEN)
    assert c.WIN_Z[1] == c.CAV_TOP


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
    assert b.WIN_Z[0] >= LOAD_Z_WALL, f"strip under window {b.WIN_Z[0]} mm"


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


@pytest.mark.parametrize("sign", [+1, -1])
def test_hinges_bend_enough_to_close_ring(b, pieces, sign):
    angle = sign * (360 / b.SEGMENTS + 5)  # bend per hinge to close the ring (clasp is rigid)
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
    lever = b.BARB_X - b.ROOT  # the box pushes on the barb, not on the prong tip
    strain = 1.5 * deflection * b.PRONG_W / lever ** 2  # cantilever, point load at barb
    assert deflection <= b.BARB_H + 1e-6
    assert strain <= PLA_MAX_STRAIN, f"prong strain {strain:.1%} at barb would crack PLA"


def test_barbs_reach_box_outline(b, pieces):
    """Closed tongue's barbs reach the box's outer faces, so fingers can press them."""
    x0 = b.LINKS * b.PITCH + b.NECK
    barbs = pieces[-1] & b.box(x0 + b.BARB_X, x0 + b.BARB_X + b.BARB_LEN, -1, b.W + 1, *b.BARB_Z)
    bb = barbs.bounding_box()
    assert bb.min.Y <= RELEASE_RECESS and bb.max.Y >= b.W - RELEASE_RECESS, \
        f"barbs span y {bb.min.Y:.2f}..{bb.max.Y:.2f}, box is 0..{b.W:.2f}"


def test_top_and_bottom_outline_chamfered(pieces):
    for i, p in enumerate(pieces):
        sloped = [f for f in p.faces() if f.geom_type.name == "PLANE"
                  and CHAMFER_NZ[0] < abs(f.normal_at().Z) < CHAMFER_NZ[1]]
        ups = sum(f.normal_at().Z > 0 for f in sloped)
        assert ups and len(sloped) - ups, f"piece {i}: no chamfer on top or bottom outline"


def test_clasp_releases_when_barbs_pressed(b, pieces):
    box_, _ = b.closed_clasp(pieces)
    pressed = b.clasp_tongue(b.LINKS * b.PITCH, squeeze=b.BARB_H)
    for dx in (0.0, 0.3, 1.0, b.BARB_X, b.TONGUE_L / 2, b.TONGUE_L):
        assert ((Pos(dx, 0, 0) * box_) & pressed).volume < 1e-6, f"cannot release at {dx:.1f}"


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
        union = []
        for row in per_piece:
            s = row[0]
            for q in row[1:]:
                s = s + q
            union.append(s)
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


def test_no_one_layer_gaps(b, pieces):
    gaps = one_layer_gaps(b, pieces)
    assert not gaps, f"one-layer gaps would fuse (z, x, y, mm^2): {gaps}"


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
    zs = [z for z in layer_zs(b) if b.CHAMFER + LAYER < z < b.T - b.CHAMFER - LAYER]
    bad = []
    for i, p in enumerate(pieces):
        for z in zs:
            for f in thin_regions(layer_slice(p, z), MIN_XY_WALL):
                x = f.center().X
                if not any(abs(x - a) <= b.PIN_R + 0.05 for a in axes):
                    bad.append((i, round(z, 2), round(x, 2), round(f.center().Y, 2)))
    return bad


def test_walls_are_printable_in_every_layer(b, pieces):
    bad = thin_walls(b, pieces)
    assert not bad, f"thin walls (piece, z, x, y): {bad[:10]}"


def test_thin_wall_check_catches_small_knuckle():
    """Negative control: the old 1.9 mm knuckle left 0.75 mm beyond the pin hole."""
    class Small(Chain):
        KNUCKLE_R = 1.9
    small = Small(B1.SECTION)
    assert thin_walls(small, small.build()[1:2])


# ------------------------------------------------------ bracelet-specific

def test_bracelet2_same_length_as_bracelet1():
    assert B2.closed_length() == pytest.approx(B1.closed_length(), abs=0.5)
    assert B2.L == pytest.approx(B1.L, abs=0.2)


def test_bracelet2_is_lighter():
    v1 = sum(p.volume for p in B1.build())
    v2 = sum(p.volume for p in B2.build())
    assert v2 < 0.9 * v1


def test_bracelet3_links_are_half_of_bracelet1():
    # roughly: bracelet3 has more hinges, each eating 2D of the same circumference
    assert B3.L == pytest.approx(B1.L / 2, rel=0.1)


def test_bracelet3_alternates_mirrored_links():
    """Odd links carry the left-right mirror of the spiral, rebuilding the band."""
    plain, flipped = B3.tile(), B3.tile(mirror=True)
    assert (plain - flipped).volume > 1, "mirror changed nothing"
    back = mirror(flipped, Plane.YZ.offset(B3.L / 2))
    assert (plain - back).volume < 1e-6 and (back - plain).volume < 1e-6

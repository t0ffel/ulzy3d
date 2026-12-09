"""Clasp mechanics, per clasp type, for every catalogue bracelet that uses it.

Closure that every clasp must satisfy (no interference, holds when pulled) is in
test_chain.py; here: printability of the clasp's own features and a rigid-body
simulation of closing and opening it.
"""
import pytest
from build123d import Pos, Rot

from buryad.bracelets import BRACELETS
from buryad.chain import Chain
from buryad.clasps import BoxClasp, LatchClasp, ToggleClasp
from printing import LOAD_Z_WALL, MIN_GAP, MIN_XY_WALL, MIN_Z_WALL, PLA_MAX_STRAIN

SQUEEZE_STEP = 0.1     # mm, resolution of prong deflection search


def chains_with(kind):
    names = [n for n, b in BRACELETS.items() if isinstance(b.clasp, kind)]
    assert names, f"no bracelet uses {kind.__name__}: its tests would not run"
    return pytest.fixture(scope="module", params=names)(lambda request: BRACELETS[request.param])


def squeezes(limit):
    return [round(i * SQUEEZE_STEP, 3) for i in range(int(limit / SQUEEZE_STEP + 1e-9) + 1)]


def prong_strain(deflection, width, lever):
    """Surface strain of a cantilever deflected by a point load at `lever`."""
    return 1.5 * deflection * width / lever ** 2


# ================================================================ box clasp

box_chain = chains_with(BoxClasp)
RELEASE_RECESS = 0.1   # mm, barb tip may sit at most this far inside the box wall


@pytest.fixture(scope="module")
def box_pieces(box_chain):
    return box_chain.build()


def test_box_derived_constants_follow_subclass_overrides():
    class LongBox(BoxClasp):
        BOX_LEN = 20.0
    c = Chain(BRACELETS["bracelet1"].SECTION, clasp=LongBox).clasp
    assert c.CAV_L == pytest.approx(c.BOX_LEN - c.END_WALL), "clasp cavity ignores BOX_LEN"
    assert c.BARB_X == pytest.approx(c.TONGUE_L - 0.4 - c.BARB_LEN)
    assert c.WIN_Z[1] == c.CAV_TOP


def test_box_barbs_reachable_from_outside(box_chain):
    k = box_chain.clasp
    recess = k.FIT + k.SIDE_WALL - k.BARB_H
    assert recess <= RELEASE_RECESS, f"barb tip {recess:.2f} mm inside the wall"


def test_box_parameters(box_chain):
    k = box_chain.clasp
    slot = k.TONGUE_W - 2 * k.PRONG_W
    assert slot >= 2 * k.BARB_H, "prongs have no room to flex inward"
    assert k.BARB_H > k.FIT, "barbs would not reach the windows"
    assert k.WIN_X[1] - k.WIN_X[0] > k.BARB_LEN, "window shorter than barb"
    assert k.WIN_Z[0] < k.BARB_Z[0] and k.BARB_Z[1] < k.WIN_Z[1], "window must hold barb vertically"
    assert k.TONGUE_L < k.CAV_L


def test_box_printable_walls(box_chain):
    k = box_chain.clasp
    for name in ("SIDE_WALL", "END_WALL", "PRONG_W"):
        assert getattr(k, name) >= MIN_XY_WALL, name
    assert box_chain.T - k.RELIEF - k.CAV_TOP >= LOAD_Z_WALL, "roof under relief too thin"
    assert k.WIN_Z[0] >= LOAD_Z_WALL, f"strip under window {k.WIN_Z[0]} mm"


def test_box_roof_carries_ornament_relief(box_chain, box_pieces):
    """The box roof is engraved with the chain's ornament rather than left blank."""
    class BlankBox(BoxClasp):
        RELIEF = 0.0
    blank = Chain(box_chain.SECTION, links=box_chain.LINKS, clasp=BlankBox).build()[0]
    box_ = box_pieces[0]
    assert blank.volume - box_.volume > 20.0, "no ornament relief cut into box roof"
    z_floor = box_chain.T - box_chain.clasp.RELIEF
    floors = [f for f in box_.faces() if f.geom_type.name == "PLANE"
              and f.normal_at().Z > 0.99
              and abs(f.bounding_box().min.Z - z_floor) < 1e-3]
    assert floors, f"expected upward relief floor at z={z_floor:.2f}"


def test_box_barbs_must_flex_to_enter(box_chain, box_pieces):
    k = box_chain.clasp
    box_, tongue = k.closed(box_pieces)
    # box pulled back (+x) until its mouth walls sit over the middle of the barbs
    half_in = k.BARB_X + k.BARB_LEN / 2
    assert ((Pos(half_in, 0, 0) * box_) & tongue).volume > 0, "no snap: barbs never touch"


def test_box_tongue_slides_in_when_prongs_flex(box_chain, box_pieces):
    b, k = box_chain, box_chain.clasp
    box_, _ = k.closed(box_pieces)
    bare = k.end(b.LINKS * b.PITCH, barbs=False)
    # dx = how far the box is still pulled back (+x) from fully closed
    for dx in (k.TONGUE_L - 1, k.TONGUE_L / 2, 2.0, 0.5, 0.0):
        assert ((Pos(dx, 0, 0) * box_) & bare).volume < 1e-6, f"tongue jams at {dx:.1f}"


@pytest.fixture(scope="module")
def box_assembly(box_chain, box_pieces):
    """Slide the tongue into the box; record the prong squeeze needed at each depth.

    dx = how far the box is still pulled back (+x) from fully closed.
    Returns [(dx, squeeze)], squeeze = None if no allowed squeeze avoids collision.
    """
    b, k = box_chain, box_chain.clasp
    box_, _ = k.closed(box_pieces)
    steps = squeezes((k.TONGUE_W - 2 * k.PRONG_W) / 2)  # each prong can move at most this far
    tongues = {}

    def tongue(sq):
        if sq not in tongues:
            tongues[sq] = k.end(b.LINKS * b.PITCH, squeeze=sq)
        return tongues[sq]

    profile = []
    dx = k.TONGUE_L + 0.5
    while dx >= -1e-9:
        moved = Pos(dx, 0, 0) * box_
        need = next((s for s in steps if (moved & tongue(s)).volume < 1e-6), None)
        profile.append((round(dx, 3), need))
        dx -= 0.25
    return profile


def test_box_assembly_never_jams(box_assembly):
    stuck = [dx for dx, need in box_assembly if need is None]
    assert not stuck, f"tongue cannot pass at dx={stuck}"


def test_box_assembly_requires_snap(box_assembly):
    assert max(need for _, need in box_assembly) > 0, "prongs never flex: clasp would not hold"


def test_box_assembly_latches_relaxed(box_assembly):
    dx, need = box_assembly[-1]
    assert dx == pytest.approx(0) and need == 0, "prongs stay squeezed when closed: no latch"


def test_box_assembly_flex_is_safe_for_pla(box_chain, box_assembly):
    k = box_chain.clasp
    deflection = max(need for _, need in box_assembly)
    strain = prong_strain(deflection, k.PRONG_W, k.BARB_X - k.ROOT)  # box pushes on the barb
    assert deflection <= k.BARB_H + 1e-6
    assert strain <= PLA_MAX_STRAIN, f"prong strain {strain:.1%} at barb would crack PLA"


def test_box_barbs_reach_box_outline(box_chain, box_pieces):
    """Closed tongue's barbs reach the box's outer faces, so fingers can press them."""
    b, k = box_chain, box_chain.clasp
    x0 = b.LINKS * b.PITCH + k.NECK
    barbs = box_pieces[-1] & b.box(x0 + k.BARB_X, x0 + k.BARB_X + k.BARB_LEN, -1, b.W + 1, *k.BARB_Z)
    bb = barbs.bounding_box()
    assert bb.min.Y <= RELEASE_RECESS and bb.max.Y >= b.W - RELEASE_RECESS, \
        f"barbs span y {bb.min.Y:.2f}..{bb.max.Y:.2f}, box is 0..{b.W:.2f}"


def test_box_releases_when_barbs_pressed(box_chain, box_pieces):
    b, k = box_chain, box_chain.clasp
    box_, _ = k.closed(box_pieces)
    pressed = k.end(b.LINKS * b.PITCH, squeeze=k.BARB_H)
    for dx in (0.0, 0.3, 1.0, k.BARB_X, k.TONGUE_L / 2, k.TONGUE_L):
        assert ((Pos(dx, 0, 0) * box_) & pressed).volume < 1e-6, f"cannot release at {dx:.1f}"


# =============================================================== toggle clasp

toggle_chain = chains_with(ToggleClasp)
FINGERTIP = 3.0        # mm, smallest window a fingertip / nail can push the bar through


@pytest.fixture(scope="module")
def toggle_closed(toggle_chain):
    return toggle_chain.clasp.closed(toggle_chain.build())


def test_toggle_printable(toggle_chain):
    b, k = toggle_chain, toggle_chain.clasp
    for name in ("END_WALL", "SIDE_WALL", "BACK", "STEM_W", "BAR_W"):
        assert getattr(k, name) >= MIN_XY_WALL, name
    assert b.T - k.ROOF_Z >= LOAD_Z_WALL, "roof lips carry the bar: too thin"
    assert k.FIT >= MIN_GAP


def test_toggle_bar_bears_on_end_wall(toggle_chain):
    """Each bar end overlaps the end wall beside the channel by a solid width."""
    k = toggle_chain.clasp
    bearing = ((k.BAR_Y[1] - k.BAR_Y[0]) - k.CHANNEL_W) / 2
    assert bearing >= MIN_XY_WALL, f"bar bears on {bearing:.2f} mm of wall per side"


def test_toggle_lips_cover_bar_ends(toggle_chain):
    k = toggle_chain.clasp
    assert k.WIN_Y[0] - k.BAR_Y[0] >= 0.8 and k.BAR_Y[1] - k.WIN_Y[1] >= 0.8


def test_toggle_window_takes_a_fingertip(toggle_chain):
    k = toggle_chain.clasp
    assert k.WIN_Y[1] - k.WIN_Y[0] >= FINGERTIP and k.CHAMBER_L >= FINGERTIP


def test_toggle_goes_in_from_below_without_flex(toggle_chain, toggle_closed):
    """Straight path out of the pocket through the open underside (and so in)."""
    ring, toggle = toggle_closed
    steps = [i * 0.25 for i in range(int(toggle_chain.T / 0.25) + 2)]
    for dz in steps:  # ring raised = toggle lowered
        assert ((Pos(0, 0, dz) * ring) & toggle).volume < 1e-6, f"toggle jams {dz:.2f} mm down"


def test_toggle_cannot_leave_through_top(toggle_chain, toggle_closed):
    ring, toggle = toggle_closed
    assert ((Pos(0, 0, -0.4) * ring) & toggle).volume > 0.05, "bar escapes through the roof"


def test_toggle_window_shows_bar(toggle_chain, toggle_closed):
    """Nothing of the ring over the bar's middle: it can be pushed out from above."""
    b, k = toggle_chain, toggle_chain.clasp
    ring, _ = toggle_closed
    x = b.LINKS * b.PITCH + k.NECK + k.BAR_X
    column = b.box(x + 0.2, x + k.BAR_W - 0.2, *k.WIN_Y, 0, b.T + 1)
    assert (ring & column).volume < 1e-6


# =============================================================== fold-over latch

latch_chain = chains_with(LatchClasp)
FOLD_ANGLES = (-30, -20, -15, -12, -10, -8, -7, -6, -5, -4, -3, -2, -1, 0)  # deg, lever tip up


@pytest.fixture(scope="module")
def latch_closed(latch_chain):
    return latch_chain.clasp.closed(latch_chain.build())


def fold(chain, piece, deg):
    """Lever turned about its hinge (last link fixed); negative = tip raised."""
    hx, zc = chain.clasp.hinge_x(), chain.ZC
    return Pos(hx, 0, zc) * Rot(0, deg, 0) * Pos(-hx, 0, -zc) * piece


def test_latch_printable(latch_chain):
    b, k = latch_chain, latch_chain.clasp
    for name in ("SIDE_WALL", "BACK", "PRONG_W", "ROOT"):
        assert getattr(k, name) >= MIN_XY_WALL, name
    assert k.FIT >= MIN_GAP and k.GROOVE_GAP / 2 ** 0.5 >= MIN_GAP, "teeth would fuse in grooves"
    lip = b.ZC - k.GROOVE_H  # solid wall above and below the groove
    assert lip >= LOAD_Z_WALL, f"groove lips {lip:.2f} mm"


def test_latch_teeth_engage(latch_chain):
    k = latch_chain.clasp
    assert k.TOOTH - k.FIT >= 0.5, "teeth hardly reach past the pocket wall"
    slot = k.FORK_W - 2 * k.PRONG_W
    assert slot >= 2 * k.TOOTH, "prongs have no room to flex inward"


def test_latch_held_vertically(latch_chain, latch_closed):
    catch, lever = latch_closed
    for dz in (-0.4, 0.4):
        assert ((Pos(0, 0, dz) * catch) & lever).volume > 0.05, f"lever slides out {-dz:+} mm"


@pytest.fixture(scope="module")
def latch_folding(latch_chain, latch_closed):
    """Fold the lever down into the catch; record the prong squeeze needed at each angle.

    Returns [(deg, squeeze)], squeeze = None if no allowed squeeze avoids collision.
    """
    b, k = latch_chain, latch_chain.clasp
    catch, _ = latch_closed
    levers = {s: k.end(b.LINKS * b.PITCH, squeeze=s) for s in squeezes(k.TOOTH + 0.2)}
    return [(deg, next((s for s, lever in levers.items()
                        if (catch & fold(b, lever, deg)).volume < 1e-6), None))
            for deg in FOLD_ANGLES]


def test_latch_folds_without_jamming(latch_folding):
    stuck = [deg for deg, need in latch_folding if need is None]
    assert not stuck, f"lever cannot fold at {stuck} deg"


def test_latch_requires_snap(latch_folding):
    assert max(need for _, need in latch_folding) > 0, "prongs never flex: latch would not hold"


def test_latch_seats_relaxed(latch_folding):
    deg, need = latch_folding[-1]
    assert deg == 0 and need == 0, "prongs stay squeezed when closed: no latch"


def test_latch_flex_is_safe_for_pla(latch_chain, latch_folding):
    k = latch_chain.clasp
    deflection = max(need for _, need in latch_folding)
    strain = prong_strain(deflection, k.PRONG_W, k.TOOTH_X + k.TOOTH_L / 2)
    assert deflection <= k.TOOTH + 1e-6
    assert strain <= PLA_MAX_STRAIN, f"prong strain {strain:.1%} would crack PLA"


def test_latch_lifts_open(latch_chain, latch_closed):
    """Lifting the lever cams the prongs in by at most TOOTH: it opens all the way."""
    b, k = latch_chain, latch_chain.clasp
    catch, _ = latch_closed
    squeezed = k.end(b.LINKS * b.PITCH, squeeze=k.TOOTH)
    for deg in (0, -2, -5, -10, -20, -30):
        assert (catch & fold(b, squeezed, deg)).volume < 1e-6, f"lever stuck at {deg} deg"

"""ScrewBall and its ScrewLattice: two parts of a ball, an ornament's strokes and its ground,
that screw together; and the naslakh, the ornament the first of them shows."""
import math
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection, JoinType, Manifold

from ulzy3d.joints import ScrewLattice
from ulzy3d.joints.lattice import _thickest, narrow, slide
import ulzy3d.naslakh as N
from ulzy3d.naslakh import naslakh
from ulzy3d.screwball import RING_END, SWEEP_TOL, ScrewBall


def cross():
    """A toy ornament: a plus sign, one piece, its ground one piece with the hoop."""
    arm = CrossSection.square((1.6, 0.3), center=True)
    return arm + arm.rotate(90)


TOY = ScrewBall("toy", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60, segments=96)


# ------------------------------------------------------------------ the naslakh

def test_naslakh_is_one_piece_only_with_the_lower_stub():
    assert len(naslakh(joined=True).decompose()) == 1
    assert len(naslakh(joined=False).decompose()) == 2       # as drawn
    lower_stub = naslakh(joined=True) - naslakh(joined=False)
    between = 2 * N.STUB * (N.BAND[0] - N.BAND_MID)               # between the bands
    assert lower_stub.area() == pytest.approx(between, rel=0.01)


def test_naslakh_is_symmetric_and_fills_its_disc():
    n = naslakh()
    assert (n ^ n.mirror((1, 0))).area() == pytest.approx(n.area(), rel=1e-6)
    _, _, x1, y1 = np.ravel(n.bounds())
    assert x1 == pytest.approx(1, abs=1e-3) and y1 == pytest.approx(1, abs=1e-2)
    assert 0.4 < n.area() / math.pi < 0.6                    # about half ink, half ground


# ------------------------------------------------------------------ the lattice

def test_lattice_gap_is_widened_for_the_helix():
    j = ScrewLattice(rate=2.0, gap=0.2, wall_r=10.0)
    assert j.helix_deg(10.0) == pytest.approx(math.degrees(math.atan(math.radians(2.0) * 10)))
    assert j.xy_gap * math.cos(math.radians(j.helix_deg(10.0))) == pytest.approx(0.2)
    assert ScrewLattice(rate=0.0, gap=0.2).xy_gap == pytest.approx(0.2)


def test_lattice_invariants_catch_steep_helix_and_small_gap():
    assert not ScrewLattice(rate=2.0, gap=0.2, wall_r=10.0).check_invariants()
    assert any("helix" in e for e in ScrewLattice(rate=6.0, wall_r=10.0).check_invariants())
    assert any("gap" in e for e in ScrewLattice(gap=0.1).check_invariants())


def test_narrow_finds_a_neck():
    wide = CrossSection.square((10, 4))
    necked = wide + CrossSection.square((3, 1.0)).translate((10, 1.5)) \
        + CrossSection.square((10, 4)).translate((13, 0))
    assert not narrow(wide, 1.2)
    assert narrow(necked, 1.2)
    assert not narrow(necked, 0.8)


def test_narrow_finds_a_free_end_but_not_a_corner():
    """A strip that ends, narrower than a wall, does not fall in two when thinned: it only gets
    shorter. Opened, it is lost whole; a corner loses a cusp, which is passed down to 40 deg."""
    block = CrossSection.square((10, 4))
    def stub(w, h):
        return block + CrossSection.square((w, h)).translate((5 - w / 2, 4))
    def tip(deg):
        return CrossSection([[(0, 0), (10, 0), (5, 5 / math.tan(math.radians(deg) / 2))]])
    assert not narrow(block, 1.6) and not narrow(stub(2.0, 5), 1.6)
    assert not narrow(tip(50), 1.6) and not narrow(tip(60), 1.6)
    for cs in (stub(0.6, 5), stub(1.5, 6), tip(30)):
        errs = narrow(cs, 1.6)
        assert errs and "free end" in errs[0], errs
    assert not narrow(stub(0.6, 5), 0.5)
    assert not narrow(tip(30), 1.6, corner=25)


def test_a_hair_on_an_outline_is_not_taken_for_thickness():
    """A cusp cut from the naslakh ball's ground, a hair 1 um long at its tip. Clipper turns the
    hair inside out when the outline is drawn in, into area outside it: read as thickness, 0.36 mm
    came out 0.88, a disc larger than the whole cusp."""
    cusp = [(-9.974113, -6.910483), (-10.061789, -6.964509), (-9.400643, -6.896266),
            (-8.935641, -7.371166), (-8.936068, -7.369909), (-8.935636, -7.371171),
            (-8.935633, -7.371174), (-9.099102, -6.886792), (-9.230342, -6.487840),
            (-9.377217, -6.566925), (-9.577840, -6.678560), (-9.776830, -6.793050)]
    bare = cusp[:4] + cusp[7:]
    want = _thickest(CrossSection([bare]), 0.765)
    assert 0.3 < want < 0.4
    assert _thickest(CrossSection([cusp]), 0.765) == pytest.approx(want, abs=0.01)


# ------------------------------------------------------------------ the ball

def test_toy_parts_are_one_piece_each_and_fill_the_ball():
    a = TOY.assembled()
    assert [len(m.decompose()) for m in a.values()] == [1, 1]
    gap = TOY.ball.volume() - sum(m.volume() for m in a.values())
    assert 0 < gap < 0.05 * TOY.ball.volume()


@pytest.mark.slow
def test_toy_joint_holds():
    (j,) = TOY.joints()
    j.verify()


@pytest.mark.slow
def test_sliding_clearance_catches_a_screw_a_little_off():
    """Turned 5% too fast as it slides, the ground closes in on the ink well before it hits it:
    the gap is lost first."""
    a = TOY.assembled()
    off = replace(TOY.lattice, rate=1.05 * TOY.rate)
    errs = off.check_mechanics(a["ink"], a["ground"], steps=12)
    tight = [e for e in errs if "gap" in e and "slid" in e]
    assert tight and tight[0].startswith(f"slid +{off.travel / 12:.1f} mm")
    assert not TOY.lattice.check_mechanics(a["ink"], a["ground"], steps=12)


def test_toy_slides_only_along_its_screw():
    a = TOY.assembled()
    assert (a["ink"] ^ slide(a["ground"], 5.0, TOY.rate)).volume() < 1e-3
    assert (a["ink"] ^ slide(a["ground"], 5.0, -TOY.rate)).volume() > 1.0
    assert (a["ink"] ^ a["ground"].translate((0, 0, 5.0))).volume() > 1.0


def test_top_view_is_the_ornament():
    """On a ring of the top where the twist is wholly undone, the ink part is the ornament."""
    ink, R = TOY.assembled()["ink"], TOY.radius
    drawn = TOY.ink.scale((TOY.inset * R, TOY.inset * R))
    for r in (3.0, 5.0, 7.0):
        z = math.sqrt(R * R - r * r) - 0.05
        ring = CrossSection.circle(r, 256) - CrossSection.circle(r - 0.3, 256)
        seen = TOY.assembled()["ink"].slice(z) ^ ring
        assert (seen ^ ring).area() > 0                           # some ink on the ring
        assert ((seen - drawn) + (drawn ^ ring - seen)).area() < 0.03 * ring.area(), r


def test_without_twist_both_ends_show_the_ornament():
    flat = ScrewBall("flat", cross(), radius=12.0, twist=0.0, foot_r=5.0, segments=96)
    ink = flat.assembled()["ink"]
    top, bottom = ink.slice(5.0), ink.slice(-5.0)
    assert (top - bottom).area() + (bottom - top).area() < 1e-6
    assert flat.summary().endswith("sliding straight; supports under the lower half")


def test_seen_height_is_the_top_until_it_is_steep():
    R = TOY.radius
    r_k = R / math.sqrt(2)                                     # steep = 1
    for r in (0.0, 4.0, r_k):
        assert TOY.seen(r) == pytest.approx(math.sqrt(R * R - r * r))
    assert TOY.seen(R) == pytest.approx(math.sqrt(R * R - r_k * r_k) - (R - r_k))


def test_parts_stand_apart_on_their_feet():
    s = TOY.solids()
    for m in s.values():
        assert m.bounding_box()[2] == pytest.approx(0, abs=1e-6)
        assert m.slice(0.1).area() > 10
    assert s["ink"].min_gap(s["ground"], 10) >= 5.9
    assert TOY.supported_below == pytest.approx(TOY.low)


def test_groove_runs_along_the_seams_and_keeps_each_part_whole():
    grooved = ScrewBall("g", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                        segments=96, groove=0.4, groove_w=0.3)
    plain, cut = TOY.assembled(), grooved.assembled()
    for k in ("ink", "ground"):
        assert len(cut[k].decompose()) == 1
        assert 0 < plain[k].volume() - cut[k].volume() < 0.02 * plain[k].volume()
    assert (grooved.seam_groove ^ Manifold.sphere(12.0 - 0.41, 96)).volume() < 1e-3   # shallow


def test_round_seams_end_in_a_ledge_not_a_knife_edge():
    """Outside the hoop's seam, the ground stops where it would be thinner than RING_END."""
    wide = ScrewBall("w", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                     segments=96, inset=0.8)
    R, inner = wide.radius, wide.inset * wide.radius + wide.lattice.xy_gap
    z = math.sqrt(R * R - (inner + RING_END) ** 2)
    ground = wide.assembled()["ground"]
    assert len(ground.decompose()) == 1
    out = CrossSection.circle(R + 1, 96) - CrossSection.circle(inner - 0.01, 96)
    assert (ground.slice(z + 0.1) ^ out).area() < 1e-6
    assert (ground.slice(z - 0.1) ^ out).area() > 0.5


def test_band_raises_its_grid_round_the_middle_of_the_ground_only():
    grid = ("....", ".##.", "....")                   # a raised square in each period
    banded = ScrewBall("b", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                       segments=96, inset=0.8, band=grid, band_n=6, band_depth=0.4)
    a, cut = banded.assembled(), banded.band_cut
    assert len(a["ground"].decompose()) == 1
    assert len(cut.decompose()) == 1                   # its ground runs on from period to period
    assert (cut ^ a["ink"]).volume() < 1e-6
    cell = 2 * math.pi * 12.0 / 24                    # mm of equator per cell
    plain = ScrewBall("p", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                      segments=96, inset=0.8).assembled()
    taken = plain["ground"].volume() - a["ground"].volume()
    assert taken == pytest.approx(6 * 10 * cell ** 2 * 0.4, rel=0.15)   # 10 ground cells each
    _, _, z0, _, _, z1 = cut.bounding_box()
    assert 1.2 * cell < -z0 < z1 < 1.6 * cell         # lower walls laid back


def test_band_walls_do_not_overhang():
    """In the band, no face looks down steeper than its walls are laid back: band_wall from
    flat."""
    grid = ("....", ".##.", "....")
    banded = ScrewBall("b", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                       segments=96, inset=0.8, band=grid, band_n=6, band_depth=0.6)
    _, _, z0, _, _, z1 = banded.band_cut.bounding_box()
    mesh = banded.assembled()["ground"].to_mesh()
    v, t = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    keep = (size > 1e-6) & (tri[:, :, 2].min(1) > z0 - 0.01) & (tri[:, :, 2].max(1) < z1 + 0.01)
    nz = n[keep, 2] / size[keep]
    assert nz.min() >= -math.cos(math.radians(banded.band_wall)) - 0.02


# ------------------------------------------------------------------ getting it apart

def ringed() -> CrossSection:
    """The plus sign in a ring, the ring broken between its arms so the ground gets out."""
    ring = CrossSection.circle(0.9, 96) - CrossSection.circle(0.65, 96)
    slit = CrossSection.square((0.3, 2.2), center=True)
    for a in (45, 135):
        ring = ring - slit.rotate(a)
    return cross() + ring


HANDY = ScrewBall("h", ringed(), radius=12.0, twist=60.0, foot_r=6.0, divisions=60, segments=96,
                  inset=0.8, rings=(0.65, 1.0), dimple=1.5, dimple_r=4.5, grip=(0.65, 0.9),
                  grip_n=12, grip_w=1.2, grip_d=0.8, bevel=0.3)


def test_dimple_on_top_takes_ground_only_and_leaves_the_strokes_standing_in_it():
    a = HANDY.assembled()
    assert len(a["ground"].decompose()) == 1
    assert (HANDY.dimple_cut ^ a["ground"]).volume() < 1e-6
    _, _, z0, _, _, z1 = HANDY.dimple_cut.bounding_box()
    assert z0 > 0                                                    # on top: no overhang
    floor = HANDY.dimple_rim - 0.02
    inside = CrossSection.circle(HANDY.dimple_r - 0.1, 96)
    assert (a["ground"].slice(floor) ^ inside).area() < 1e-6
    assert (a["ink"].slice(floor) ^ inside).area() > 1.0             # what the thumb pushes
    assert (a["ground"].slice(HANDY.dimple_rim - HANDY.dimple - 0.05) ^ inside).area() > 0.5
    rim = CrossSection.circle(HANDY.dimple_r - 0.05, 96)            # upright, no knife edge
    assert (a["ground"].slice(HANDY.dimple_rim + 0.35) ^ rim).area() < 1e-6
    out = CrossSection.circle(HANDY.dimple_r + 0.4, 96) - CrossSection.circle(HANDY.dimple_r + 0.05, 96)
    whole = HANDY.ball.slice(HANDY.dimple_rim + 0.2) ^ out
    cut = (HANDY.ball - HANDY.dimple_cut).slice(HANDY.dimple_rim + 0.2) ^ out
    assert cut.area() == pytest.approx(whole.area(), rel=1e-3)      # nothing cut outside it


def test_grip_notches_the_ink_ring_but_not_by_a_crossing():
    a = HANDY.assembled()
    notches = HANDY.grip_cut.decompose()
    assert 0 < len(notches) < 2 * HANDY.grip_n
    assert len(a["ink"].decompose()) == 1
    for n in notches:
        _, _, z0, _, _, z1 = n.bounding_box()
        assert z0 > 0 or z1 < 0                                       # top or bottom
    for z in [k * 0.25 for k in range(-40, 41)]:                      # no lip, no sliver
        cs = a["ink"].slice(z)
        thin = cs - cs.offset(-0.2, JoinType.Round).offset(0.25, JoinType.Round)
        assert not [p for p in thin.decompose() if p.area() > 0.1], z


def test_bevel_opens_the_seams_at_the_foot_only():
    a, g = HANDY.assembled(), HANDY.gap
    low = -HANDY.low
    def gap_in(z0, z1):
        slab = Manifold.cube((40, 40, z1 - z0)).translate((-20, -20, z0))
        return (a["ink"] ^ slab).min_gap(a["ground"] ^ slab, 2.0)
    assert gap_in(low, low + 0.05) >= g + 0.8 * HANDY.bevel
    assert gap_in(low + HANDY.bevel + 0.2, low + 2) == pytest.approx(g, abs=0.03)


FLAT = ScrewBall("f", ringed(), radius=12.0, twist=60.0, foot_r=6.0, divisions=60, segments=96,
                 inset=0.8, rings=(0.65, 1.0), flats=(0.65, 0.9), notch=0.8, notch_lip=1.0)


def test_flat_levels_the_ring_band_underneath_both_colours_and_not_on_top():
    a, h = FLAT.assembled(), FLAT.flat_h
    s = 0.9 * FLAT.inset * FLAT.radius
    assert all(len(m.decompose()) == 1 for m in a.values())
    band = CrossSection.circle(s, 96) - CrossSection.circle(0.65 * FLAT.inset * FLAT.radius + 0.1, 96)
    whole = (a["ink"].slice(-h + 0.05) + a["ground"].slice(-h + 0.05)) ^ band
    assert whole.area() > 0.85 * band.area()
    for m in a.values():
        assert (m.slice(-h - 0.05) ^ band).is_empty()
    plain = replace(FLAT, flats=None, notch=0.0).assembled()
    for k in a:                                                     # top half as it was
        half = Manifold.cube((30, 30, 13)).translate((-15, -15, 0))
        assert (a[k] ^ half).volume() == pytest.approx((plain[k] ^ half).volume(), rel=1e-6)


def test_notch_within_the_band_and_the_parts_screw_apart_both_ways():
    a, h = FLAT.assembled(), FLAT.flat_h
    s = 0.9 * FLAT.inset * FLAT.radius
    z = -h + FLAT.notch_lip + 0.1
    inside = CrossSection.circle(s - FLAT.notch + 0.3, 96)
    assert (a["ink"].slice(z) - inside).is_empty()                  # the notch
    assert not (a["ink"].slice(z - 0.2) - inside).is_empty()        # the lip under it
    j = FLAT.lattice
    assert j.check_mechanics(a["ink"], a["ground"], steps=6) == []


# The layers of a slanted wall step out from it, and two parts' steps, out of line once the
# screw turns, rub. Sweeping the hole along the screw by `sweep` each way makes room for them.
# A ring: its round seams get nothing; the two sides of its cut get r * rate * sweep.
def ringed_cut():
    ring = CrossSection.circle(1.0, 96) - CrossSection.circle(0.6, 96)
    return ring - CrossSection.square((0.2, 3), center=True).translate((0, 1.5))


SWEPT = ScrewBall("s", ringed_cut(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                  segments=96, inset=0.8, rings=(0.6, 1.0), sweep=0.3)


def test_sweep_widens_the_gap_on_side_walls_not_on_round_seams():
    plain = replace(SWEPT, sweep=0.0)
    s = SWEPT.inset * SWEPT.radius
    extra = math.radians(SWEPT.rate) * SWEPT.sweep            # per mm out, tangentially
    wide, narrow_ = SWEPT.sections["hole"], plain.sections["hole"]
    assert (narrow_ - wide.offset(0.01, JoinType.Miter)).is_empty()  # simplify moves corners µm
    grown = wide - narrow_
    r0 = 0.6 * s + plain.lattice.xy_gap + 0.1                 # beside the round seams: none
    inside = CrossSection.circle(0.6 * s - plain.lattice.xy_gap - 0.1, 96)
    assert (grown ^ inside).area() < 1e-3
    side = (grown - CrossSection.circle(r0, 96)) ^ CrossSection.circle(s - 0.1, 96)
    assert side.area() == pytest.approx(2 * extra * ((s - 0.1) ** 2 - r0 ** 2) / 2, rel=0.05)
    assert ScrewBall("t", ringed_cut(), radius=12.0).sweep == 0.0


def test_swept_parts_keep_their_gap_and_slide_apart():
    a = SWEPT.assembled()
    assert [len(m.decompose()) for m in a.values()] == [1, 1]
    assert a["ink"].min_gap(a["ground"], 1.0) >= SWEPT.gap - 0.01
    assert not SWEPT.lattice.check_mechanics(a["ink"], a["ground"], steps=6)
    for poly in SWEPT.sections["hole"].to_polygons():           # nothing float32 would merge
        p = np.asarray(poly)
        assert np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).min() >= 0.9 * SWEEP_TOL

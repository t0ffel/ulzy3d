"""The naslakh ball: what is special to it. Its screw, widths and printing are checked in
checks/ through its joint and `supported_below`."""
import math
from dataclasses import replace

import pytest
from manifold3d import CrossSection, JoinType, Manifold

from figures.naslakh_ball_twist import model as f
from ulzy3d.joints.lattice import narrow
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.naslakh import RING_IN, naslakh

P = f.PIECE
R = P.radius


def test_names_match_the_solids():
    assert P.part_names() == list(P.solids()) == list(P.assembled()) == ["ink", "ground"]


def test_printed_parts_are_those_of_the_closed_ball_with_open_bottoms():
    """Nothing added to print them: each part's foot is open where the other's columns go."""
    for name, m in P.solids().items():
        assert m.volume() == pytest.approx(P.assembled()[name].volume(), rel=1e-6), name
        foot = m.slice(0.1)
        assert len(foot.decompose()) > 1                        # strips, held by a brim
        assert foot.area() < 0.6 * math.pi * P.foot_r ** 2


def test_a_45_mm_ball_on_two_feet():
    for name, m in P.solids().items():
        x0, y0, z0, x1, y1, z1 = m.bounding_box()
        assert z0 == pytest.approx(0, abs=1e-6) and z1 <= 2 * R
        assert m.slice(0.1).area() > 40, name                  # on the bed, with a brim
    assert 2 * R == 45.0 and 2 * P.foot_r == 22.0


@pytest.mark.parametrize("r", [2.5, 6.0, 9.5, 13.0, 15.5])
def test_from_above_the_ink_is_the_naslakh(r):
    """Out to where the twist is wholly undone (r < R / sqrt 2), the strokes seen on top are the
    sign's, with its lower stub; the ground is the rest, less the clearance."""
    drawn = naslakh(joined=True, ring_out=f.RING_OUT).scale((P.inset * R, P.inset * R))
    ring = CrossSection.circle(r, 512) - CrossSection.circle(r - 0.3, 512)
    z = math.sqrt(R * R - r * r) - 0.05
    ink, ground = (P.assembled()[k].slice(z) ^ ring for k in ("ink", "ground"))
    wrong = (ink - drawn) + (drawn ^ ring) - ink
    assert wrong.area() < 0.02 * ring.area()
    assert (ground ^ drawn).area() < 0.005 * ring.area()
    assert (ink + ground).area() > 0.8 * ring.area()           # the clearance at seams, no more


def test_twist_widths_and_gap():
    j = P.lattice
    assert P.twist == 75.0 and P.inset == 0.88 and j.wall == 1.6
    assert j.helix_deg(j.wall_r) < 35
    assert j.xy_gap > j.gap


def test_no_slivers_the_slicer_would_leave_out():
    """Thinner than a bead (0.4 mm) and bigger than a dab: none in any layer where the ball's
    side is steeper than 45 deg, so no knife edge where a part meets it at a slant. (Nearer the
    poles every layer of a dome ends in such a rim, and it prints as top or bottom skin.)"""
    steep = R / math.sqrt(2)
    for name, m in P.assembled().items():
        for z in [k * 0.25 for k in range(-int(4 * steep), int(4 * steep) + 1)]:
            cs = m.slice(z)
            thin = cs - cs.offset(-0.2, JoinType.Round).offset(0.25, JoinType.Round)
            big = [p.area() for p in thin.decompose() if p.area() > 0.1]
            assert not big, (name, z, big)


def test_the_white_hoop_is_thick_and_ends_in_ledges_three_beads_wide():
    """2.5 mm at most and 0.8 at its ledges, its strands peeled off, worst at the lower ledge
    over the supports."""
    inner = f.RING_OUT * P.inset * R + P.lattice.xy_gap
    assert R - inner > 3.4                                       # at the middle
    out = CrossSection.circle(R + 1, 384) - CrossSection.circle(inner - 0.05, 384)
    z = math.sqrt(R * R - (inner + P.hoop_end) ** 2)
    assert P.hoop_end == 1.2 and 9.5 < z < 10.0
    for side in (1, -1):
        ledge = P.assembled()["ground"].slice(side * (z - 0.05)) ^ out
        assert ledge.area() > 0.9 * math.pi * 2 * inner * P.hoop_end
        assert (P.assembled()["ground"].slice(side * (z + 0.05)) ^ out).is_empty()


def test_the_black_ring_is_as_wide_as_the_strokes_across():
    assert f.RING_OUT - RING_IN == pytest.approx(0.10)


def test_soyombo_meander_round_the_middle_leaves_the_hoop_a_wall():
    a, cut = P.assembled(), P.band_cut
    assert P.band == tuple(ORNAMENT1[1:-1]) and len(cut.decompose()) == 6
    assert (cut ^ a["ink"]).volume() < 1e-6                     # on the white part only
    behind = cut.min_gap(a["ink"], 3.0) - P.lattice.xy_gap      # hoop left behind the cut
    assert behind >= 2.3
    _, _, z0, _, _, z1 = cut.bounding_box()
    assert -5.5 < z0 < -4.5 and 4.5 < z1 < 5.5                  # ~10 mm, on the middle


def test_flat_ring_underneath_notched_to_pull_and_bevelled_feet():
    """Pushing and pulling, not turning, takes it apart: the black ring's underside is flat, a
    notch round its side to catch a finger, all within the ring, so the parts still screw apart
    both ways. The top keeps the ball's curve. No dish, no grip notches."""
    a, h, d = P.assembled(), P.flat_h, P.inset * R
    s = f.RING_OUT * d                                          # the ring's outside
    assert P.flats == (RING_IN, f.RING_OUT) and not P.grip and not P.dimple and P.notch == 1.2
    assert 13 < h < 14.5
    band = CrossSection.circle(s, 512) - CrossSection.circle(RING_IN * d + 0.1, 512)
    flat = (a["ink"].slice(-h + 0.05) + a["ground"].slice(-h + 0.05)) ^ band
    assert flat.area() > 0.9 * band.area()                      # whole, both colours
    for k in ("ink", "ground"):
        assert (a[k].slice(-h - 0.05) ^ band).is_empty()
    assert a["ink"].bounding_box()[3] <= s + 0.01               # nothing past the ring
    z = -h + P.notch_lip + 0.1                                  # in the notch
    ink = a["ink"].slice(z) ^ CrossSection.circle(s + 1, 512)
    assert (ink - CrossSection.circle(s - P.notch + 0.3, 512)).is_empty()
    under = a["ink"].slice(-h + P.notch_lip - 0.1)               # the lip it pulls on
    assert (under ^ (CrossSection.circle(s, 512) - CrossSection.circle(s - 1, 512))).area() > 50
    top = math.sqrt(R * R - (RING_IN * d + 1) ** 2)             # top: still the ball's curve
    assert P.ball.slice(top - 0.3).area() == pytest.approx(
        (a["ink"].slice(top - 0.3) + a["ground"].slice(top - 0.3)).offset(0.15, JoinType.Round)
        .area(), rel=0.03)
    assert P.bevel == 0.3


def test_side_walls_swept_for_the_layer_steps():
    """The hole swept 0.1 mm along the screw each way: the sides of the ring's cuts, 19 mm out,
    gain 0.055 mm, the round seams nothing; and the strips keep their 1.6 mm, which from 0.12 on
    the white strips beside the frets would not."""
    assert P.sweep == 0.1
    ring_cut = f.RING_OUT * P.inset * R
    assert math.radians(P.rate) * P.sweep * ring_cut == pytest.approx(0.055, abs=0.002)
    for k in ("ink", "ground"):
        assert not narrow(P.sections[k], P.wall), k
    assert narrow(replace(P, sweep=0.12).sections["ground"], P.wall)

    # narrow sees a strip that pinches through, not one with a free end that thins: that one
    # only erodes shorter. Opened by half a wall, a section loses every bit narrower than one,
    # free ends too. Swept, it may lose a sliver as thin as the sweep's own widening off what
    # it loses unswept (the ring's arc tips, the white tips by its inner seam), no more.
    def opened_off(cs):
        return cs - cs.offset(-P.wall / 2, JoinType.Round).offset(P.wall / 2, JoinType.Round)

    def thickest(cs):                                  # mm, across the thickest bit
        lo, hi = 0.0, 1.0
        for _ in range(12):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if not cs.offset(-m, JoinType.Round).is_empty() else (lo, m)
        return 2 * lo

    def new_loss(sweep, k):
        unswept = opened_off(replace(P, sweep=0.0).sections[k]).offset(0.05, JoinType.Round)
        return opened_off(replace(P, sweep=sweep).sections[k]) - unswept
    widening = math.radians(P.rate) * P.sweep * ring_cut
    for k in ("ink", "ground"):
        assert thickest(new_loss(P.sweep, k)) < widening + 0.01, k
    assert thickest(new_loss(0.15, "ground")) > 0.3          # there a free end does thin

"""The ball's steps, each on its own: a sphere, a sign projected through a chart, a screw, the seam,
its parts; and what the figure composed of them is and does, on the toy balls of balls.py.
test_golden.py holds the toys to their shapes."""
import math
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection, JoinType, Manifold

from balls import BAND_WALL, cross, ringed, ringed_cut, toy_ball
from ulzy3d.ball import (REACH, SWEEP_TOL, BallFigure, Orthographic, Part, Screw, Sphere,
                         Stereographic, carry, project)
from ulzy3d.ball.features import RING_END
from ulzy3d.joints.lattice import slide


def toy_seam(chart=Orthographic()):
    sphere = Sphere(12.0, 5.0, 96)
    return carry(project(cross(), chart, sphere, 0.92 * 12.0),
                 Screw.through(sphere, 60.0, 60), 0.2)


def test_seam_parts_lie_each_on_its_side_and_fill_the_ball_but_the_gap():
    s = toy_seam()
    ink, ground = s.part("ink"), s.part("ground")
    a, b = ink.solid(), ground.solid()
    ball = s.top.sphere.solid().volume()
    assert (a ^ b).volume() < 1e-6
    assert (a - ink.side).volume() < 1e-6
    assert (b - ground.side).volume() < 0.01    # the sphere's facets and the section's circle
    assert 0 < ball - a.volume() - b.volume() < 0.05 * ball
    with pytest.raises(ValueError, match="hoop"):
        s.part("hoop")


def test_part_refuses_an_addition_outside_its_side():
    side = Manifold.cube((2, 2, 2))
    p = Part("probe", side, side)
    with pytest.raises(ValueError, match="'probe'"):
        p.add(Manifold.cube((3, 3, 3)))


def test_part_applies_adds_then_cuts_in_order():
    a = Manifold.cube((2, 2, 2)); b = Manifold.cube((1, 1, 1))  # noqa: E702
    assert Part("p", a, a).cut(b).add(b).solid().volume() == pytest.approx(7.0)  # adds first


def test_stereographic_keeps_the_edge_and_has_a_limit_at_the_centre():
    f = lambda r: Stereographic().radial(np.asarray(r, float), 18.81, 22.5)  # noqa: E731
    assert f([18.81])[0] == pytest.approx(18.81, abs=1e-9)
    assert np.isfinite(f([0.0])[0]) and f([0.0])[0] == 0.0
    assert f([1e-6])[0] / 1e-6 == pytest.approx(
        22.5 / (18.81 / (2 * math.tan(math.asin(18.81 / 22.5) / 2))), rel=1e-4)
    assert np.all(np.diff(f(np.linspace(0, 18.81, 50))) > 0)


def test_stereographic_scalars_are_plain_floats():
    s = toy_seam(Stereographic())
    assert type(s.lattice.wall_r) is float and type(s.top.seam_r(0.5)) is float
    assert s.lattice.wall_r == pytest.approx(0.92 * 12.0 + 0.5)       # the edge stays


def test_screw_through_turns_by_the_twist_over_the_sphere():
    s = Screw.through(Sphere(12.0, 5.0), 60.0)
    assert s.rate == 60.0 / 24.0
    assert (s.start, s.height) == (-12.0 - REACH, 2 * (12.0 + REACH))
    assert s.turned(-12.0) == pytest.approx(s.rate * REACH)
    assert s.turned(12.0) - s.turned(-12.0) == pytest.approx(60.0)


def test_figure_makes_its_parts_when_first_asked_for_and_once():
    s, made = toy_seam(), []

    def make():
        made.append(1)
        return [s.part("ink"), s.part("ground")], {"none": Manifold()}
    fig = BallFigure("toy", s.top.sphere, s.top, s.screw, s, make)
    assert fig.seam.sections and not made
    assert fig.part_names() == ["ink", "ground"] and list(fig.features) == ["none"]
    fig.assembled()
    fig.members
    assert made == [1]


# ------------------------------------------------------------------ the whole ball

TOY = toy_ball(cross())


def test_toy_parts_are_one_piece_each_and_fill_the_ball():
    a = TOY.assembled()
    assert [len(m.decompose()) for m in a.values()] == [1, 1]
    gap = TOY.sphere.solid().volume() - sum(m.volume() for m in a.values())
    assert 0 < gap < 0.05 * TOY.sphere.solid().volume()


@pytest.mark.slow
def test_toy_joint_holds():
    (j,) = TOY.joints()
    j.verify()


@pytest.mark.slow
def test_sliding_clearance_catches_a_screw_a_little_off():
    """Turned 5% too fast as it slides, the ground closes in on the ink well before it hits it:
    the gap is lost first."""
    a = TOY.assembled()
    off = replace(TOY.seam.lattice, rate=1.05 * TOY.screw.rate)
    errs = off.check_mechanics(a["ink"], a["ground"], steps=12)
    tight = [e for e in errs if "gap" in e and "slid" in e]
    assert tight and tight[0].startswith(f"slid +{off.travel / 12:.1f} mm")
    assert not TOY.seam.lattice.check_mechanics(a["ink"], a["ground"], steps=12)


def test_toy_slides_only_along_its_screw():
    a = TOY.assembled()
    assert (a["ink"] ^ slide(a["ground"], 5.0, TOY.screw.rate)).volume() < 1e-3
    assert (a["ink"] ^ slide(a["ground"], 5.0, -TOY.screw.rate)).volume() > 1.0
    assert (a["ink"] ^ a["ground"].translate((0, 0, 5.0))).volume() > 1.0


def test_top_view_is_the_ornament():
    """On a ring of the top where the twist is wholly undone, the ink part is the ornament."""
    ink, R = TOY.assembled()["ink"], TOY.sphere.radius
    drawn = TOY.top.sign.scale((TOY.top.scale, TOY.top.scale))
    for r in (3.0, 5.0, 7.0):
        z = math.sqrt(R * R - r * r) - 0.05
        ring = CrossSection.circle(r, 256) - CrossSection.circle(r - 0.3, 256)
        seen = ink.slice(z) ^ ring
        assert (seen ^ ring).area() > 0                           # some ink on the ring
        assert ((seen - drawn) + (drawn ^ ring - seen)).area() < 0.03 * ring.area(), r


def test_without_twist_both_ends_show_the_ornament():
    ink = toy_ball(cross(), twist=0.0).assembled()["ink"]
    top, bottom = ink.slice(5.0), ink.slice(-5.0)
    assert (top - bottom).area() + (bottom - top).area() < 1e-6


def test_seen_height_is_the_top_until_it_is_steep():
    R, seen = TOY.sphere.radius, TOY.top.chart.seen
    r_k = R / math.sqrt(2)                                     # steep = 1
    for r in (0.0, 4.0, r_k):
        assert seen(r, R) == pytest.approx(math.sqrt(R * R - r * r))
    assert seen(R, R) == pytest.approx(math.sqrt(R * R - r_k * r_k) - (R - r_k))


def test_parts_stand_apart_on_their_feet():
    s = TOY.solids()
    for m in s.values():
        assert m.bounding_box()[2] == pytest.approx(0, abs=1e-6)
        assert m.slice(0.1).area() > 10
    assert s["ink"].min_gap(s["ground"], 10) >= 5.9
    assert TOY.supported_below == pytest.approx(TOY.sphere.low)


def test_round_seams_end_in_a_ledge_not_a_knife_edge():
    """Outside the hoop's seam, the ground stops where it would be thinner than RING_END."""
    wide = toy_ball(cross(), inset=0.8)
    R, inner = wide.sphere.radius, wide.top.seam_r(1.0) + wide.seam.lattice.xy_gap
    z = math.sqrt(R * R - (inner + RING_END) ** 2)
    ground = wide.assembled()["ground"]
    assert len(ground.decompose()) == 1
    out = CrossSection.circle(R + 1, 96) - CrossSection.circle(inner - 0.01, 96)
    assert (ground.slice(z + 0.1) ^ out).area() < 1e-6
    assert (ground.slice(z - 0.1) ^ out).area() > 0.5


def test_band_raises_its_grid_round_the_middle_of_the_ground_only():
    grid = ("....", ".##.", "....")                   # a raised square in each period
    banded = toy_ball(cross(), inset=0.8, band=grid, band_depth=0.4)
    a, cut = banded.assembled(), banded.features["band"]
    assert len(a["ground"].decompose()) == 1
    assert len(cut.decompose()) == 1                   # its ground runs on from period to period
    assert (cut ^ a["ink"]).volume() < 1e-6
    cell = 2 * math.pi * 12.0 / 24                    # mm of equator per cell
    plain = toy_ball(cross(), inset=0.8).assembled()
    taken = plain["ground"].volume() - a["ground"].volume()
    assert taken == pytest.approx(6 * 10 * cell ** 2 * 0.4, rel=0.15)   # 10 ground cells each
    _, _, z0, _, _, z1 = cut.bounding_box()
    assert 1.2 * cell < -z0 < z1 < 1.6 * cell         # lower walls laid back


def test_band_walls_do_not_overhang():
    """In the band, no face looks down steeper than its walls are laid back: BAND_WALL from
    flat."""
    grid = ("....", ".##.", "....")
    banded = toy_ball(cross(), inset=0.8, band=grid, band_depth=0.6)
    _, _, z0, _, _, z1 = banded.features["band"].bounding_box()
    mesh = banded.assembled()["ground"].to_mesh()
    v, t = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    keep = (size > 1e-6) & (tri[:, :, 2].min(1) > z0 - 0.01) & (tri[:, :, 2].max(1) < z1 + 0.01)
    nz = n[keep, 2] / size[keep]
    assert nz.min() >= -math.cos(math.radians(BAND_WALL)) - 0.02


# ------------------------------------------------------------------ getting it apart

BEVEL = 0.3
BEVELLED = toy_ball(ringed(), foot_r=6.0, inset=0.8, rings=(0.65, 1.0), bevel=BEVEL)


def test_bevel_opens_the_seams_at_the_foot_only():
    a, g = BEVELLED.assembled(), BEVELLED.seam.gap
    low = -BEVELLED.sphere.low
    def gap_in(z0, z1):
        slab = Manifold.cube((40, 40, z1 - z0)).translate((-20, -20, z0))
        return (a["ink"] ^ slab).min_gap(a["ground"] ^ slab, 2.0)
    assert gap_in(low, low + 0.05) >= g + 0.8 * BEVEL
    assert gap_in(low + BEVEL + 0.2, low + 2) == pytest.approx(g, abs=0.03)


NOTCH, LIP = 0.8, 1.0
FLAT = toy_ball(ringed(), foot_r=6.0, inset=0.8, rings=(0.65, 1.0), flats=(0.65, 0.9),
                notch=NOTCH, lip=LIP)


def test_flat_levels_the_ring_band_underneath_both_colours_and_not_on_top():
    a, h = FLAT.assembled(), FLAT.features["flat_z"]
    s = FLAT.top.seam_r(0.9)
    assert all(len(m.decompose()) == 1 for m in a.values())
    band = CrossSection.circle(s, 96) - CrossSection.circle(FLAT.top.seam_r(0.65) + 0.1, 96)
    whole = (a["ink"].slice(-h + 0.05) + a["ground"].slice(-h + 0.05)) ^ band
    assert whole.area() > 0.85 * band.area()
    for m in a.values():
        assert (m.slice(-h - 0.05) ^ band).is_empty()
    plain = toy_ball(ringed(), foot_r=6.0, inset=0.8, rings=(0.65, 1.0)).assembled()
    for k in a:                                                     # top half as it was
        half = Manifold.cube((30, 30, 13)).translate((-15, -15, 0))
        assert (a[k] ^ half).volume() == pytest.approx((plain[k] ^ half).volume(), rel=1e-6)


def test_notch_within_the_band_and_the_parts_screw_apart_both_ways():
    a, h = FLAT.assembled(), FLAT.features["flat_z"]
    s = FLAT.top.seam_r(0.9)
    z = -h + LIP + 0.1
    inside = CrossSection.circle(s - NOTCH + 0.3, 96)
    assert (a["ink"].slice(z) - inside).is_empty()                  # the notch
    assert not (a["ink"].slice(z - 0.2) - inside).is_empty()        # the lip under it
    j = FLAT.seam.lattice
    assert j.check_mechanics(a["ink"], a["ground"], steps=6) == []


# The layers of a slanted wall step out from it, and two parts' steps, out of line once the
# screw turns, rub. Sweeping the hole along the screw by `sweep` each way makes room for them.
# A ring: its round seams get nothing; the two sides of its cut get r * rate * sweep.
SWEPT = toy_ball(ringed_cut(), inset=0.8, rings=(0.6, 1.0), sweep=0.3)


def test_sweep_widens_the_gap_on_side_walls_not_on_round_seams():
    plain = toy_ball(ringed_cut(), inset=0.8, rings=(0.6, 1.0))
    s = SWEPT.top.edge
    extra = math.radians(SWEPT.screw.rate) * SWEPT.seam.sweep            # per mm out, tangentially
    wide, narrow_ = SWEPT.seam.sections["hole"], plain.seam.sections["hole"]
    assert (narrow_ - wide.offset(0.01, JoinType.Miter)).is_empty()  # simplify moves corners µm
    grown = wide - narrow_
    r0 = 0.6 * s + plain.seam.lattice.xy_gap + 0.1                 # beside the round seams: none
    inside = CrossSection.circle(0.6 * s - plain.seam.lattice.xy_gap - 0.1, 96)
    assert (grown ^ inside).area() < 1e-3
    side = (grown - CrossSection.circle(r0, 96)) ^ CrossSection.circle(s - 0.1, 96)
    assert side.area() == pytest.approx(2 * extra * ((s - 0.1) ** 2 - r0 ** 2) / 2, rel=0.05)
    assert carry(SWEPT.top, SWEPT.screw).sweep == 0.0        # none unless asked for


def test_swept_parts_keep_their_gap_and_slide_apart():
    a = SWEPT.assembled()
    assert [len(m.decompose()) for m in a.values()] == [1, 1]
    assert a["ink"].min_gap(a["ground"], 1.0) >= SWEPT.seam.gap - 0.01
    assert not SWEPT.seam.lattice.check_mechanics(a["ink"], a["ground"], steps=6)
    for poly in SWEPT.seam.sections["hole"].to_polygons():           # nothing float32 would merge
        p = np.asarray(poly)
        assert np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).min() >= 0.9 * SWEEP_TOL

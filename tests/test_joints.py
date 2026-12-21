"""The joint primitives' verification contracts, with negative controls. Every figure's own
joints are verified in checks/test_every_figure.py."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d.chain import Chain
from ulzy3d.fidget import TwistFidget
from ulzy3d.gridhinge import GridHinge
from ulzy3d.joints import (
    BayonetSocket,
    CantileverSnap,
    DiamondDetent,
    GimbalRings,
    RampBarb,
    RevoluteHinge,
    PlanetaryGears,
    RollerBearing,
    ScrewSlideJoint,
    TBarJoint,
    box,
    cantilever_strain,
    max_cantilever_deflection,
    squeezes,
    verify_all,
)
from ulzy3d.joints.bayonet import height_to_hold
from ulzy3d.joints.solids import moved
from ulzy3d.ornaments import ORNAMENT1_SECTION


# =============================== Beam Deflection & Strain Formula Invariants


def test_cantilever_beam_formulas_are_reciprocal():
    width, lever = 1.3, 12.0
    max_d = max_cantilever_deflection(width, lever, max_strain=0.02)
    assert cantilever_strain(max_d, width, lever) == pytest.approx(0.02)
    # Strain scales linearly with deflection & width, inversely with lever^2
    s0 = cantilever_strain(1.0, width, lever)
    assert cantilever_strain(2.0, width, lever) == pytest.approx(2 * s0)
    assert cantilever_strain(1.0, 2 * width, lever) == pytest.approx(2 * s0)
    assert cantilever_strain(1.0, width, 2 * lever) == pytest.approx(s0 / 4)


def test_cantilever_beam_rejects_nonpositive_geometry():
    with pytest.raises(ValueError):
        cantilever_strain(1.0, 0.0, 10.0)
    with pytest.raises(ValueError):
        cantilever_strain(1.0, 1.3, 0.0)
    with pytest.raises(ValueError):
        max_cantilever_deflection(1.3, -5.0)


# ====================== New Piece / Fidget Automatic Synthesis Verification


class HingedSnapCuff:
    """Standalone two-piece hinged snap cuff built purely from RevoluteHinge + CantileverSnap,
    demonstrating that a brand-new jewelry piece gets full mechanical verification via verify_all."""
    W = 12.0
    T = 3.6
    SIDE_WALL = 1.2
    END_WALL = 1.4
    FIT = 0.2
    BOX_L = 20.0
    CAV_TOP = 2.3
    NECK = 2.0
    ROOT = 2.5
    PRONG_W = 1.25
    BARB_LEN = 2.4
    BARB_Z = (1.0, 2.0)
    WIN_Z = (0.9, 2.3)

    def __init__(self):
        self.hinge = RevoluteHinge(thickness=self.T)
        self.cav_l = self.BOX_L - self.END_WALL
        self.cav_w = self.W - 2 * self.SIDE_WALL
        self.tongue_w = self.cav_w - 2 * self.FIT
        self.tongue_t = self.CAV_TOP - self.FIT
        self.tongue_l = self.cav_l - 0.3
        self.barb_h = self.FIT + self.SIDE_WALL
        self.barb_x = self.tongue_l - 0.4 - self.BARB_LEN
        self.win_x = (self.barb_x - 0.15, self.barb_x + self.BARB_LEN + 0.3)
        self.barb = RampBarb(
            height=self.barb_h,
            length=self.BARB_LEN,
            z_range=self.BARB_Z,
            prong_w=self.PRONG_W,
            fit=self.FIT,
        )
        self.snap = CantileverSnap(
            prong_w=self.PRONG_W,
            prong_l=self.tongue_l,
            prong_t=self.tongue_t,
            outer_w=self.tongue_w,
            deflection=self.barb_h,
            lever=self.barb_x - self.ROOT,
            fit=self.FIT,
            detent=self.barb,
        )
        self.hx = self.BOX_L + self.hinge.d
        self.tongue_x0 = self.hx + self.hinge.d

    def catch_piece(self):
        b = box(0, self.BOX_L, 0, self.W, 0, self.T)
        b -= box(-1, self.cav_l, self.SIDE_WALL, self.W - self.SIDE_WALL, -1, self.CAV_TOP)
        b -= box(self.win_x[0], self.win_x[1], -1, self.W + 1, *self.WIN_Z)
        return b + self.hinge.outer_knuckles(self.BOX_L, self.W)

    def tongue_piece(self, squeeze: float = 0.0):
        x0 = self.tongue_x0
        yc = self.W / 2
        m = x0 + self.NECK
        t = box(x0, m, 0, self.W, 0, self.T)
        t += box(x0, m + self.ROOT, yc - self.tongue_w / 2, yc + self.tongue_w / 2, 0, self.tongue_t)
        t += self.snap.fork(
            x0, m, yc, z0=0.0,
            tooth_fn=lambda side, edge: self.barb.barb(m + self.barb_x, edge, side),
            squeeze=squeeze,
        )
        return t + self.hinge.middle_knuckle(x0, self.W)

    def joints(self):
        catch = self.catch_piece()
        tongue_0 = self.tongue_piece(0.0)
        catch_closed = moved(catch, self.tongue_x0 + self.NECK)
        return [
            self.hinge.bind({"a": catch, "b": tongue_0}, axis_x=self.hx, max_angle=45.0, name="cuff/hinge"),
            self.snap.bind(
                {"catch": catch_closed, "prong": tongue_0},
                CantileverSnap.linear_trajectory(self.tongue_l + 0.5, step=0.5),
                prong_fn=self.tongue_piece,
                release_squeeze=self.barb_h,
                retain_offsets=[(0.5, 0.0, 0.0), (0.0, 0.0, -0.4), (0.0, 0.0, 0.4)],
                name="cuff/snap",
            ),
        ]


@pytest.mark.slow
def test_new_jewelry_piece_gets_full_simulation_automatically():
    verify_all(HingedSnapCuff())


@pytest.mark.slow
def test_new_twist_fidget_gets_full_simulation_automatically():
    bead_joint = ScrewSlideJoint(
        height=24.0,
        n_wedges=8,
        twist_rate=2.0,
        hole_r=2.0,
        sector_r=20.0,
        gap=0.4,
        joint_r=8.5,
        stop_zone=(2.0, 22.0),
    )
    bead = TwistFidget(
        "twist_bead",
        [(13.5, 0), (16.5, 6), (17.5, 12), (16.0, 18), (13.5, 24)],
        bead_joint,
        revolve_segments=96,
    )
    verify_all(bead)


# ========================================= Negative Controls: RevoluteHinge


def test_revolute_hinge_invariants_catch_bad_parameters():
    base = RevoluteHinge()
    assert not base.check_invariants()

    tight_pin = replace(base, pin_r=base.pin_hole_r - 0.20)
    assert any("radial pin clearance" in e for e in tight_pin.check_invariants())

    thin_skin = replace(base, thickness=2.8)  # zc=1.4 -> skin 0.25 < 0.6
    assert any("knuckle skin" in e for e in thin_skin.check_invariants())

    small_knuckle = replace(base, knuckle_r=1.9)  # wall 0.75 < 1.2
    assert any("radial knuckle wall" in e for e in small_knuckle.check_invariants())

    tight_gap = replace(base, edge_gap=0.1, axial_gap=0.1)
    errs = tight_gap.check_invariants()
    assert any("edge_gap" in e for e in errs) and any("axial_gap" in e for e in errs)


def test_grid_hinge_invariants_add_the_recess_wall():
    base = GridHinge()
    assert not base.check_invariants()

    thin_wall = replace(base, hinge_wall=1.0)
    assert any("hinge_wall" in e for e in thin_wall.check_invariants())

    tight_pin = replace(base, pin_r=base.pin_hole_r - 0.20)  # the plain hinge's checks still run
    assert any("radial pin clearance" in e for e in tight_pin.check_invariants())


def test_chain_hinges_are_checked_for_the_recess_wall():
    class ThinWall(Chain):
        HINGE_WALL = 1.0

    hinge = ThinWall(ORNAMENT1_SECTION).joints()[0]
    assert any("hinge_wall" in e for e in hinge.check_invariants())


def test_revolute_hinge_mechanics_catch_jam_and_missing_capture():
    h = RevoluteHinge()
    w = 12.0
    left = box(0, 8, 0, w, 0, h.thickness) + h.outer_knuckles(8, w)
    x_right = 8 + 2 * h.d
    right = box(x_right, x_right + 8, 0, w, 0, h.thickness) + h.middle_knuckle(x_right, w)
    hx = 8 + h.d

    # Valid baseline passes
    h.verify({"a": left, "b": right}, hx, max_angle=45.0)

    # Obstructing tab over the hinge blocks rotation at 30 deg
    blocked_left = left + box(8, hx + 0.5, 0, 2.0, h.thickness, h.thickness + 2.0)
    right_tall = right + box(x_right - 0.3, x_right + 4, 0, 2.0, h.thickness, h.thickness + 2.0)
    errs = h.check_mechanics({"a": blocked_left, "b": right_tall}, hx, max_angle=45.0)
    assert any("jams" in e for e in errs)

    # Removing the pin breaks X/Z translational capture
    seg = h.seg(w)
    pinless_left = (
        box(0, 8, 0, w, 0, h.thickness)
        + h.knuckle(hx, 7.9, 0, seg)
        + h.knuckle(hx, 7.9, w - seg, w)
    )
    errs_no_pin = h.check_mechanics({"a": pinless_left, "b": right}, hx, max_angle=30.0)
    assert any("not captured along +x" in e for e in errs_no_pin)


# ========================== Negative Controls: CantileverSnap & Detents


def test_cantilever_snap_invariants_catch_overstrain_and_detent_flaws():
    detent = DiamondDetent(tooth_h=0.8, groove_gap=0.3, length=3.0, fit=0.2, thickness=3.6)
    good = CantileverSnap(
        prong_w=1.4, prong_l=11.0, prong_t=3.6, outer_w=9.0,
        deflection=0.8, lever=9.5, fit=0.2, detent=detent,
    )
    assert not good.check_invariants()

    # Short lever arm -> PLA bending strain > 2%
    stiff = replace(good, lever=5.0)
    assert any("strain" in e for e in stiff.check_invariants())

    # Slot too narrow for both prongs to deflect inward simultaneously
    cramped = replace(good, outer_w=4.0)  # slot = 4.0 - 2.8 = 1.2 < 2 * 0.8
    assert any("slot_width" in e for e in cramped.check_invariants())

    # Diamond groove gap too tight -> normal clearance < MIN_GAP
    tight_detent = replace(detent, groove_gap=0.15)  # normal_gap = 0.106 < 0.2
    assert any("normal gap" in e for e in replace(good, detent=tight_detent).check_invariants())

    # Thin vertical lips above/below diamond groove
    thin_lip_detent = replace(detent, thickness=3.0)  # 1.5 - 1.1 = 0.4 < 0.6
    assert any("vertical lip" in e for e in replace(good, detent=thin_lip_detent).check_invariants())

    # Shallow ramp barb won't engage past fit
    bad_barb = RampBarb(height=0.15, length=2.5, z_range=(1.0, 2.0), prong_w=1.3, fit=0.2)
    assert any("will not catch" in e for e in bad_barb.check_invariants())


@pytest.mark.slow
def test_cantilever_snap_mechanics_catch_jam_nonlatch_and_noflex():
    cuff = HingedSnapCuff()
    catch_closed = moved(cuff.catch_piece(), cuff.tongue_x0 + cuff.NECK)
    traj = CantileverSnap.linear_trajectory(cuff.tongue_l + 0.5, step=1.0)

    # 1. Barbless prongs never flex and fail pull retention
    x0 = cuff.tongue_x0
    m = x0 + cuff.NECK
    yc = cuff.W / 2

    def barbless(sq: float):
        t = box(x0, m, 0, cuff.W, 0, cuff.T)
        t += cuff.snap.fork(x0, m, yc, z0=0.0, tooth_fn=None, squeeze=sq)
        return t

    errs_noflex = cuff.snap.check_mechanics(
        {"catch": catch_closed, "prong": barbless(0.0)}, traj, prong_fn=barbless
    )
    assert any("never deflect" in e for e in errs_noflex)
    assert any("fails to retain" in e for e in errs_noflex)

    # 2. Catch without side windows keeps prongs permanently squeezed when closed (no latch)
    windowless = box(0, cuff.BOX_L, 0, cuff.W, 0, cuff.T)
    windowless -= box(-1, cuff.cav_l, cuff.SIDE_WALL, cuff.W - cuff.SIDE_WALL, -1, cuff.CAV_TOP)
    windowless_closed = moved(windowless, cuff.tongue_x0 + cuff.NECK)
    errs_nonlatch = cuff.snap.check_mechanics(
        {"catch": windowless_closed, "prong": cuff.tongue_piece(0.0)},
        traj,
        prong_fn=cuff.tongue_piece,
    )
    assert any("fails to latch" in e for e in errs_nonlatch)

    # 3. Solid plug inside cavity jams insertion altogether
    jammed_closed = moved(box(0, cuff.BOX_L, 0, cuff.W, 0, cuff.T), cuff.tongue_x0 + cuff.NECK)
    # every squeeze collides, so each pose tries them all: a few poses and squeezes will do
    errs_jam = cuff.snap.check_mechanics(
        {"catch": jammed_closed, "prong": cuff.tongue_piece(0.0)},
        traj[::4],
        prong_fn=cuff.tongue_piece,
        squeeze_step=0.5,
    )
    assert any("jams" in e for e in errs_jam)


class _Overlap:
    """Stand-in solid: `a ^ b` has volume while the prong is squeezed to a colliding value."""
    def __init__(self, squeeze, collides, log):
        self.squeeze, self.collides, self.log = squeeze, collides, log

    def __xor__(self, other):
        self.log.append(self.squeeze)
        return SimpleNamespace(volume=lambda: float(self.collides(self.squeeze)))


def _sweep(collides_at):
    """Sweep one pose per `collides_at` predicate; returns (needed squeezes, collision checks)."""
    snap, log = HingedSnapCuff().snap, []
    traj = [(i, lambda _, sq, c=c: (_Overlap(sq, c, log), None)) for i, c in enumerate(collides_at)]
    return [need for _, need in snap.sweep_insertion(None, lambda sq: sq, traj)], log


def test_sweep_finds_minimum_squeeze_with_few_checks():
    needs = [0.0, 0.0, 0.3, 0.6, 1.0, 1.0, 1.0, 0.9, 0.4, 0.0, 0.0]
    found, log = _sweep([lambda sq, n=n: sq < n for n in needs])
    assert found == needs
    from_zero = sum(round(n / 0.1) + 1 for n in needs)
    assert len(log) < 0.75 * from_zero


def test_sweep_reports_a_jam_only_after_trying_every_squeeze():
    tries = squeezes(HingedSnapCuff().snap.max_squeeze)
    found, log = _sweep([lambda sq: sq < 0.5, lambda sq: True, lambda sq: sq < 0.2])
    assert found == [0.5, None, 0.2]
    assert set(log) == set(tries)
    # only a squeeze below the last pose's is free: not a jam
    assert _sweep([lambda sq: sq < 0.5, lambda sq: sq != 0.2])[0] == [0.5, 0.2]


# =========================================== Negative Controls: TBarJoint


def test_tbar_joint_invariants_and_mechanics():
    j = TBarJoint(thickness=3.6, width=12.0)
    assert not j.check_invariants()

    ring = j.cut_pocket(box(0, j.pocket_len + 3.0, 0, j.width, 0, j.thickness), 0.0)
    toggle = box(-2.0, 0.0, 0, j.width, 0, j.thickness) + j.build_tbar(-2.0, 0.0)
    j.verify({"pocket": ring, "bar": toggle}, x_mouth_closed=0.0)

    # Invariant failures: thin roof, narrow bearing, tiny window
    assert any("roof thickness" in e for e in replace(j, roof_z=3.2).check_invariants())
    assert any("bearing width" in e for e in replace(j, width=7.5).check_invariants())
    assert any("release window" in e for e in replace(j, lip=4.0).check_invariants())

    # Mechanics failure: floor across underside blocks drop-in insertion
    blocked_ring = ring + box(j.end_wall, j.end_wall + 2.0, 0, j.width, 0, 0.4)
    assert any("jams" in e for e in j.check_mechanics({"pocket": blocked_ring, "bar": toggle}))

    # Mechanics failure: full-width open top lets bar escape upward
    roofless = ring - box(-1, j.pocket_len + 1, 0, j.width, j.roof_z - 0.1, j.thickness + 1)
    assert any("escapes upward" in e for e in j.check_mechanics({"pocket": roofless, "bar": toggle}))


# ====================================== Negative Controls: ScrewSlideJoint


def test_screw_slide_joint_invariants_catch_bad_dovetail():
    base = ScrewSlideJoint(height=20.0, n_wedges=8)
    assert not base.check_invariants()

    # Sub-minimum clearance
    assert any("min_gap" in e for e in replace(base, gap=0.1).check_invariants())

    # Head no wider than neck -> won't hook slot shoulders
    unhooked = replace(base, head_w=base.neck_w + 0.1)
    assert any("no hooking shoulder" in e for e in unhooked.check_invariants())

    # Thin tongue neck -> fails 2D morphological wall check
    thin_neck = replace(base, neck_w=1.0, head_w=2.8)
    assert any("morphological survival" in e for e in thin_neck.check_invariants())


def _wedge_parts(wedges):
    return {f"wedge{k}": w for k, w in enumerate(wedges)}


@pytest.mark.slow
def test_screw_slide_joint_mechanics_catch_coarse_faceting_and_uncaptured_sectors():
    # Coarse vertical slicing (2 divisions over 30 mm with 4.5 deg/mm twist -> 67.5 deg/slice)
    # both shrinks 3D min_gap and binds on off-slice-grid screw motions.
    coarse = ScrewSlideJoint(
        height=30.0,
        n_wedges=8,
        twist_rate=4.5,
        sector_r=16.0,
        slices_per_mm=0.07,
    )
    errs = coarse.check_mechanics(_wedge_parts(coarse.build_wedges()))
    assert any("wedge0 to wedge1" in e and "gap" in e for e in errs)
    assert any("screw slide jams" in e for e in errs)

    # Plain sectors with no dovetails fail 3D radial capture
    plain = ScrewSlideJoint(height=20.0, n_wedges=6, neck_w=0.01, neck_l=0.01,
                            head_w=0.02, head_l=0.01, head_s=0.005)
    plain_wedges = _wedge_parts([
        plain.build_wedges()[k]
        for k in range(plain.n_wedges)
    ])
    assert any("not captured radially" in e for e in plain.check_mechanics(plain_wedges))


STOPPED = ScrewSlideJoint(height=30.0, n_wedges=8, sector_r=16.0, stop_zone=(2.0, 28.0))


@pytest.mark.slow
def test_screw_slide_joint_mechanics_catch_wedges_that_slide_apart():
    STOPPED.verify(_wedge_parts(STOPPED.build_wedges()))

    # no end stops: every wedge slides out of both neighbours
    endless = replace(STOPPED, stop_zone=None)
    errs = endless.check_mechanics(_wedge_parts(endless.build_wedges()))
    assert len([e for e in errs if "slides right out" in e]) == 2 * endless.n_wedges
    assert len(errs) == 2 * endless.n_wedges          # and nothing else is wrong with it

    # a body that leaves the grooves open at the top: only the way up is free
    lid_off = [w.trim_by_plane((0, 0, -1), -20.0) for w in STOPPED.build_wedges()]
    errs = STOPPED.check_mechanics(_wedge_parts(lid_off))
    out = [e for e in errs if "slides right out" in e]
    assert len(out) == STOPPED.n_wedges and all("up" in e for e in out)

    # stops no deeper than the play in the seam are dodged by leaning the wedge over
    shallow = replace(STOPPED, stop_l=0.1)
    assert any("gives way" in e for e in shallow.check_mechanics(_wedge_parts(shallow.build_wedges())))


POSTED = replace(STOPPED, post_r=4.0)


def test_screw_post_belongs_to_one_wedge():
    assert not POSTED.check_invariants()
    disc = CrossSection.circle(POSTED.post_r, 64)
    assert (POSTED.wedge_section(0) ^ disc).area() == pytest.approx(disc.area(), rel=0.01)
    clear = disc.offset(POSTED.gap - 0.01, JoinType.Round, 2, 64)
    for k in range(1, POSTED.n_wedges):
        assert (POSTED.wedge_section(k) ^ clear).area() < 1e-6, k


@pytest.mark.slow
def test_screw_post_lets_every_wedge_slide_round_it():
    assert not POSTED.check_mechanics(_wedge_parts(POSTED.build_wedges()))


def test_screw_post_too_wide_is_refused():
    errs = replace(STOPPED, post_r=7.0).check_invariants()
    assert any("post" in e for e in errs)


def test_screw_slide_joint_invariants_catch_bad_stops():
    assert not STOPPED.check_invariants()
    assert any("no travel" in e for e in replace(STOPPED, stop_zone=(2.0, 6.0)).check_invariants())
    assert any("stop groove" in e for e in replace(STOPPED, n_wedges=12, stop_wall=0.5,
                                                   stop_l=3.0).check_invariants())


# ======================================== Negative Controls: RollerBearing


def test_roller_bearing_invariants_catch_bad_parameters():
    base = RollerBearing()
    assert not base.check_invariants()
    for change, message in [(dict(gap=0.25), "across the flanks"),
                            (dict(between=0.1), "apart"),
                            (dict(wall=1.0), "race wall"),
                            (dict(flank=0.8), "overhang"),
                            (dict(height=4.4), "no waist"),
                            (dict(r_end=0.6), "stick to the bed"),
                            (dict(r_mid=0.5, flank=2.4, end=1.0), "waists"),
                            (dict(r_mid=2.4), "do not catch"),
                            (dict(between=2.0), "bunch up"),
                            (dict(n_rollers=5), "no room")]:
        assert any(message in e for e in replace(base, **change).check_invariants()), message


def test_roller_bearing_invariants_catch_bad_flat_steps():
    rail = RollerBearing(flank=0.0, lip=0.4)
    assert not rail.check_invariants()
    for change, message in [(dict(lip=0.2), "two layers"),
                            (dict(r_mid=1.2), "max_cantilever"),
                            (dict(gap=0.15), "min_gap"),
                            (dict(lip=2.5), "no waist")]:
        assert any(message in e for e in replace(rail, **change).check_invariants()), message


def _roller_parts(inner: Manifold, outer: Manifold, rollers: list[Manifold]) -> dict[str, Manifold]:
    return {"inner": inner, "outer": outer, **{f"roller{k}": r for k, r in enumerate(rollers)}}


@pytest.mark.slow
def test_roller_bearing_on_flat_rails_leans_less():
    """8s on flat rails hold a roller upright where hourglasses on slopes let it lean."""
    slopes = RollerBearing()
    rail = replace(slopes, flank=0.0, lip=0.4)
    inner, outer, rollers = rail.build()
    assert not rail.check_mechanics(_roller_parts(inner, outer, rollers))
    assert rail._lean(inner, outer, rollers[0]) <= slopes._lean(*slopes.build()[:2],
                                                                 slopes.build()[2][0]) - 8


@pytest.mark.slow
def test_roller_bearing_mechanics_catch_loose_jammed_and_fused_bearings():
    base = RollerBearing()
    inner, outer, rollers = base.build()
    base.verify(_roller_parts(inner, outer, rollers))

    # straight rollers in straight races: nothing holds anything
    straight = replace(base, r_mid=base.r_end, foot=0.0)
    errs = straight.check_mechanics(_roller_parts(*straight.build()))
    for way in ("up", "down"):
        assert f"inner race falls out {way}" in errs and f"rollers fall out {way}" in errs

    # long shallow flanks hold, but let the races rattle
    loose = replace(base, r_mid=2.2, end=1.0, flank=2.5)
    assert any("slides" in e for e in loose.check_mechanics(_roller_parts(*loose.build())))

    # barrels in grooves, as first printed: they fell over
    barrels = replace(base, r_mid=base.r_end, r_end=base.r_mid)
    assert barrels.check_mechanics(_roller_parts(*barrels.build())) == ["rollers lean over 90 deg > 22 deg"]

    # something on the outer race reaches over the rollers: free as printed, not when turned
    peg = Manifold.cylinder(1.0, 0.5).translate((base.pitch_r + 2.9, 0, base.height - 1.0))
    finger = outer + peg.rotate((0, 0, 180 / base.n_rollers))
    assert any("jams" in e for e in base.check_mechanics(_roller_parts(inner, finger, rollers)))

    fat = [k.scale((1.1, 1.1, 1.0)) for k in rollers]
    assert any("mm <" in e for e in base.check_mechanics(_roller_parts(inner, outer, fat)))
    assert base.check_mechanics(_roller_parts(inner, outer, rollers[1:])) == ["expected 18 rollers, got 17"]


@pytest.mark.slow
def test_roller_bearing_dodging_escape_catches_lip_play():
    """With lip=0.2 on the default hourglass bearing, dodging finds 1.1 mm play (naive no-dodge
    finds 0.6 mm), so max_play=1.0 must still report the race sliding."""
    bearing = replace(RollerBearing(), lip=0.2, max_play=1.0)
    errs = bearing.check_mechanics(_roller_parts(*bearing.build()))
    assert "inner race slides 1.1 mm up > 1.0 mm" in errs
    assert "inner race slides 1.1 mm down > 1.0 mm" in errs


# ---------- RollerBearing as it moves: rollers bunch up, the inner race slides into their gap

SLOPES = RollerBearing()        # hourglasses: the first printed spinner, a gap wider than a roller
RAILS = replace(SLOPES, between=0.23, r_mid=1.885, r_end=2.985, wall=2.165, flank=0.0, lip=0.4)
MOVING = pytest.mark.parametrize("b", [SLOPES, RAILS], ids=["slopes", "rails"])


def _bunched(b: RollerBearing, out: float = 0.0) -> tuple[list[Manifold], float]:
    """The rollers pushed together round the ring, touching, and `out` mm outwards; and the
    angle (deg) of the middle of the gap they leave."""
    roller = b.build()[2][0].translate((out, 0, 0))
    step = 2 * np.degrees(np.arcsin(b.r_max / b.pitch_r))
    return ([roller.rotate((0, 0, k * step)) for k in range(b.n_rollers)],
            ((b.n_rollers - 1) * step + 360) / 2)


def _measured_shift(b: RollerBearing) -> float:
    """How far the inner race slides towards the bunched rollers' gap, the rollers pressed
    against the outer race, to 0.01 mm."""
    rollers, deg = _bunched(b, out=b.gap)
    ring = Manifold.batch_boolean(rollers, OpType.Add)
    inner = b.build()[0]
    u = np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0
    for d in np.arange(0.01, 2 * b.r_max, 0.01):
        if (inner.translate(tuple(d * np.array(u))) ^ ring).volume() > 1e-3:
            return float(d - 0.01)
    raise AssertionError("the inner race slides right across")


def _slips_out(b: RollerBearing, inner: Manifold, outer: Manifold, roller: Manifold) -> bool:
    """Whether the roller, at angle 0, gets out upwards, dodging sideways as it likes."""
    xs = np.linspace(-3 * b.gap - 1.0, 3 * b.gap + 1.0, 41)
    for z in np.arange(0.1, b.height + 0.1, 0.1):
        moved = [roller.translate((x, 0, z)) for x in xs]
        if not any((m ^ inner).volume() < 1e-3 and (m ^ outer).volume() < 1e-3 for m in moved):
            return False
    return True


def _measured_hold(b: RollerBearing, shift: float) -> float:
    """How much thinner (mm across) the ends of the roller on the far side from the gap must be
    to slip out, the inner race shifted away from it: bisection on the roller's scale."""
    inner, outer, rollers = b.build()
    inner = inner.translate((-shift, 0, 0))
    roller = rollers[0].translate((-b.pitch_r, 0, 0))

    def slips(f):
        return _slips_out(b, inner, outer, roller.scale((f, f, 1.0)).translate((b.pitch_r, 0, 0)))
    lo, hi = 0.5, 1.0           # slips at lo, held at hi
    assert slips(lo) and not slips(hi)
    while (hi - lo) * 2 * b.r_end > 0.02:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if slips(mid) else (lo, mid)
    return 2 * b.r_end * (1 - hi)


@MOVING
def test_roller_bearing_bunched_gap_is_what_the_rollers_leave(b):
    rollers, _ = _bunched(b)
    gap = rollers[-1].min_gap(rollers[0], 20.0)
    assert gap == pytest.approx(b.bunched_gap, abs=0.05)
    assert (gap < 2 * b.r_max) == (b is RAILS)      # the slopes left room for another roller


@pytest.mark.slow
@MOVING
def test_roller_bearing_shift_and_hold_are_what_the_geometry_gives(b):
    """Measured on the solids, not from the formulas."""
    shift = _measured_shift(b)
    assert shift == pytest.approx(b.shift, abs=0.05)
    assert _measured_hold(b, shift) == pytest.approx(b.hold, abs=0.1)


# ======================================= Negative Controls: PlanetaryGears


def test_planetary_gears_invariants_catch_bad_parameters():
    base = PlanetaryGears()
    assert not base.check_invariants()
    for change, message in [(dict(n_planets=5), "evenly"),
                            (dict(planet_teeth=10), "tooth would meet tooth"),
                            (dict(gap=0.22), "across the flanks"),
                            (dict(n_planets=8), "apart"),
                            (dict(wall=1.0), "wall 1.00"),
                            (dict(bore=6.0), "planet body"),
                            (dict(wall=8.0), "no room"),
                            (dict(helix_deg=50.0), "overhang"),
                            (dict(tooth=1.2), "tips"),
                            (dict(helix_deg=5.0), "too little to lock")]:
        assert any(message in e for e in replace(base, **change).check_invariants()), message


def _gear_parts(hub: Manifold, ring: Manifold, planets: list[Manifold]) -> dict[str, Manifold]:
    return {"hub": hub, "ring": ring, **{f"planet{k}": p for k, p in enumerate(planets)}}


@pytest.mark.slow
def test_planetary_gears_mechanics_catch_loose_jammed_and_fused_gears():
    base = PlanetaryGears()
    hub, ring, planets = base.build()
    base.verify(_gear_parts(hub, ring, planets))

    # something on the ring reaches over the planets: free as printed, not when turned
    post = (Manifold.cylinder(1.0, 0.5).translate((base.orbit_r, 0, base.height - 1.0))
            .rotate((0, 0, 180 / base.n_planets)))
    assert any("ring jams" in e for e in base.check_mechanics(_gear_parts(hub, ring + post, planets)))

    # a planet put in half a tooth off
    off = (planets[0].translate((-base.orbit_r, 0, 0)).rotate((0, 0, 180 / base.planet_teeth))
           .translate((base.orbit_r, 0, 0)))
    errs = base.check_mechanics(_gear_parts(hub, ring, [off, *planets[1:]]))
    assert any("planet0 to hub" in e for e in errs) and any("gears jam" in e for e in errs)

    assert base.check_mechanics(_gear_parts(hub, ring, planets[1:])) == ["expected 6 planets, got 5"]


@pytest.mark.slow
def test_planetary_gears_mechanics_catch_straight_teeth():
    """Nothing holds them along the axis."""
    straight = replace(PlanetaryGears(), helix_deg=0.0, foot=0.01)
    errs = straight.check_mechanics(_gear_parts(*straight.build()))
    for way in ("up", "down"):
        assert f"hub falls out {way}" in errs and f"planets fall out {way}" in errs


# ======================================== Negative Controls: BayonetSocket


def test_bayonet_socket_invariants_catch_bad_parameters():
    base = BayonetSocket()
    assert not base.check_invariants()
    for change, message in [(dict(fit=0.0), "no clearance"),
                            (dict(wall=3.5), "hoop behind the lugs"),
                            (dict(collar=1.0), "collar 1.00"),
                            (dict(rim=8.6), "flange"),
                            (dict(floor=0.4), "floor"),
                            (dict(lug_top=6.0), "ledge"),
                            (dict(height=5.0), "does not hold it"),
                            (dict(lug=0.25), "do not catch"),
                            (dict(slot_deg=29.0), "no wider"),
                            (dict(turn=30.0), "reach into their slots"),
                            (dict(n_lugs=5), "next slot"),
                            (dict(bump_at=29.0), "bumps must lie"),
                            (dict(bite=0.0), "no click"),
                            (dict(bite=0.5), "strains")]:
        assert any(message in e for e in replace(base, **change).check_invariants()), message


@pytest.mark.slow
def test_bayonet_socket_play_is_how_far_the_ball_shifts():
    s = BayonetSocket(gap=0.3, height=11.0, rim=8.2, lug_top=5.4, floor=4.0)
    assert s.play == pytest.approx(0.963, abs=1e-3)
    ball, ring = Manifold.sphere(s.ball_r, 512), s.hoop() + s.cap()

    def hits(d):
        return (ball.translate((0, 0, s.height / 2 + d)) ^ ring).volume() > 1e-3
    assert hits(s.play + 0.05) and not hits(s.play - 0.05)
    assert replace(s, height=6.0).play == np.inf


@pytest.mark.parametrize("ball_r, gap, margin", [
    (15, 0.3, 0.5), (15, 0.4, 0.5), (12, 0.3, 0.5), (18, 0.3, 0.5), (15, 0.3, 1.0), (15, 0.3, 0.1)])
def test_height_to_hold_is_where_a_solid_ball_stops_falling_out(ball_r, gap, margin):
    h = height_to_hold(ball_r, gap, 0.3, margin)
    front = round((h - 2.4) / 0.6) * 0.2
    s = BayonetSocket(ball_r=ball_r, gap=gap, height=h, rim=h - front, lug_top=front + 1.4,
                      floor=front, lug=0.95, collar=1.45, segments=256)
    assert s.hold == pytest.approx(margin)
    ball = Manifold.sphere(ball_r, 256)

    def stays(gap):     # pushed out, front and back
        wide = replace(s, gap=gap)
        ring = wide.hoop() + wide.cap()
        return all(any((ball.translate((0, 0, h / 2 + way * d)) ^ ring).volume() > 1e-3
                       for d in np.arange(0.2, ball_r, 0.1)) for way in (1, -1))
    assert stays(gap + margin - 0.01) and not stays(gap + margin + 0.01)
    assert replace(s, height=6.0, gap=0.3 + margin).hold < margin


def test_height_to_hold_is_the_hold_turned_round():
    assert height_to_hold(15, 0.3, 0.3, 0.5) == pytest.approx(10.528, abs=1e-3)
    for gap, want in ((0.2, 0.0), (0.3, 0.5), (0.4, 1.3)):
        s = BayonetSocket(gap=gap, height=height_to_hold(15, gap, 0.3, want))
        assert s.hold == pytest.approx(want, abs=1e-9)


def test_bayonet_socket_mechanics_catch_what_does_not_close_or_hold():
    base = BayonetSocket()
    centre = (0, 0, base.height / 2)
    ball, hoop, cap = Manifold.sphere(base.ball_r, 96).translate(centre), base.hoop(), base.cap()
    base.verify({"ball": ball, "body": hoop, "cap": cap})

    def errors(ball=ball, hoop=hoop, cap=cap):
        return " / ".join(base.check_mechanics({"ball": ball, "body": hoop, "cap": cap}))

    assert "does not click" in errors(hoop=hoop - base.bumps())
    late = replace(base, bump_at=33.0)
    assert "bumps press on the closed cap" in late.check_mechanics(
        {"ball": ball, "body": late.hoop(), "cap": late.cap()})

    # no lugs: nothing holds the cap, and with it the ball
    tube = Manifold.cylinder(20, 30) - Manifold.cylinder(20, base.collar_r + 0.01, -1, 160)
    lugless = cap - (tube ^ Manifold.cylinder(base.rim, 30))
    assert "closed cap lifts off" in errors(cap=lugless)
    assert "closed cap turns on" in errors(cap=lugless)

    # a hoop without slots; a post in a channel
    slots = Manifold.cylinder(base.rim, base.channel_r + 0.1) - Manifold.cylinder(
        base.rim, base.collar_r + base.fit, -1, 160)
    slotless = hoop + (slots ^ Manifold.cube((99, 99, 1.5), True).translate((0, 0, base.rim - 0.75)))
    assert "cap does not go in" in errors(hoop=slotless)
    post = Manifold.cylinder(3, 0.4).translate((base.collar_r + 0.6, 0, base.floor)).rotate((0, 0, -40))
    assert "cap jams" in errors(hoop=hoop + post)

    # balls too big, too small, and not round
    ball0 = Manifold.sphere(base.ball_r, 96)
    assert "ball comes within" in errors(ball=ball0.scale((1.01,) * 3).translate(centre))
    small = errors(ball=ball0.scale((0.94,) * 3).translate(centre))
    assert "out of the front" in small and "out of the back" in small
    wart = (ball0 + Manifold.sphere(2.5, 24).translate((base.ball_r, 0, 0)).rotate((0, 0, 38))).translate(centre)
    assert "ball does not go in" in errors(ball=wart)


# =============================== GimbalRings


def gimbal_parts(g):
    hoop, rings = g.build()
    return {"hoop": hoop, **{f"ring{k + 1}": r for k, r in enumerate(rings)}}


@pytest.mark.parametrize("change, error", [
    ({"pin_gap": 0.1}, "pin gap"),
    ({"wall": 3.0}, "wall behind a socket"),
    ({"height": 6.0}, "ring over a socket"),
    ({"edge": 1.0}, "innermost ring's edge"),
    ({"gap": 0.4}, "rub before the pins"),
    ({"pin": 1.2}, "pins reach only"),
    ({"n_rings": 5}, "no open middle"),
    ({"height": 15.0}, "overhangs"),
    ({"n_rings": 0}, "no ring"),
])
def test_gimbal_rings_invariants_catch_bad_parameters(change, error):
    assert GimbalRings().check_invariants() == []
    assert any(error in e for e in GimbalRings(**change).check_invariants())


def test_gimbal_rings_only_the_pins_touch():
    """Pushed as far as the pins let them, the rings themselves are still apart."""
    g = GimbalRings(n_rings=1)
    hoop, (ring,) = g.build()
    bare = ring ^ Manifold.sphere(g.balls[0] + 0.001, 256).translate((0, 0, g.height / 2))
    for way in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)):
        pushed = bare.translate(tuple(g.play * w for w in way))
        assert pushed.min_gap(hoop, 1.0) >= g.gap - g.play - 0.02, way


def test_gimbal_rings_tumble_free_of_each_other():
    g = GimbalRings()
    hoop, rings = g.build()
    for degs in ([90, 90, 90], [35, 40, 30], [180, 0, 90]):
        solids = [hoop, *g.tumbled(rings, degs)]
        assert all((a ^ b).volume() < 1e-3 for i, a in enumerate(solids) for b in solids[i + 1:])


def lump_in_the_way(g, parts):
    lump = Manifold.sphere(1.0, 24).translate((g.cavities[0], 0, 1.0))
    return {"hoop": parts["hoop"] + lump}


def pins_cut_off(g, parts):
    """Only the balls' slices hold it, later than the pins would."""
    return {"ring1": parts["ring1"] ^ Manifold.sphere(g.balls[0], 160).translate((0, 0, g.height / 2))}


def hoop_bored_out(g, parts):
    return {"hoop": parts["hoop"] - Manifold.cylinder(99, g.cavities[0] + g.pin + 0.6, -1, 160, True)}


def swollen(g, parts):
    return {"ring1": parts["ring1"].scale((1.01, 1.01, 1))}


@pytest.mark.slow
@pytest.mark.parametrize("spoil, error", [
    (None, None), (lump_in_the_way, "ring1 jams"), (pins_cut_off, "ring1 moves"),
    (hoop_bored_out, "ring1 falls out +z"), (swollen, "hoop to ring1 gap")])
def test_gimbal_rings_mechanics_catch_what_jams_or_falls_out(spoil, error):
    g = GimbalRings(n_rings=1)
    parts = gimbal_parts(g)
    errs = g.check_mechanics({**parts, **(spoil(g, parts) if spoil else {})})
    assert any(error in e for e in errs) if spoil else errs == []

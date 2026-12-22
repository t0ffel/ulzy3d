"""ClickRing: sound as it is, and refused when spoiled."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import JoinType, Manifold

from ulzy3d import plate, printcheck
from ulzy3d.joints import ClickRing
from ulzy3d.joints.motion import run_motion
from ulzy3d.limits import DEFAULT_LIMITS as LIMITS
from ulzy3d.limits import SLICER_FOOT

BASE = ClickRing()


def parts(c, **other):
    return {**dict(zip(c.part_names(), c.build())), **other}


def result(c, name, among=None):
    among = among or parts(c)
    motion = next(m for m in c.motions() if m.name == name)
    return run_motion(motion, among, c.collision_pairs())


@pytest.mark.parametrize("finger", [1.2, 1.5, 1.8, 2.1])
def test_it_is_sound_at_any_strength(finger):
    c = replace(BASE, finger=finger)
    c.verify(parts(c))


def test_a_click_bends_the_fingers_as_worked_out_and_lets_go():
    profile = result(BASE, "click").profile
    bends = [b for _, b in profile]
    assert bends[0] == bends[-1] == 0
    assert max(bends) == pytest.approx(BASE.bend, abs=0.06)
    assert np.argmax(bends) in (9, 10, 11)      # half way: on the tooth


def test_a_bent_finger_leaves_all_else_as_it_was():
    hub = BASE.hub()
    same = BASE.bent(hub, 0.0)
    assert (hub - same).volume() + (same - hub).volume() < 0.01
    assert len(BASE.bent(hub, BASE.bend).decompose()) == 1


@pytest.mark.parametrize("n", [18, 30, 36, 48])
def test_the_tips_rest_as_far_from_the_teeth_as_asked(n):
    c = replace(BASE, n_teeth=n)
    tip, teeth = c._round(c._finger(0.0)), c.ring().slice(1.0)
    assert tip.extrude(1).min_gap(teeth.extrude(1), 1.0) == pytest.approx(c.rest_gap, abs=0.005)


def test_thicker_fingers_click_harder():
    soft, firm = (replace(BASE, finger=t) for t in (1.2, 1.8))
    assert firm.torque > 3 * soft.torque


def test_the_front_is_closed():
    """No light passes between the hole and the ring's outside."""
    hub, ring = BASE.build()
    seen = (hub + ring).project()
    disc = BASE._circle(BASE.outer_r - 0.05) - BASE._circle(BASE.bore_r + 0.05)
    assert (disc - seen).area() < 0.01


def test_fingers_stand_on_a_whole_first_layer():
    """Drawn back by the slicer alone, at least half of the next layer's outer line lies on plastic."""
    first = BASE.hub().slice(0.1).offset(-SLICER_FOOT, JoinType.Round, 2, 32)
    arms = BASE._round(BASE._finger(0.0))
    line = arms - arms.offset(-LIMITS.bead, JoinType.Round, 2, 32)
    assert (line ^ first).area() > 0.5 * line.area()


def test_all_stands_on_the_bed_and_prints_without_supports():
    for m in BASE.build():
        lo, hi = m.bounding_box()[2], m.bounding_box()[5]
        assert lo == pytest.approx(0) and hi == pytest.approx(BASE.height)
        part = plate.from_manifold(m)
        assert not printcheck.problems(printcheck.mesh_overhangs(part)) and not len(printcheck.floating(part))


@pytest.mark.parametrize("change, message", [
    (dict(gap=0.15), "gap 0.15"), (dict(rest_gap=0.1), "gap at the tips"),
    (dict(n_teeth=18), "edge over them"), (dict(finger=1.0), "fingers 1.00"), (dict(finger=1.0), "fingers' feet"),
    (dict(ring_wall=1.0), "behind the teeth"), (dict(ring_wall=1.6), "behind the ridge"),
    (dict(bore_r=15.5), "hub behind"), (dict(finger_deg=112), "hub between"),
    (dict(n_teeth=35), "35 teeth"), (dict(tooth=0.5), "too little to click"),
    (dict(catch=0.3), "ridge catches"), (dict(finger_deg=20, finger=2.0), "strain")])
def test_invariants_refuse(change, message):
    errs = replace(BASE, **change).check_invariants()
    assert any(message in e for e in errs), errs


# ---------- the motions notice what is wrong with the solids

def test_a_ring_without_teeth_does_not_click():
    c = BASE
    smooth = c.ring() - Manifold.cylinder(c.finger_h, c.valley_r, c.valley_r, 160)
    assert "ring does not click: no tooth bends the fingers" in c.check_mechanics(parts(c, ring=smooth))


def test_a_tooth_too_long_jams():
    c = BASE
    a = np.radians(c.finger_deg + 180 / c.n_teeth)
    lump = Manifold.cylinder(2, 0.8).translate((18.6 * np.cos(a), 18.6 * np.sin(a), 0))
    errs = c.check_mechanics(parts(c, ring=c.ring() + lump))
    assert any("jams" in e for e in errs), errs


def test_a_hub_without_its_ridge_lets_the_ring_go():
    c = BASE
    shaved = c.hub() ^ Manifold.cylinder(c.height, c.body_r, c.body_r, 160)
    among = parts(c, hub=shaved)
    assert result(c, "ring_up", among).stop_q is None and result(c, "ring_down", among).stop_q is None

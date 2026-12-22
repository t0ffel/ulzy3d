"""GenevaRing: sound as it is, and refused when spoiled."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import JoinType, Manifold

from ulzy3d import plate, printcheck
from ulzy3d.joints import GenevaRing
from ulzy3d.joints.geneva import raised
from ulzy3d.joints.motion import run_motion
from ulzy3d.limits import DEFAULT_LIMITS as LIMITS
from ulzy3d.limits import SLICER_FOOT

BASE = GenevaRing()


@pytest.fixture(scope="module")
def parts():
    return BASE.build()


def result(name, among, c=BASE):
    return run_motion(next(m for m in c.motions() if m.name == name), among, c.collision_pairs())


def complaint(name, among, c=BASE):
    motion = next(m for m in c.motions() if m.name == name)
    r = run_motion(motion, among, c.collision_pairs())
    return "" if r.ok else c.describe(motion, r)[0]


# ------------------------------------------------------------------ the step

def test_a_turn_is_a_step_and_it_rests_a_third_of_it():
    turn = BASE.wheel_turn
    assert turn(0) == pytest.approx(0) and turn(180) == pytest.approx(30)
    assert turn(360) == pytest.approx(60) and turn(-360) == pytest.approx(-60) and turn(3600) == pytest.approx(600)
    assert all(turn(q) == pytest.approx(0, abs=1e-6) for q in (-59, -30, 30, 59))
    steps = np.diff([turn(q) for q in np.arange(-400, 400, 1.0)])
    assert steps.min() >= -1e-9 and steps.max() < 1


@pytest.mark.slow
def test_it_is_sound(parts):
    BASE.verify(parts)


def test_the_lock_is_no_sliver():
    assert BASE.lock.area() > 10 and not BASE.lock.offset(-0.8).is_empty()


def test_pin_reaches_through_the_wheel_when_it_is_lifted():
    assert BASE.lid_z - (BASE.wheel_z + BASE.dot) < BASE.plate / 2


def test_it_never_jams_however_often_it_is_turned(parts):
    """On from any syllable, not only the first: the wheel stands otherwise each time."""
    motion = next(m for m in BASE.motions() if m.name == "turn")
    on = replace(motion, samples=[360 * k + q for k in range(1, 6) for q in (0, 70, 130, 180, 250, 290)])
    assert run_motion(on, parts, BASE.collision_pairs()).ok


# ------------------------------------------------------------------ one way

def test_the_fingers_bend_between_rests_and_not_at_one(parts):
    profile = dict(result("click", parts).profile)
    assert profile[0.0] == profile[60.0] == 0 and max(profile.values()) <= BASE.bend
    assert all(profile[float(q)] >= BASE.catch - 0.1 for q in range(10, 50))


def test_they_land_before_the_pin_lets_go(parts):
    """Else the wheel could stop short of its notch."""
    lands = 60 - BASE.lag_deg
    case, wheel = parts["case"], parts["wheel"]
    assert (case ^ wheel.rotate((0, 0, -lands))).volume() < 1e-3 < (case ^ wheel.rotate((0, 0, 0.5 - lands))).volume()


@pytest.mark.parametrize("q", [100, 180, 260])
def test_turned_back_from_within_a_step_it_stops_at_the_last_rest(parts, q):
    """The dial, turned back past the rest it came from, meets the wheel that no longer follows."""
    case, wheel = parts["case"], parts["wheel"]
    at_rest = [d for d in np.arange(0, BASE.wheel_turn(q) + 4, 0.25)
               if (case ^ wheel.rotate((0, 0, float(d) - BASE.wheel_turn(q)))).volume() < 1e-3]
    assert max(at_rest) - BASE.wheel_turn(q) <= BASE.max_twist


# ------------------------------------------------------------------ printing

def test_a_bent_part_leaves_all_else_as_it_was(parts):
    for m, bent in ((parts["wheel"], BASE.bent_wheel), (parts["lid"], BASE.bent_lid)):
        same = bent(m, 0.0)
        assert (m - same).volume() + (same - m).volume() < 0.3
    assert len(BASE.bent_wheel(parts["wheel"], BASE.bend).decompose()) == 1
    assert len(BASE.bent_lid(parts["lid"], BASE.tab_bend).decompose()) == 1


@pytest.mark.parametrize("name", BASE.part_names())
def test_prints_flat_without_supports(parts, name):
    m = parts[name].rotate((180, 0, 0)) if name == "dial" else parts[name]
    part = plate.from_manifold(m.translate((0, 0, -m.bounding_box()[2])))
    assert not printcheck.problems(printcheck.mesh_overhangs(part)) and not len(printcheck.floating(part))


@pytest.mark.parametrize("name", ["wheel", "lid"])
def test_springy_arms_stand_on_a_whole_first_layer(parts, name):
    """The first print's did not: drawn back here and by the slicer too, their second layer's outer lines
    lay on air and curled. At least half of such a line is to lie on plastic."""
    z, arms = (BASE.floor, BASE._fingers(0.0)) if name == "wheel" else (BASE.lid_z, BASE._tabs(0.0))
    first = parts[name].slice(z + 0.1).offset(-SLICER_FOOT, JoinType.Round, 2, 32)
    line = arms - arms.offset(-LIMITS.bead, JoinType.Round, 2, 32)
    assert (line ^ first).area() > 0.5 * line.area()


def test_first_layers_are_drawn_back(parts):
    """Squashed out, they would close the slots and the lid's fit. The springy arms are not."""
    for name, z, arms in (("wheel", BASE.floor, BASE._fingers(0.0)), ("lid", BASE.lid_z, BASE._tabs(0.0))):
        low, high = (parts[name].slice(z + h) for h in (0.1, BASE.foot_h + 0.05))
        assert (low - high.offset(0.02 - BASE.foot) - arms.offset(0.01)).area() < 0.05
        assert len(low.decompose()) == len(high.decompose())        # no tab or finger comes loose


# ------------------------------------------------------------------ spoiled

@pytest.mark.parametrize("change, message", [
    (dict(gap=0.1), "gap at the lock"), (dict(slot_gap=0.1), "gap at the pin"), (dict(cone_gap=0.2), "dial's cone"),
    (dict(wall=0.8), "between hollow and slot"), (dict(slot_spare=0.1), "spare length"),
    (dict(wheel_r=30.0), "between rail and fingers"), (dict(plate=2.0), "over the rail"),
    (dict(finger=1.0), "fingers 1.00"), (dict(finger=4.0, finger_deg=16.0), "fingers' strain"),
    (dict(tab=4.0, tab_deg=12.0), "tabs' strain"),
    (dict(sun_r=20.0), "dial's shoulder"), (dict(sun_r=8.0), "round the pin"), (dict(snap=0.5), "teeth's hold"),
    (dict(pin_r=3.0), "lock thinner"), (dict(fingers=4), "do not land together"),
    (dict(pin_r=1.0), "across the layers"), (dict(floor=0.4), "case's floor"),
    (dict(snap_z=1.5), "over the lid's groove"), (dict(pry=0.5), "nail's notch under"), (dict(pry=1.4), "notch opens"),
    (dict(tabs=8), "8 tabs"), (dict(slack_deg=2.0), "stop short of their notches")])
def test_invariants_refuse(change, message):
    errs = replace(BASE, **change).check_invariants()
    assert any(message in e for e in errs), errs


def test_the_motions_notice_what_is_wrong(parts):
    c, (case, wheel, dial, lid) = BASE, parts.values()
    everywhere = c.circle(99)
    no_lock = dial - raised(c.circle(c.lock_r + 0.7).translate((0, -c.centre)), c.floor, c.shoulder_z)
    notched = case + raised(c.circle(c.case_r) - c.circle(c.wall_r), c.floor, c.lid_z)
    smooth = case - raised(c.circle(c.wall_r + 2), c.floor, c.lid_z)
    no_groove = case + raised(c.circle(c.case_r) - c.circle(c.lid_r + c.lid_fit) - c._key(0.2), c.lid_z, c.top)
    bare = lid ^ raised(c.circle(c.lid_r), 0, 99)
    wide = lid - raised(c.circle(c.sun_r + 2).translate((0, -c.centre)), 0, 99)
    rim = c.circle(c.shoulder_r + 1) - c.circle(c.sun_r + 0.1)
    narrow = lid + raised(rim.translate((0, -c.centre)), c.lid_z, c.top)
    stopped = case + raised(c.circle(1).translate((c.bore_r + 4, 0)) ^ everywhere, 0, c.lid_z)
    over = case + raised(c.circle(c.case_r) - c.circle(c.lid_r - 2), c.top + 0.5, c.top + 2)
    for name, spoiled, message in (
            ("hold_on", {"dial": no_lock}, "not held at rest"), ("hold_back", {"dial": no_lock}, "not held at rest"),
            ("turn_back", {"case": smooth}, "turns back"), ("click", {"case": smooth}, "does not click"),
            ("click", {"case": notched}, "ratchet jams"), ("turn", {"case": stopped}, "jams with the dial"),
            ("lid_on", {"case": no_groove}, "lid does not"), ("lid_up", {"lid": bare}, "lid comes off"),
            ("lid_turn_on", {"lid": bare}, "lid turns"), ("dial_up", {"lid": wide}, "dial comes off"),
            ("lid_off", {"case": over}, "lid cannot be lifted"), ("lid_on", {"lid": narrow}, "does not go on")):
        assert message in complaint(name, {**parts, **spoiled}), (name, message)


def test_lid_is_the_same_left_and_right(parts):
    lid = parts["lid"]
    other = lid.mirror((1, 0, 0))
    assert (lid - other).volume() < 0.5


def test_a_dial_that_cannot_come_up_with_the_lid_is_noticed(parts):
    c = BASE
    over = parts["case"] + raised(c.circle(3).translate((0, -c.centre)), c.height + 0.5, c.height + 2)
    assert "lid cannot be lifted" in complaint("lid_off", {**parts, "case": over})


@pytest.mark.parametrize("stands_out", [3.0, 8.0])
def test_the_lid_comes_off_however_high_the_dial(stands_out):
    c = replace(BASE, stands_out=stands_out)
    assert complaint("lid_off", c.build(), c) == ""


def test_a_nail_gets_under_the_lid(parts):
    nail = Manifold.cube((8, 5, 0.9)).translate((-4, -BASE.lid_r - 4, BASE.lid_z - 0.95))
    assert (nail ^ parts["case"]).volume() < 1e-6 and (nail ^ parts["wheel"]).volume() < 1e-6
    assert (nail.translate((0, 0, 0.2)) ^ parts["lid"]).volume() > 0.1


def test_opening_is_within_a_nails_strength():
    assert 5 < BASE.snap_force < 15


def test_a_missing_part_is_named(parts):
    assert BASE.check_mechanics({k: m for k, m in parts.items() if k != "lid"}) == ["missing part(s): lid"]

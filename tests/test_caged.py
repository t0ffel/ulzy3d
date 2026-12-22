"""CagedRollerBearing: sound as it is, and refused when spoiled."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import Manifold

from ulzy3d.joints import CagedRollerBearing, RollerBearing
from ulzy3d.joints.motion import run_motion

BASE = CagedRollerBearing()


def parts(b, **other):
    inner, outer, cage, rollers = b.build()
    return {"inner": inner, "outer": outer, "cage": cage,
            **{f"roller{k}": r for k, r in enumerate(rollers)}, **other}


def stop(b, name, among=None):
    """Where the motion is blocked, or None."""
    motion = next(m for m in b.motions() if m.name == name)
    return run_motion(motion, among or parts(b), b.collision_pairs()).stop_q


def test_it_is_sound():
    BASE.verify(parts(BASE))


def test_nothing_stands_above_the_races_and_all_print_on_the_bed():
    for name, m in parts(BASE).items():
        lo, hi = m.bounding_box()[2], m.bounding_box()[5]
        assert lo == pytest.approx(0) and hi <= BASE.height + 1e-6, name


@pytest.mark.parametrize("change, message", [
    (dict(gap=0.15), "gap 0.15"), (dict(cage_gap=0.15), "cage gap"), (dict(lip=0.2), "lip"),
    (dict(wall=1.0), "race wall"), (dict(ring=0.4), "ring 0.40"), (dict(bar=1.0), "bars 1.00"),
    (dict(bar=-0.3), "bars -0.30"), (dict(foot=0.5), "bars' feet"), (dict(r_mid=1.4), "rails overhang"),
    (dict(r_mid=2.5, swell=0.4), "do not catch"), (dict(swell=0.4), "too little to catch"),
    (dict(swell=1.6), "into waists"), (dict(swell=1.3), "swelling overhangs"),
    (dict(r_end=8.0, r_mid=6.6), "bridges"), (dict(n_rollers=3), "no room"),
    (dict(end=3.0), "no waist"), (dict(r_mid=0.5, r_end=1.9), "waists 1.00")])
def test_invariants_refuse(change, message):
    errs = replace(BASE, **change).check_invariants()
    assert any(message in e for e in errs), errs


def test_a_cage_of_straight_bars_falls_off_upwards():
    """Downwards its ring still lies on the rollers."""
    b = replace(BASE, swell=0.0)
    assert stop(b, "cage_up") is None and stop(b, "cage_down") is not None


def test_straight_rollers_fall_out():
    b = replace(BASE, r_mid=BASE.r_end, swell=0.0)
    among = parts(b, cage=BASE.build()[2])
    assert stop(b, "roller_up", among) is None and stop(b, "pull_down", among) is None


def test_a_loose_cage_lets_the_rollers_lean():
    loose = replace(BASE, cage_gap=0.7, bar=0.57)
    assert stop(loose, "lean") > BASE.max_lean + 0.5


def test_a_fused_cage_and_a_missing_roller_are_named():
    whole = parts(BASE)
    fused = whole["roller3"] + Manifold.cube((0.6, 7, 1), True).translate((BASE.pitch_r, 0, 6)).rotate(
        (0, 0, 3 * 360 / BASE.n_rollers))
    assert any("roller3 to cage gap" in e for e in BASE.check_mechanics({**whole, "roller3": fused}))
    del whole["roller5"]
    assert BASE.check_mechanics(whole) == ["missing part(s): roller5"]


# ---------- what the cage is for: without it, neighbours leaning opposite ways fill the ring

def _ring_needs(b, roller, deg):
    """Deg of the ring that all the rollers take up, touching, alternately leaning +deg and -deg."""
    mid = roller.translate((-b.pitch_r, 0, -roller.bounding_box()[5] / 2))
    one, other = (mid.rotate((s * deg, 0, 0)).translate((b.pitch_r, 0, 0)) for s in (1, -1))
    total = 0.0
    for a, c in ((one, other), (other, one)):
        lo, hi = 5.0, 60.0
        while hi - lo > 0.01:
            at = (lo + hi) / 2
            lo, hi = (at, hi) if (a ^ c.rotate((0, 0, at))).volume() > 1e-3 else (lo, at)
        total += hi
    return total * b.n_rollers / 2


def test_without_a_cage_leaning_rollers_lock_the_ring():
    """As the spinner was printed: it is why it stopped, or can."""
    b = RollerBearing(r_mid=1.885, r_end=2.985, flank=0.0, lip=0.4, between=0.23, wall=2.163)
    inner, outer, rollers = b.build()
    assert _ring_needs(b, rollers[0], 0) < 360 < _ring_needs(b, rollers[0], 2.5)
    assert b._lean(inner, outer, rollers[0]) > 4 * 2.5


def test_in_the_cage_they_never_touch():
    """However two neighbours lean, each as far as it can and pushed against the bar between."""
    b, roller = BASE, BASE.build()[3][0]
    lean = stop(b, "lean") - 0.5
    step = 360 / b.n_rollers
    for s in (1, -1):
        one = b._leaning(roller, s * lean, 0, b.cage_gap, 0)
        other = b._leaning(roller, -s * lean, 0, -b.cage_gap, 0).rotate((0, 0, step))
        assert one.min_gap(other, 5.0) > 0.2

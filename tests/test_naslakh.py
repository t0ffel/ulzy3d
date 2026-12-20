"""The naslakh, the round longevity sign: its drawing, and its black ring as measured on it."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection

from ulzy3d.naslakh import NASLAKH, rings, sign_errors

UNIT = NASLAKH.marks["ring"].r


def redrawn(change):
    """The sign, its outline changed; its ring is about the origin."""
    return replace(NASLAKH, outline=change(NASLAKH.outline))


def test_the_rings_radii_are_measured_on_the_outline():
    assert sign_errors(NASLAKH) == []
    assert rings(NASLAKH) == pytest.approx((0.85, 0.95), abs=2e-4)
    assert rings(redrawn(lambda o: o.scale((0.9, 0.9)))) == pytest.approx((0.765, 0.855), abs=2e-4)
    heavier = redrawn(lambda o: o.offset(0.005 * UNIT))
    assert rings(heavier) == pytest.approx((0.845, 0.955), abs=2e-4)
    annulus = CrossSection.circle(0.95 * UNIT, 160) - CrossSection.circle(0.85 * UNIT, 160)
    assert rings(redrawn(lambda o: o + annulus)) == pytest.approx((0.85, 0.95), abs=2e-4)


def test_a_sign_without_a_round_ring_is_refused_by_name():
    oval = redrawn(lambda o: o.scale((1.05, 1)))
    ringless = redrawn(lambda o: o ^ CrossSection.square((UNIT, UNIT), True))   # in pieces, too
    for lost in (oval, ringless):
        assert sign_errors(lost)[0].startswith("naslakh")
        with pytest.raises(ValueError, match="naslakh.*round"):
            rings(lost)
    assert "round" in sign_errors(oval)[0]
    assert "no ring" in sign_errors(replace(NASLAKH, marks={}))[0]


def test_the_naslakh_is_symmetric_and_about_half_ink():
    s = NASLAKH.place(*NASLAKH.on_ring(1.0))
    assert (s ^ s.mirror((1, 0))).area() == pytest.approx(s.area(), rel=1e-4)
    assert 0.35 < s.area() / np.pi < 0.6

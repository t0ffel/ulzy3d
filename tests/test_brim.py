"""The slicer's auto brim rule, on sections whose moments are known."""
import math

import pytest
from manifold3d import CrossSection

from ulzy3d.brim import LEAST, MOST, auto_brim, second_moments


def test_second_moments_of_a_rectangle_and_a_ring_anywhere():
    box = CrossSection.square((4, 2)).translate((7, -3))
    assert second_moments(box) == pytest.approx((4 * 2 ** 3 / 12, 2 * 4 ** 3 / 12), rel=1e-5)
    ring = CrossSection.circle(5, 512) - CrossSection.circle(3, 512)
    want = math.pi * (5 ** 4 - 3 ** 4) / 4
    assert second_moments(ring.translate((1, 2))) == pytest.approx((want, want), rel=1e-3)


def test_a_disc_topples_by_the_cube_of_its_radius():
    H, a = 42.0, 4.0
    assert auto_brim(CrossSection.circle(a, 512), H, 300) == pytest.approx(
        H * H * 300 / (240 * math.pi * a ** 3), rel=1e-3)
    assert auto_brim(CrossSection.circle(11, 128), H) < LEAST < auto_brim(
        CrossSection.circle(4, 128), H)
    assert auto_brim(CrossSection(), H) == MOST

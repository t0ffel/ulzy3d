"""How strong a bridge is, by beam theory."""
import numpy as np
import pytest
from manifold3d import Manifold

from ulzy3d import bridges


def test_a_bridge_is_judged_the_weak_way_too():
    tip = np.array([[0.0, 30.0]])  # straight out: bends, no twist
    weak, strong = 6 * 25 * 30 / (15 * 3**2), 6 * 25 * 30 / (3 * 15**2)
    s = bridges.bridge_stress(15, 3, tip, 25)
    assert s == pytest.approx(np.hypot(weak, strong), rel=0.02) and s > 4 * strong
    assert bridges.bridge_stress(3, 15, tip, 25) == pytest.approx(s, rel=1e-6)


def test_a_bridge_is_judged_by_twist():
    horn = np.array([[25.0, 0.0]])  # level with the bridge's end, off to the side
    twist = 25 * 25 * (3 + 1.8 * 3 / 15) / (15 * 3**2)
    assert bridges.bridge_stress(15, 3, horn, 25) >= np.sqrt(3) * twist * 0.999


def test_least_width_is_infinite_where_none_will_do():
    tip = np.array([[0.0, 37.2]])
    assert bridges.least_width(0.0, tip, (0.0, 3.2), 25, 25) == np.inf
    assert bridges.least_width(3.8, tip, (0.0, 3.2), 25, 0) == np.inf


def test_least_width_just_holds():
    tip = np.array([[0.0, 37.2]])
    w = bridges.least_width(3.8, tip, (0.0, 3.2), 25, 25)
    assert bridges.bridge_stress(w, 3.8, tip, 25) == pytest.approx(25, rel=1e-4)


def test_stress_on_a_finished_bar_is_the_bridges():
    """Cut by cut through a plain bar: worst at its foot, by the same formulas."""
    tip = np.array([[4.0, 30.0]])
    bar = Manifold.cube((15, 33, 3)).translate((-7.5, 0, 0))
    for way in (1, -1):
        s, y = bridges.worst_stress(bar.scale((1, way, 1)), tip * (1, way), 0.2 * way, 29 * way, 25)
        want = bridges.bridge_stress(15, 3, tip - (0, 0.2), 25)
        assert (s, y) == (pytest.approx(want, rel=1e-4), 0.2 * way)

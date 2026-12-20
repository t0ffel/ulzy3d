"""The naslakh, the round longevity sign, as a section."""
import math

import numpy as np
import pytest

import ulzy3d.naslakh as N
from ulzy3d.naslakh import naslakh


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

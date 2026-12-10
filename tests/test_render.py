"""Pictures of models, on plain boxes."""
import numpy as np
import pytest
from manifold3d import Manifold

from ulzy3d import plate, render

RED, BLUE = (200, 0, 0), (0, 0, 200)


def box(x, y, z, at=(0, 0, 0)):
    return plate.from_manifold(Manifold.cube((x, y, z)).translate(at))


def pixels(model, **kw):
    return np.asarray(render.picture(model, **kw)).astype(int)


def drawn(px):
    return (np.abs(px - render.PAPER).max(2) > 3)


def test_fills_the_frame_whatever_the_shape_or_place():
    for part in (box(200, 10, 3, at=(500, -70, 0)), box(10, 10, 80), box(5, 90, 5)):
        px = pixels([part], size=400)
        assert max(px.shape[:2]) == 400
        rows, cols = np.nonzero(drawn(px))
        margin = render.MARGIN * 400
        for lo, hi, n in ((rows.min(), rows.max(), px.shape[0]), (cols.min(), cols.max(), px.shape[1])):
            assert lo == pytest.approx(margin, abs=3) and n - 1 - hi == pytest.approx(margin, abs=3)


def test_seen_from_above_at_true_proportions():
    d = drawn(pixels([box(40, 20, 5)], size=400, tilt=0))
    rows, cols = np.nonzero(d)
    assert np.ptp(cols) / np.ptp(rows) == pytest.approx(2, rel=0.02)
    assert d[rows.min() + 2:rows.max() - 1, cols.min() + 2:cols.max() - 1].all()    # no holes


@pytest.mark.parametrize("order", [1, -1])
def test_the_nearer_part_hides_the_other(order):
    low, high = (box(30, 30, 2), RED), (box(10, 10, 2, at=(10, 10, 5)), BLUE)
    parts, colours = zip(*[low, high][::order])
    px = pixels(parts, size=300, tilt=0, colours=colours)
    middle, corner = px[150, 150], px[40, 40]
    assert middle[2] > 50 and middle[0] == 0
    assert corner[0] > 50 and corner[2] == 0


def test_x_goes_right_and_y_goes_up():
    parts = [box(30, 30, 2), box(6, 6, 2, at=(24, 24, 2))]
    px = pixels(parts, size=300, tilt=0, colours=[RED, BLUE])
    rows, cols = np.nonzero(px[..., 2] > px[..., 0] + 50)
    assert rows.mean() < 100 and cols.mean() > 200


def test_chunks_make_no_difference(monkeypatch):
    part = plate.from_manifold(Manifold.sphere(10, 48))
    whole = pixels([part], size=200)
    monkeypatch.setattr(render, "CHUNK", 1000)
    assert (pixels([part], size=200) == whole).all()

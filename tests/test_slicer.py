"""The slicing check (pytest --slicer) catches bad models. It is run on every figure in
checks/test_sliced_figures.py."""
import pytest
from manifold3d import Manifold

from ulzy3d import plate
from ulzy3d.slicecheck import SUPPORT_PROBE, slice_and_check

pytestmark = pytest.mark.slicer


def block(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def sliced(tmp_path, slicer, *parts, process=None):
    path = tmp_path / "bad.3mf"
    plate.export_3mf({"bad": [plate.from_manifold(p) for p in parts]}, path)
    return slice_and_check(path, tmp_path / "out", slicer, process)


def test_catches_gap_the_slicer_closes(tmp_path, slicer):
    r = sliced(tmp_path, slicer, block(0, 10, 0, 10, 0, 2), block(10.03, 20, 0, 10, 0, 2))
    assert r.fusions


def test_catches_stem_too_thin_to_print(tmp_path, slicer):
    """A 0.08 mm neck between two blocks: below the slicer's smallest feature. The pillar
    beside it keeps the layers from being empty, which the slicer itself would refuse."""
    neck = block(0, 10, 0, 10, 0, 2) + block(2, 8, 5, 5.08, 1.9, 4.1) + block(0, 10, 0, 10, 4, 6)
    pillar = block(15, 20, 0, 10, 0, 6)
    assert {d.body for d in sliced(tmp_path, slicer, neck, pillar).severed()} == {"bad/0"}


def test_catches_cantilever(tmp_path, slicer):
    shelf = block(0, 10, 0, 10, 0, 10) + block(9, 30, 0, 10, 8, 10)
    assert sliced(tmp_path, slicer, shelf, process=SUPPORT_PROBE).support_mm > 0

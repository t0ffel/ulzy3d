"""Every figure after slicing (pytest --slicer): headless OrcaSlicer, or Bambu Studio, slices
the 3MF that `ulzy3d plate` writes and the G-code is checked against the 3MF's bodies."""
import pytest

from ulzy3d.cli import main
from ulzy3d.slicecheck import SUPPORT_PROBE, TREE_SUPPORT, slice_and_check

pytestmark = pytest.mark.slicer

MIN_BEAD_GAP = 0.2      # mm, beads of neighbouring bodies stay at least half a line apart
MAX_TIP_LOSS = 1.0      # mm, height a pointed top may lose: too thin for any bead


@pytest.fixture(scope="module")
def model(figure, tmp_path_factory):
    path = tmp_path_factory.mktemp(figure.name) / f"{figure.name}.3mf"
    main(["plate", figure.name, "--out", str(path)])
    return path


def held(figure):
    """mm above the bed up to which the figure's supports hold it: 0 for most."""
    return getattr(figure, "supported_below", 0.0)


@pytest.fixture(scope="module")
def report(model, slicer):
    """The plate as it is printed: stock P2S 0.20 mm profile, PLA. Without supports even for a
    figure printed with them: their layers come between the part's and would read as gaps."""
    r = slice_and_check(model, model.parent / "stock", slicer)
    print(r.summary())
    return r


def test_gcode_is_the_whole_plate_in_place(report):
    assert report.misregistered == 0
    assert report.top_missing < MAX_TIP_LOSS


def test_no_bead_joins_two_bodies(report):
    assert not report.fusions, "\n".join(map(str, report.fusions[:20]))
    assert report.bead_margin >= MIN_BEAD_GAP


def test_no_stem_or_wall_drops_out(report):
    bad = report.severed() + report.lasting_gaps()
    assert not bad, "\n".join(map(str, bad[:20]))


def test_no_support_in_gcode(report):
    assert report.support_mm == 0


def test_supports_stay_low(figure, model, slicer):
    """A figure printed with supports, sliced with them: they hold it only below the height it
    says."""
    if not held(figure):
        pytest.skip("printed without supports")
    r = slice_and_check(model, model.parent / "supported", slicer, TREE_SUPPORT)
    assert r.support_mm > 0, "asked for supports, the slicer made none"
    assert max(r.support_layers) <= held(figure), (
        f"support up to z {max(r.support_layers):.1f} > {held(figure):.1f}")


def test_slicer_wants_no_support(figure, model, slicer):
    """Told to support critical regions, the slicer finds none (above the figure's own
    supports, if it has them): what it would otherwise warn about as "floating regions"."""
    r = slice_and_check(model, model.parent / "probe", slicer, SUPPORT_PROBE)
    high = [z for z in r.support_layers if z > held(figure)]
    assert not high, (f"{r.support_mm:.0f} mm of support, z {r.support_layers[0]:.1f}.."
                      f"{r.support_layers[-1]:.1f}, above {held(figure):.1f}")

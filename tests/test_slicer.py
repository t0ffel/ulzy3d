"""The P2S plates after slicing (pytest --slicer): headless OrcaSlicer, or Bambu Studio, slices
the 3MF that `buryad plate` writes and the G-code is checked against the 3MF's bodies."""
import pytest
from manifold3d import Manifold

from buryad import plate
from buryad.cli import main
from buryad.slicecheck import SUPPORT_PROBE, find_slicer, slice_and_check

pytestmark = pytest.mark.slicer

PLATES = {"bracelets": [], "soyombo": ["soyombo"]}   # arguments of `buryad plate`
MIN_BEAD_GAP = 0.2      # mm, beads of neighbouring bodies stay at least half a line apart
MAX_TIP_LOSS = 1.0      # mm, height a pointed top may lose: too thin for any bead


@pytest.fixture(scope="session")
def slicer():
    s = find_slicer()
    if s is None:
        pytest.fail("--slicer: no OrcaSlicer or Bambu Studio with Bambu Lab profiles found; set "
                    "BURYAD_SLICER (and BURYAD_SLICER_PROFILES, its resources/profiles/BBL)")
    print(f"slicing with {s.exe}")
    return s


@pytest.fixture(scope="module", params=PLATES)
def model(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(request.param) / f"{request.param}.3mf"
    main(["plate", *PLATES[request.param], "--out", str(path)])
    return path


@pytest.fixture(scope="module")
def report(model, slicer):
    """The plate as it is printed: stock P2S 0.20 mm profile, PLA."""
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


def test_slicer_wants_no_support(request, model, slicer):
    """Told to support critical regions, the slicer finds none."""
    if model.stem == "soyombo":
        request.applymarker(pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
            "known: the slicer wants support under the Soyombo's wedges, up to z ~ 11 mm")))
    r = slice_and_check(model, model.parent / "probe", slicer, SUPPORT_PROBE)
    assert r.support_mm == 0, (f"{r.support_mm:.0f} mm of support, "
                               f"z {r.support_layers[0]:.1f}..{r.support_layers[-1]:.1f}")


# ------------------------------------------- the stage catches bad models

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

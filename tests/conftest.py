import pytest

from ulzy3d import catalogue
from ulzy3d.bracelets import BRACELETS


def pytest_addoption(parser):
    parser.addoption("--slicer", action="store_true",
                     help="also slice the P2S plates with headless OrcaSlicer (or Bambu Studio) "
                          "and check the G-code; $ULZY3D_SLICER names the executable")


def pytest_configure(config):
    config.addinivalue_line("markers", "slicer: needs a slicer, runs only with --slicer")
    config.addinivalue_line("markers", "slow: heavy geometry, left out of `make test-fast`")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slicer"):
        for item in items:
            if item.get_closest_marker("slicer"):
                item.add_marker(pytest.mark.skip(reason="needs --slicer"))


def cells(grid, ch="#"):
    return {(k, j) for k, row in enumerate(grid) for j, c in enumerate(row) if c == ch}


@pytest.fixture(scope="module", params=list(BRACELETS.values()), ids=list(BRACELETS))
def b(request):
    """Every bracelet in the catalogue (a chain.Chain)."""
    return request.param


_CATALOGUE = catalogue()
_ALL_JOINTS = [j for item in _CATALOGUE.values() for j in item.joints()]


@pytest.fixture(scope="module", params=list(_CATALOGUE.values()), ids=list(_CATALOGUE))
def assembly(request):
    """Every jewelry piece or fidget in the catalogue."""
    return request.param


@pytest.fixture(scope="module", params=_ALL_JOINTS, ids=[j.name for j in _ALL_JOINTS])
def bound_joint(request):
    """Every bound mechanical joint across all registered jewelry pieces and fidgets."""
    return request.param

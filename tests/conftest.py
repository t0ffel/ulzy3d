import pytest

from buryad import catalogue
from buryad.bracelets import BRACELETS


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

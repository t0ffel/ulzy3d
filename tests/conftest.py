import pytest

from buryad.bracelets import BRACELETS


def cells(grid, ch="#"):
    return {(k, j) for k, row in enumerate(grid) for j, c in enumerate(row) if c == ch}


@pytest.fixture(scope="module", params=list(BRACELETS.values()), ids=list(BRACELETS))
def b(request):
    """Every bracelet in the catalogue (a chain.Chain)."""
    return request.param

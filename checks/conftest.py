"""Runs each check on every figure it applies to, or on those named with --figure.

A check says which figures it is for by the fixture it asks for. Only the figures named are
loaded.
"""
import pytest

from ulzy3d import figures


def _is_chain(piece):
    return hasattr(piece, "clasp")      # asked this way, a mesh figure needs no build123d


def _clasped(kind):
    return lambda piece: _is_chain(piece) and kind in (c.__name__ for c in type(piece.clasp).__mro__)


KINDS = {
    "figure": lambda piece: True,
    "b": _is_chain,
    "box_chain": _clasped("BoxClasp"),
    "toggle_chain": _clasped("ToggleClasp"),
    "latch_chain": _clasped("LatchClasp"),
}


def pytest_generate_tests(metafunc):
    wanted = [k for k in (*KINDS, "bound_joint") if k in metafunc.fixturenames]
    if not wanted:
        return
    named = metafunc.config.getoption("--figure")
    pieces = [figures.load(n) for n in named or figures.names()]
    for kind in wanted:
        if kind == "bound_joint":
            values = [j for p in pieces for j in p.joints()]
        else:
            values = [p for p in pieces if KINDS[kind](p)]
        ids = [v.name for v in values]
        if not values:
            if not named:
                raise pytest.UsageError(f"no figure for `{kind}`: its checks would not run")
            values, ids = [pytest.param(None, marks=pytest.mark.not_for_these)], ["none"]
        metafunc.parametrize(kind, values, ids=ids, indirect=True)


def pytest_collection_modifyitems(config, items):
    out = [i for i in items if i.get_closest_marker("not_for_these")]
    if out:
        config.hook.pytest_deselected(items=out)
        items[:] = [i for i in items if not i.get_closest_marker("not_for_these")]


@pytest.fixture(scope="module")
def figure(request):
    """Any figure (a piece.Piece)."""
    return request.param


@pytest.fixture(scope="module")
def bound_joint(request):
    """Every joint of every figure."""
    return request.param


@pytest.fixture(scope="module")
def b(request):
    """Every bracelet (a chain.Chain)."""
    return request.param


@pytest.fixture(scope="module")
def box_chain(request):
    """Every bracelet with a BoxClasp."""
    return request.param


@pytest.fixture(scope="module")
def toggle_chain(request):
    """Every bracelet with a ToggleClasp."""
    return request.param


@pytest.fixture(scope="module")
def latch_chain(request):
    """Every bracelet with a LatchClasp."""
    return request.param

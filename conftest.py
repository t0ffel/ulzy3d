"""Options and fixtures for all tests: tests/ (the engine), checks/ (what every figure must pass)
and figures/NAME/ (what is special to one)."""
import pytest

from ulzy3d import figures


def pytest_addoption(parser):
    parser.addoption("--figure", action="append", default=[], metavar="NAME",
                     help="run checks/ on this figure only (repeatable; default: every figure)")
    parser.addoption("--slicer", action="store_true",
                     help="also slice the P2S plates with headless OrcaSlicer (or Bambu Studio) "
                          "and check the G-code; $ULZY3D_SLICER names the executable")


def pytest_configure(config):
    config.addinivalue_line("markers", "slicer: needs a slicer, runs only with --slicer")
    config.addinivalue_line("markers", "slow: heavy geometry, left out with FAST=1")
    config.addinivalue_line("markers", "not_for_these: a check for another kind of figure than "
                                       "those named with --figure; left out")
    unknown = set(config.getoption("--figure")) - set(figures.names())
    if unknown:
        raise pytest.UsageError(f"--figure: no {', '.join(sorted(unknown))}; "
                                f"choose from {', '.join(figures.names())}")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slicer"):
        for item in items:
            if item.get_closest_marker("slicer"):
                item.add_marker(pytest.mark.skip(reason="needs --slicer"))


@pytest.fixture(scope="session")
def slicer():
    from ulzy3d.slicecheck import find_slicer

    s = find_slicer()
    if s is None:
        pytest.fail("--slicer: no OrcaSlicer or Bambu Studio with Bambu Lab profiles found; set "
                    "ULZY3D_SLICER (and ULZY3D_SLICER_PROFILES, its resources/profiles/BBL)")
    print(f"slicing with {s.exe}")
    return s

"""Openwork link bracelet with ornament #1 (meander band), built with build123d.

Each section of the ornament (one 12x7 motif period, framed by divider bars)
is a separate flat link; the background of the ornament is cut all the way
through. Hinges, box clasp and wrist sizing come from chain.Chain.

Print flat, no supports. Everything is Chain.T thick.

Usage: uv run python bracelet1.py [--no-show] [--out STEM]
       -> bracelet1.stl, bracelet1.step, shown in OCP CAD Viewer
Tests: uv run pytest
"""
from chain import Chain, rects  # noqa: F401  (rects re-exported for tests)

# One section, '#' = solid (black in source), '.' = cut through. Rows top -> bottom.
# Column 0 is the divider bar; it is repeated at the right so each link is framed.
MOTIF = [
    "############",
    "#......#....",
    "#.####.#.##.",
    "#.#..#.#..#.",
    "#.##.#.####.",
    "#....#......",
    "############",
]
SECTION = [row + row[0] for row in MOTIF]

CHAIN = Chain(SECTION)


def __getattr__(name):
    """Expose the chain's parameters and methods as module attributes (b.W, b.build())."""
    return getattr(CHAIN, name)


def main(argv=None):
    CHAIN.main(argv, name="bracelet1", doc=__doc__)


if __name__ == "__main__":
    main()

"""Openwork link bracelet from the NEGATIVE space of ornament #1, built with build123d.

bracelet1 keeps the meander strokes (plus frame) and cuts away the
background. Here it is the other way round: each link is exactly the
background channel of one bracelet1 section -- the frame and the strokes are
cut away. That channel is one connected double meander whose first and last
columns run the full height, so it needs no extra frame: the hinges attach to
those columns directly.

Same hinges, box clasp and wrist sizing (chain.Chain) as bracelet1. The grid is
5 x 11 instead of 7 x 13, so the cell size grows to keep the link length;
the bracelet comes out narrower and lighter.

Print flat, no supports.

Usage: uv run python bracelet2.py [--no-show] [--out STEM]
       -> bracelet2.stl, bracelet2.step, shown in OCP CAD Viewer
Tests: uv run pytest
"""
import bracelet1 as b1
from chain import Chain


def negative(section):
    """Background of a framed section: its void cells, inside the frame, become solid."""
    return ["".join("#" if c == "." else "." for c in row[1:-1]) for row in section[1:-1]]


SECTION = negative(b1.SECTION)
# ######.####
# #....#.#..#
# #.##.#.##.#
# #..#.#....#
# ####.######

CHAIN = Chain(SECTION)


def __getattr__(name):
    """Expose the chain's parameters and methods as module attributes."""
    return getattr(CHAIN, name)


def main(argv=None):
    CHAIN.main(argv, name="bracelet2", doc=__doc__)


if __name__ == "__main__":
    main()

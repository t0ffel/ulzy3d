"""Openwork link bracelet with the NEGATIVE of ornament #1, built with build123d.

Same bracelet as bracelet1 -- same link size, hinges, box clasp and wrist
sizing -- but inside each link's frame solid and void are swapped: the
background channel that bracelet1 cuts away is solid here, and bracelet1's
meander strokes become the cut-through openings. The frame (top and bottom
bars and the divider bars) stays solid so every link is one piece and the
hinges attach exactly as in bracelet1.

Print flat, no supports. Everything is T thick.

Usage: uv run python bracelet2.py [--no-show] [--out STEM]
       -> bracelet2.stl, bracelet2.step, shown in OCP CAD Viewer
Tests: uv run pytest
"""
import bracelet1 as b1

SWAP = {"#": ".", ".": "#"}


def negative(section):
    """Swap solid and void inside the frame; keep the outer frame solid."""
    last_row, last_col = len(section) - 1, len(section[0]) - 1
    return [
        "".join(c if k in (0, last_row) or j in (0, last_col) else SWAP[c]
                for j, c in enumerate(row))
        for k, row in enumerate(section)
    ]


SECTION = negative(b1.SECTION)


def build():
    return b1.build(SECTION)


def main(argv=None):
    b1.main(argv, section=SECTION, name="bracelet2", doc=__doc__)


if __name__ == "__main__":
    main()

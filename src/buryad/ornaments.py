"""Ornament motifs as grids (see grid.py). Reference images live in assets/."""
from .grid import framed

# Ornament #1 (assets/ornament1.jpg), meander band: one 12 x 7 motif period.
# '#' = solid (black in source), '.' = background. Column 0 is the divider bar.
ORNAMENT1 = [
    "############",
    "#......#....",
    "#.####.#.##.",
    "#.#..#.#..#.",
    "#.##.#.####.",
    "#....#......",
    "############",
]

# One link's worth of ornament #1, divider bar repeated at the right.
ORNAMENT1_SECTION = framed(ORNAMENT1)

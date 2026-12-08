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

# Ornament #2 (second band of assets/ornament1.jpg): pairs of square spirals,
# mirror images of each other, sharing a bar along the bottom. One 14 x 9 period;
# column 0 is the divider bar, column 7 the bar between the two spirals.
ORNAMENT2 = [
    "##############",
    "#......#......",
    "#.####.#.####.",
    "#.#..#.#.#..#.",
    "#.#.##.#.##.#.",
    "#.#....#....#.",
    "#.###########.",
    "#.............",
    "##############",
]

# Half a period, one spiral: divider bar | spiral | middle bar. The middle bar is
# closed at the bottom (row 7) so both end columns are solid for the hinges.
# Alternating it with its mirror image rebuilds the band.
ORNAMENT2_HALF = [row[:7] + "#" for row in ORNAMENT2]

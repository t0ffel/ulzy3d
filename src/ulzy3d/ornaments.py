"""Ornament motifs as grids (see grid.py). Reference images live in assets/."""
from .drawings import FOLDER, svg_drawing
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

# The band of ornament #1 as an outline, for what wraps it round a surface: one period, from the
# middle of a divider bar to the middle of the next. The grid above is the same band, for those
# who still read cells.
MEANDER = svg_drawing(FOLDER / "meander.svg", pieces=None, holes=True, against="tile")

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

# One link's worth of ornament #2: full twin-spiral period, divider bar repeated
# at the right so the continuous bottom channel (row 7) stays unbroken under the
# thin middle stem (column 7).
ORNAMENT2_SECTION = framed(ORNAMENT2)

# Half a period, one spiral: divider bar | spiral | middle stem, keeping row 7
# open ('.') so alternating it with its mirror image rebuilds ORNAMENT2 exactly.
ORNAMENT2_HALF = [row[:8] for row in ORNAMENT2]

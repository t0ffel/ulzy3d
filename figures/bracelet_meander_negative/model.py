"""The NEGATIVE of ornament #1's openwork link, with a T-bar toggle clasp: each link is exactly
the background channel of one section; frame and strokes are cut away.

That channel is one connected double meander whose first and last columns run the full height,
so the hinges attach to it directly. Its grid is 5 x 11 instead of 7 x 13, so the cell size
grows; with the short toggle clasp the links are also longer than the positive's
(bracelet_meander). The bracelet is narrower and lighter.
"""
from ulzy3d.chain import Chain
from ulzy3d.clasps import ToggleClasp
from ulzy3d.grid import negative
from ulzy3d.ornaments import ORNAMENT1_SECTION

PIECE = Chain(negative(ORNAMENT1_SECTION), name="bracelet_meander_negative", clasp=ToggleClasp)

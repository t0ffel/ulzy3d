"""Bracelet catalogue: every printable bracelet, by name.

bracelet1 -- openwork links of ornament #1: the meander strokes and frame are
             solid, the background is cut through.
bracelet2 -- the NEGATIVE of bracelet1: each link is exactly the background
             channel of one bracelet1 section; frame and strokes are cut away.
             That channel is one connected double meander whose first and last
             columns run the full height, so the hinges attach to it directly.
             Its grid is 5 x 11 instead of 7 x 13, so the cell size grows; with
             its short toggle clasp the links are also longer than bracelet1's.
             The bracelet is narrower and lighter.
bracelet3 -- openwork links of ornament #2: each link is one paired twin-spiral
             frame with its thin central stem and unbroken bottom channel; 7 links
             with a compact fold-over latch.

Clasps (clasps.py): bracelet1 engraved snap box, bracelet2 T-bar toggle, bracelet3
fold-over latch. All share recessed hinges and wrist sizing (chain.Chain). Print flat,
no supports. To add a bracelet: put its grid in ornaments.py and add an entry
here, with any clasp.
"""
from .chain import Chain
from .clasps import BoxClasp, LatchClasp, ToggleClasp
from .grid import negative
from .ornaments import ORNAMENT1_SECTION, ORNAMENT2_SECTION

BRACELETS = {
    "bracelet1": Chain(ORNAMENT1_SECTION, name="bracelet1", clasp=BoxClasp),
    "bracelet2": Chain(negative(ORNAMENT1_SECTION), name="bracelet2", clasp=ToggleClasp),
    "bracelet3": Chain(ORNAMENT2_SECTION, name="bracelet3", links=7, clasp=LatchClasp),
}

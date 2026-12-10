"""Openwork links of ornament #2 with a compact fold-over latch: each of the 7 links is one
paired twin-spiral frame with its thin central stem and unbroken bottom channel."""
from ulzy3d.chain import Chain
from ulzy3d.clasps import LatchClasp
from ulzy3d.ornaments import ORNAMENT2_SECTION

PIECE = Chain(ORNAMENT2_SECTION, name="bracelet_spiral", links=7, clasp=LatchClasp)

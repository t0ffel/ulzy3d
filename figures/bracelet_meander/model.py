"""Openwork links of ornament #1 with an engraved snap box clasp: the meander strokes and
frame are solid, the background is cut through."""
from ulzy3d.chain import Chain
from ulzy3d.clasps import BoxClasp
from ulzy3d.ornaments import ORNAMENT1_SECTION

PIECE = Chain(ORNAMENT1_SECTION, name="bracelet_meander", clasp=BoxClasp)

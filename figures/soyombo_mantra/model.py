"""A pocket prayer wheel, a хүрдэ, in the form of a Soyombo: flat, four parts put together by hand.

The sun is a dial in its moon. One turn of it, clockwise, brings the next syllable of the mantra
ཨོཾ་མ་ཎི་པདྨེ་ཧཱུྃ to the window over it, with its sound in Latin capitals, and holds it there for a
third of the turn. An internal Geneva does that (`GenevaRing`); a ratchet clicks as each syllable lands
and stops it turning back. To put it together, no glue:

  1. lay the wheel in the case, on the rail, its fingers in the notches
  2. set the dial in the wheel, below the middle, its pit up: the lock, the crescent under it, goes
     into a hollow, the pin between two slots
  3. press the lid straight down over the dial, the key under the flame, until it snaps

To open it, lift the lid with a fingernail in the notch at the bottom, and pull the dial. A hole in the flame is to hang it by.
"""
from .design import DESIGN

PIECE = DESIGN.lock().piece()

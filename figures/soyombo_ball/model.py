"""The ball Soyombo: flat, but its sun is a whole ball that turns any way in a short ring.

Flame, moon and the ring's back are one flat body. The ball stands out on both sides, so it
cannot print in place without supports: it prints as two domes on their flat faces, and the
ring's front is a cap with a bayonet lock (`BayonetSocket`). To put it together, no glue:

  1. press the domes into a ball, on the pin
  2. lay the ball in the body, from the front: there the ring is open to its full width
  3. drop the cap in, its three lugs through the three slots, and turn it clockwise until it
     clicks. The other way opens it.

Should the pin ever slip, the closed ring still holds both domes.

The cap's rim is the sun's rays, long and short, which also give the fingers a grip. A meander
band (ornament #1) runs right round the ball at its widest, in sunk relief: the ground is cut
away and the pattern stands level with the ball, so that it still turns. The domes meet across
the band, in the middle of two of its bars; the six-sided pin lines them up. Flame and moon both
rise from their edges to a ridge. A hole in the flame's middle tongue is to hang it by.
"""
from .design import DESIGN

PIECE = DESIGN.lock().piece()

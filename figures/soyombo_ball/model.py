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
from ulzy3d.joints import BayonetSocket

from . import parts
from .connectors import Bridges
from .drawings import APART, DRAWINGS
from .figure import BallSoyombo, Built

# The sun stuck at the least gap, 0.2 mm, all round it: 0.3 mm lets it roll. To hold it as
# firmly, the ring is 2 mm thicker, rim, lugs and the pocket's floor each 1 mm higher.
SOCKET = BayonetSocket(gap=0.3, height=11.0, rim=8.2, lug_top=5.4, floor=4.0)
BALL_R = SOCKET.ball_r  # mm, the sun
R = SOCKET.outer_r      # mm, ring outside: moon and flame follow from it
TIP_R = 0.6             # mm, points of flame and moon rounded for the fingers

HALO_D = 0.5            # mm, V groove round the cap's front, inside the rays
BAND_N = 6              # periods round the ball, half of them on each dome: even
BAND_CUT = 0.7          # mm, how deep the ground lies
BAND_WALL = 50.0        # deg from flat at least, walls that face down: no overhang

PIN_R, PIN_L = 3.0, 16.0    # mm, six-sided hole, to its corners; pin length
PIN_DEEP = PIN_L / 2 + 0.3  # mm, hole in either dome, up to its pointed roof
PLAY = 0.06             # mm, pin to hole: printed holes come out small, so a push fit

EDGE, SLOPE = 3.8, 0.75     # mm, height of moon's and flame's edges; rise per mm in, to the ridge
HANG_R, HANG_BEVEL = 1.5, 0.4       # mm; both its edges bevelled, to spare the cord

WEB_H = 3.0             # mm, webs across the gaps: from the bed, lower than the edges they join
WEB_MOON, WEB_FLAME = 8.0, 4.0      # mm, half widths

MOON = DRAWINGS.moon(R, 1.0)
OUTLINE = parts.along(parts.rounded(DRAWINGS.flame(R, 1.0), TIP_R))
HANG = DRAWINGS.cord(R, 1.0)
BRIDGES = Bridges(R, R * APART, WEB_H, WEB_MOON, WEB_FLAME, MOON[1])


def make() -> Built:
    h = SOCKET.height
    rays = DRAWINGS.rays(R, SOCKET.rim, h - SOCKET.rim, SOCKET.bevel)
    hole = parts.hang_hole(HANG, HANG_R, HANG_BEVEL, OUTLINE, EDGE, SLOPE, 2 * h)
    return Built(
        sun=parts.sun(BALL_R, SOCKET.foot, PIN_R, PIN_L, PIN_DEEP, PLAY, DRAWINGS.band, BAND_N,
                      BAND_CUT, BAND_WALL),
        ring=parts.ring(SOCKET, rays, DRAWINGS.halo_r(R), HALO_D),
        moon=parts.ridged_moon(MOON, TIP_R, EDGE, SLOPE),
        flame=parts.ridged_flame(OUTLINE, EDGE, SLOPE) - hole,
        bridges=BRIDGES)


PIECE = BallSoyombo(SOCKET, make, pin_l=PIN_L, moon_d=2 * MOON[0][1], flame_outline=OUTLINE,
                    hang_at=HANG, bridges=BRIDGES)

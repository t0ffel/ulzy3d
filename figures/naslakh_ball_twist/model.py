"""The naslakh ball: a ball of two parts that screw together, and from above, the түмэн наслах.

The black part is the sign's strokes, the white part its ground; they interlock right through
the ball along a 75 deg twist (`ScrewBall`). A square meander runs round its middle. From straight above the two colours draw the sign
exactly; from below it is swirled. Each part prints upright on its foot, with tree supports
under the lower half of the ball.
"""
from ulzy3d.naslakh import RING_IN, naslakh
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.screwball import ScrewBall

# 45 mm: on 40 mm the white channels, 2 mm less the clearance, come out under a wall's width
# where the twist is undone near the rim. The sign fills 88% of the ball; strips and gaps are held to 1.6 mm, not the 1.2 mm print limit, as the ground's
# strips are tall and thin. 75 deg of twist: as steep as those widths allow. Outside its round
# seams, the ring's and the hoop's, a part would end in a knife edge: cut back to a ledge. The
# foot, 11 mm across like the reference's, held on the bed by a brim. Round the middle, on the
# white hoop, soyombo_ball's square meander, raised 0.7 mm: 10 mm tall, 2.35 mm of hoop behind.
# The white hoop round the sign, 2.5 mm at most and 0.8 mm at its ledges, was thin: its strands
# peeled off, worst at the lower ledge, which stands on supports. The black ring ends at 0.95 of
# the disc, 0.10 wide like the bands and stems, not 0.15: the hoop gains 1 mm, 3.5 at the middle;
# and it ends in 1.2 mm ledges (three beads), 9.8 mm above and below the middle.
# To get it apart, pushed and pulled, not turned: underneath, the black ring's band levelled
# flat 13.7 mm below the centre (as deep as the ledge its inner seam is cut to on top), a short
# cylinder with a 1.2 mm notch round its side, 1.5 mm above the flat, for a finger to catch and
# pull by; all within the ring, so it still screws through the white. The top keeps the ball's
# curve. Both parts' edges bevelled 0.3 mm at the foot, where the first layer squashes out.
# The hole swept 0.1 mm along the screw each way: the sides of the strips far out slant most
# (the ring's cuts, 16.8-18.8 mm out: 25 deg measured, the helix 26-29 deg there), their layers
# step out the most and rubbed. Square to the walls the ring's cuts gain 0.04 mm (0.21 to 0.25),
# the frets' outer ends 0.03, the round seams and the middle nothing. From 0.12 the
# white strips beside the frets, ~10 mm out, pinch under 1.6 mm; from 0.15 the corners by the
# ring's cuts sharpen. (Unswept, the ring's arc tips and the white tips by its inner seam are
# corners of 45 to 55 deg, under 1.6 mm at their points; the sweep leaves them be.)
RING_OUT = 0.95
PIECE = ScrewBall("naslakh_ball_twist", naslakh(joined=True, ring_out=RING_OUT), radius=22.5,
                  twist=75.0, inset=0.88, wall=1.6, rings=(RING_IN, RING_OUT), hoop_end=1.2,
                  foot_r=11.0,
                  band=tuple(ORNAMENT1[1:-1]), band_n=6, band_depth=0.7,
                  flats=(RING_IN, RING_OUT), notch=1.2, bevel=0.3, sweep=0.1)

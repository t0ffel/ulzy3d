"""The naslakh ball: a ball of two parts that screw together, and from above, the түмэн наслах.

The black part is the sign's strokes, the white part its ground; they interlock right through
the ball along a 75 deg twist (`ScrewBall`). A square meander runs round its middle. From straight above the two colours draw the sign
exactly; from below it is swirled. Each part prints upright on its foot, with tree supports
under the lower half of the ball.
"""
from ulzy3d.naslakh import RINGS, naslakh
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.screwball import ScrewBall

# 45 mm: on 40 mm the white channels, 2 mm less the clearance, come out under a wall's width
# where the twist is undone near the rim. The sign fills 88% of the ball, so the white hoop round
# it is ~2.4 mm; strips and gaps are held to 1.6 mm, not the 1.2 mm print limit, as the ground's
# strips are tall and thin. 75 deg of twist: as steep as those widths allow. Outside its round
# seams, the ring's and the hoop's, a part would end in a knife edge: cut back to a ledge. The
# foot, 11 mm across like the reference's, stands on a 0.4 mm bed tie. Round the middle, on the
# white hoop, soyombo_ball's square meander, raised 0.7 mm: 10 mm tall, 1.36 mm of hoop behind.
PIECE = ScrewBall("naslakh_ball_twist", naslakh(joined=True), radius=22.5, twist=75.0,
                  inset=0.88, wall=1.6, rings=RINGS, foot_r=11.0, tie=0.4,
                  band=tuple(ORNAMENT1[1:-1]), band_n=6, band_depth=0.7)

"""The naslakh ball: a ball of two parts that screw together, and from above, the түмэн наслах.

The black part is the sign's strokes, the white part its ground; they interlock right through
the ball along a 60 deg twist (`ScrewBall`). From straight above the two colours draw the sign
exactly; from below it is swirled. Each part prints upright on its foot, with tree supports
under the lower half of the ball.
"""
from ulzy3d.naslakh import naslakh
from ulzy3d.screwball import ScrewBall

# 45 mm: on 40 mm the white channels, 2 mm less the clearance, come out under a wall's width
# where the twist is undone near the rim. 60 deg of twist, not 90, for the same reason.
PIECE = ScrewBall("naslakh_ball_twist", naslakh(joined=True), radius=22.5, twist=60.0)

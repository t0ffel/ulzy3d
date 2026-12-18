"""The naslakh ball: a ball of two parts that screw together, and from above, the түмэн наслах.

The black part is the sign's strokes, the white part its ground; they interlock right through
the ball along a 75 deg twist (`ScrewBall`). A square meander runs round its middle. From straight above the two colours draw the sign
exactly; from below it is swirled. Each part prints upright on its foot, with tree supports
under the lower half of the ball.
"""
from ulzy3d.naslakh import RING_IN, RINGS, naslakh
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.screwball import ScrewBall

# 45 mm: on 40 mm the white channels, 2 mm less the clearance, come out under a wall's width
# where the twist is undone near the rim. The sign fills 88% of the ball, so the white hoop round
# it is ~2.4 mm; strips and gaps are held to 1.6 mm, not the 1.2 mm print limit, as the ground's
# strips are tall and thin. 75 deg of twist: as steep as those widths allow. Outside its round
# seams, the ring's and the hoop's, a part would end in a knife edge: cut back to a ledge. The
# foot, 11 mm across like the reference's, held on the bed by a brim. Round the middle, on the
# white hoop, soyombo_ball's square meander, raised 0.7 mm: 10 mm tall, 1.36 mm of hoop behind.
# To get it apart: a 2 mm dish round the white top, for a thumb to push the black part out at the
# foot by its strokes standing in it (in the foot it was a ceiling the slicer filled with support); notches round the black ring (24, less those by a white crossing), top and bottom, to turn it by; and
# both parts' edges bevelled 0.3 mm at the foot, where the first layer squashes out.
PIECE = ScrewBall("naslakh_ball_twist", naslakh(joined=True), radius=22.5, twist=75.0,
                  inset=0.88, wall=1.6, rings=RINGS, foot_r=11.0,
                  band=tuple(ORNAMENT1[1:-1]), band_n=6, band_depth=0.7,
                  dimple=2.0, dimple_r=8.0, grip=(RING_IN, 1.0), grip_n=24, grip_w=1.6,
                  grip_d=1.0, bevel=0.3)

# Naslakh ball (twist) — design

## Intent

A ball fidget that comes apart and screws back together, like the "vortex spheres merging into
one" ball (`assets/Fidget_balls_that_come_together_by_lamis3d_240721.3mf`). Seen from above, it
shows the round Buryat longevity sign, түмэн наслах (tümen naslakh, "live ten thousand years"):
one part is the sign's black strokes, the other its white ground.

## Goals

- Two parts, black and white, each one piece, interlocking right through the ball.
- From straight above, the two colours draw the sign exactly. From below, the same parts show it
  swirled by the twist.
- They part by a screw motion: 60 deg of twist over the ball's height.
- 45 mm across, PLA, 0.2 mm layers, on a Bambu P2S.

## Non-goals

- Click or detent: friction holds it closed, as in the reference.
- Slicer settings in the 3MF: the README names them.

## Anti-goals

- A copy of the reference mesh. Built from scratch; the reference is only the idea and its
  print settings. The sign is redrawn from rectangles and strokes, not traced from the stock
  picture in `assets/`.
- Loose bits: a white pocket the black strokes cut off, or a black stroke on its own.

## Approaches considered (printing)

A whole ball overhangs more than 45 deg below its middle whichever way it stands.

1. Each part in two halves split at the equator, joined after printing: round, no supports, but 4
   prints and weak joins in the black lattice.
2. A conical bottom: no supports, but no longer a ball.
3. **Chosen:** upright on a small flat at the bottom pole, tree supports under the lower dome, as
   the reference itself is printed (tree(auto), tree_slim, 42 deg, not build plate only).

## Design

- **Sign** (`ulzy3d.naslakh`): a CrossSection in a disc of radius 1. Ring in four arcs, a hooked
  fret in each quarter, three bands, a short stub between each pair of bands. The lower stub is
  not in the picture: it makes the strokes one piece. Hooks end clear of the ring, so the white
  inside them stays joined to the rest.
- **Ball** (`ulzy3d.screwball.ScrewBall`): the strokes, scaled to 92% of the ball, are extruded
  through the whole ball with a constant twist; the black part is the ball inside them, the white
  part the ball outside them less a clearance. The outer 8% is white: a hoop that holds the white
  ground together. Before the extrusion each point of the sign is turned back by the twist at the
  height where the ball's top surface is above it, so the top view is exact. Near the rim the
  top falls so fast that undoing all of it shears the strips thin; there the height used falls
  no steeper than 1 mm per mm, and the top view is turned by up to ~1 mm at the rim.
- **Size, decided after measuring**: at 40 mm and 90 deg the white channels (2.1 mm in the sign,
  less 2 x 0.25 mm clearance, less the shear) come out under 1.2 mm and pockets break off. Chosen
  with the user: 45 mm and 60 deg (others were 50 mm at 90 deg, or thinner strokes at 40 mm). The
  frets' bars also end shorter (0.50 of the radius), leaving ground between them and the ring.
- **Clearance**: 0.2 mm square to the helical walls; in a horizontal section that is 0.2 / cos of
  the steepest helix, taken in the extrusion's own section so the twist cannot thin it.
- **Joint** (`ulzy3d.joints.ScrewLattice`): invariants: clearance at least the print limit, helix
  no steeper than the overhang limit (the inside prints without supports). Mechanics: closed,
  parts do not overlap and keep the clearance; slid along the screw they keep it all the way and come
  fully apart; every horizontal section's strips and gaps are at least one wall wide.
- **Supports** (`Piece.supported_below`, optional): mm above the bed up to which the slicer's
  supports hold the part. `check_piece` leaves out overhangs and mid-air starts lower than that.
  For this ball: the equator. Above it everything must print unsupported, as before.
- **Plate**: loose parts, each its own object, upright on its foot, side by side.
- **Straight variant**: the same `ScrewBall` with twist 0, kept as the sketch
  `figures/naslakh_ball_straight/sketch.py`: the sign exact from both ends, sliding straight.

## Left to the builder

- Foot size: enough bed contact for both parts with a brim.
- How many slide positions the sweep samples.

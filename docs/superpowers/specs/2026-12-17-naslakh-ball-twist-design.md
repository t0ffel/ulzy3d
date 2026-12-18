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
- They part by a screw motion: 75 deg of twist over the ball's height.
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

## Second round (after review)

- **Sturdier ground**: the sign fills 88% of the ball (hoop ~2.4 mm), and strips and gaps are held
  to 1.6 mm (`ScrewLattice.wall`), not the 1.2 mm print limit. To pass, the sign's white gaps are
  wider: slit 0.065, bands (0.18, 0.28), middle band 0.05, bars from 0.42, ring from 0.85, the
  hooks shorter (they read as small nubs now). Twist 75 deg, up from 60: the most those widths
  allow (at 80 deg the hooks' pockets pinch off).
- **Clearance compared with the reference**: lined up, the reference's halves keep 0.20 mm in a
  horizontal section, ~0.15 mm square to its walls at the rim, at 3 deg/mm of twist. Ours: 0.2 mm
  square to the walls, 1.67 deg/mm.
- **Knife edges**: tried first as a V-groove along every seam (`ScrewBall.groove`, kept, off).
  It cut the slicer's unprinted outlines from 56 to 12, but its sloped sides came out as hundreds of
  0.2-0.3 mm stair-step misses. The misses that mattered were all outside the round seams, where
  an upright wall meets the ball at a slant (28 deg at the hoop, 42 at the ring): there a part is
  cut back where it would be thinner than 0.8 mm (`ScrewBall.rings`). Sliced: no lasting gaps.
- **Foot and bed tie**: foot 22 mm across, like the reference's. Each part stands on a 0.4 mm
  plate (`ScrewBall.tie`) tying its strips together on the bed (5 and 6 of them), which also takes
  the first layer's squish; it is peeled off after printing, as the reference's orange half has
  a 0.85 mm ring at its fin ends that overlaps the blue half's cap.
- **Slicer checks**: geometry is checked on the plate sliced without supports (Bambu Studio's
  support layers fall between the part's and read as gaps). A second slice, with the tree
  supports, checks that they stay below `supported_below`; the support probe allows support
  only below it too.

## Meander round the middle

- soyombo_ball's square meander (ORNAMENT1 without its edge bars) runs round the equator on the
  white hoop, made the same way (`ScrewBall.band`): square Mercator cells, ground 0.7 mm deep,
  walls the intersection of a cut square to the ball and one laid back 50 deg, so none
  overhangs. Six periods round: 1.96 mm cells, a band ~10 mm tall, leaving 1.36 mm of hoop
  behind its ground (1.2 needed).
- Tried first: eight endless knots sunk in the hoop; dropped for the meander.

## Bed tie dropped

- The 0.4 mm bed tie was one solid with each part, a closed bottom that would have stopped the
  other part's columns: it could not be peeled off. Gone (`ScrewBall.tie` with it); the strips
  on the foot are held by a 5 mm brim, as the reference is printed.

## Getting it apart

The first print was very tight and had nothing to push or turn by.

- **Thumb dish** (`ScrewBall.dimple`): 2 mm deep, 8 mm round, in the white foot only, with a
  0.4 mm upright rim (a dish alone meets the foot at a knife edge). The black strokes stand
  in it: a thumb pushes them while the fingers hold the white hoop.
- **Grip notches** (`ScrewBall.grip`): 24 places round the black ring, top and bottom, 1.6 mm
  wide and 1 mm deep, from 1 mm inside the ring out across its seam (a notch from the ring's
  edge left a 0.27 mm lip under its curved floor). A notch within 0.8 mm of a white crossing
  of the ring is left out, or it would leave a sliver: 22 remain.
- **Bevel at the foot** (`ScrewBall.bevel`): both parts' edges drawn back 0.3 mm at the
  foot, narrowing to nothing 0.3 mm up, in four steps, against the first layer's squish.
- Not done: a wider gap (0.3 mm), proposed with a test coupon; next if it is still tight.

## Thumb dish moved to the top

- Printed, the dish in the white foot was a near-flat ceiling over the bed: the tree supports
  (not build plate only) filled it, z 0.2-1.4 mm, and could not be got out of it. No dish left.
- Now round the top pole: 8 mm round, 2 mm deep below a 0.4 mm upright rim, cut from the
  white only. A top surface, so nothing under it. The thumb presses the black strokes standing
  up to 3.9 mm proud in it and pushes the black part out at the foot. The white foot is flat.
- From above, the black strokes are still exact; the white between them inside the dish is
  seen on its floor, up to 3.9 mm lower, turned by the twist there (~0.35 mm at r = 6 mm).

## A thicker hoop

- Printed, the white hoop round the sign was thin, 2.5 mm at the middle (1.36 behind the
  meander) and ending in 0.8 mm ledges at 8.6 mm above and below it; strands peeled off it, worst
  at the lower ledge, which stands on the supports.
- The black ring ends at 0.95 of the sign's disc (`naslakh(ring_out=)`), 0.10 wide like the
  bands and stems, not 0.15: from above it reads lighter, and the white rim round it wider. The
  hoop gains 1 mm: 3.5 at the middle, 2.35 behind the meander.
- Outside the outermost round seam the hoop ends in 1.2 mm ledges, three beads
  (`ScrewBall.hoop_end`), 9.8 mm above and below the middle. The step there, from the ball down
  to the black ring, is 1.4 mm, up from 1.0.
- Not done: a smaller sign (inset 0.86 or less) would thicken the hoop too, but narrows its
  strips under 1.6 mm.

## Push and pull, not turn

- The dish on top is gone again: the top stays clean. Turning is not how it is used, so the
  notches went too.
- **Flat underneath** (`ScrewBall.flats`, `flat_z`): the black ring's band, r 16.8-18.8 mm,
  levelled flat 13.7 mm below the centre (the height `ring_ends` cuts it to above its inner
  seam), up to ~1.3 mm proud of the ball at its outer edge. The white crossings of the ring are
  raised with it, so the flat is whole; raised through the same twisted extrusion, they still
  screw apart. Tried first flat top and bottom too: the cylinder looked bad on top, which keeps
  the ball's curve.
- **Notch** (`ScrewBall.notch`, `notch_lip`): 1.2 mm deep round the flat band's side, 1.5 mm
  above the flat; its floor level for a finger to pull on, its roof sloping up 45 deg, no
  overhang. Tried first a rim out past the band, under the white hoop: it stopped the black part
  going through the white, so the screw only came apart one way. Everything is within the ring
  now, and the parts screw apart either way.

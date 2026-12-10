# Soyombo twist fidget — design

## Intent

An egg-sized, print-in-place fidget shaped as the top of the Soyombo — flame, sun, moon —
that twists and stretches in the hand like the "mini twisty dragon egg"
(`assets/mini+twisty+dragon+egg+fidget+12_faster.3mf`). The hand feel (twisting,
stretching out, folding back) is the point; the Soyombo is the form.

## Goals

- One print-in-place object, ~56 mm tall, ~48 mm across, printed upright with no supports
  on a Bambu P2S in PLA.
- Twists/stretches like the egg: the body is made of spiral wedges that slide past each
  other along the spiral.
- Reads as flame / sun / moon by silhouette alone.

## Non-goals (this round)

- Surface relief, scales, rays, ornament (smooth surface first; relief may come later).
- Lower Soyombo elements (triangles, bars, yin-yang, pillars).
- STEP export; build123d integration of this model.

## Anti-goals

- Wedges fuse when printed, or fall apart when stretched.
- A copy of the egg mesh. The geometry is built from scratch; the egg is only a reference
  for the mechanism and its numbers.

## Reference: how the egg works (measured)

- 12 separate bodies (wedges), each 30 deg of the circle, running the full height; each a
  **twisted extrusion** of one 2D section (~2.2 deg/mm, ~125 deg over 56.6 mm) clipped by
  the egg's outer surface. Central hole r ≈ 2 mm.
- Neighbouring wedges are separated by 0.4 mm gaps.
- Each wedge carries on one side an **arrowhead tongue** (neck ~1.2 mm, head ~3 mm) at
  r ≈ 8–12 mm, captured in a matching pocket in its neighbour, 0.4 mm clearance all round.
  All 12 seams are jointed (closed ring).
- Because every wedge is the same section twisted at the same rate, a wedge moved by a
  screw motion (Δz with rotation Δz·rate) still fits its neighbours' tongue/pocket: the
  wedges slide along the spiral. Stretching = staggering the wedges along z.
- Near the narrow top (r < ~8 mm) the joints end; only plain wedge tips remain.

## Revision 2 (2026-12-09): flame, sun = moon, shallow moon

The first print preview read as a vase. Now:

- **Silhouette in pieces meeting at sharp corners** instead of one spline.
- **Moon**: a shallow dish (horn tip at z 9.6) with a **sharp horn ring**. Inside the horns
  a concave face drops to a **hollow (впадина)** where the moon cradles the sun.
- **Sun**: a true sphere whose diameter equals the moon's widest diameter (R 21). The hollow
  meets it 42 deg below the equator; any lower and the underside would overhang.
- **Flame**: a V-neck (r 7) separates it from the sun. Above it is a bulb, then a concave
  taper about 28 mm tall. Built from:
  - **Main point**: the central hole (r 2) cuts the 12 wedge slivers into an open ring, so
    the point is a spike over the hole that belongs to wedge 0 alone. It grows from wedge 0
    on a 50 deg corbel and stays more than 0.4 mm clear of the other wedges. A screw motion
    keeps it inside the hole cylinder plus wedge 0's own twisted slice, so sliding still works.
  - **Side flames**: 6 curved, flattened tongues that lick out and up to needle tips. They
    are built in the wedges' untwisted frame, warped by the twist, and centred on every
    other wedge. Their tips sit past the dovetails (r 13.4 > SEAM_R0), so each tip stays
    whole inside one wedge. Lower down, the joint clearances cut seams through them like
    everywhere else on the body.
- About 42 x 42 x 67 mm. All downward-facing surfaces are within 45 deg of vertical,
  checked per wedge on the mesh; boolean slivers under 0.001 mm^2 are ignored.

## Revision 3 (2026-12-09): three-tongue flame, moon-sun stem

- **Stem**: a short neck (r 11, 3 mm tall) lifts the sun clear of the moon. Under its
  equator the sun becomes a 42 deg cone down to the stem. The moon's inner face drops
  beneath the sun about 2+ mm clear, down to a floor at the stem's foot.
- **Flame**: the classic three tongues (past, present, future), centred on wedges 0, 4 and
  8. Each one spans 3 wedges and peels off the core through a deep notch, and is roofed to a
  single point over its middle wedge. The tongue profiles are revolved within their sectors,
  so the twist leaves their slopes alone (overhang is a 2D check). The main point stays: the
  spike over the hole on wedge 0.
- **Joints moved out**: JOINT_R 10 -> 13.5, so the whole flame (r < 11.3) sits in plain
  wedge sectors with no dovetails cutting the tongues. The dovetails still run whole through
  more than 20 mm of the sun; they show where the stem, the moon's base and the sun's top cut
  them.
- About 42 x 42 x 73 mm.

## Revision 4 (2026-12-09): emblem proportions, crescent moon, three flames

The review: the moon read as a flowerpot, the sun dominated (a gourd), and the tongues looked
like a crown.

- **Sun Ø = moon Ø dropped.** Horns are now wider than the sun, so from the side a V-notch
  between horn and sun shows the crescent.
- **Sun**: R 17.5. The three parts now have similar heights (moon ~28%, sun ~34%, flame
  ~39%). Overall about 46 x 66 mm.
- **Moon**: the outside is a convex arc (R 23), about 5 mm off the sun. The 45-deg limit
  widens the base to r 17, which gives more bed contact. It rises to knife-edge horns at
  r 22.3, z 18.2 that lean in toward the sun. The inner face falls well clear of the sun to
  a floor at the stem (r 9).
- **Flame**: 3 flames in all. The main one is a slim teardrop core to the point, fanning out
  of the r 6 waist. Two side tongues on opposite wedges (0, 6) each span 3 wedges. Their
  outer edge is an S-curve: it swells, sweeps up and curls in so the tip leans toward the
  main point. A parabolic roof gives each tongue a soft point.
- **Joints**: JOINT_R 11.5, so the flame (r <= 9.3) stays in plain sectors. The dovetails
  stay whole through 26 mm of the sun.
- **Collar bead at the waist**: skipped. Its underside would be an unsupported overhang.

## Revision 5 (2026-12-09): a flame from every side

The review: the flame didn't read as the Soyombo's flame from the side. The tongues were blunt
and curled in (a tulip bud), one pair vanished in front of the core from 90 deg, and the main
point floated over an open ring.

- **Emblem layout in every side view**: 4 side tongues (wedges 0, 3, 6, 9) around the main
  flame. From any azimuth the main flame stands between tongues, with daylight on both
  sides. At in-between angles a side shows two tips, the front and the back tongue.
- **Tongues**: stacked ellipses along the wedge's twisted mid-plane. They swell out of the
  waist, part from the core at a deep notch and taper to a point, with an S-curved outer edge.
  The free part fits in one wedge, so no seam splits a tip.
- **Main flame**: an ogee, with a shoulder where the wedges end and then a drawn-out point.
  The corbel starts lower (12 mm over the waist), so it is hidden inside the hole.
- Size, joints, sun and moon unchanged.

## Revision 6 (2026-12-09): three flames in all

The emblem's flame has exactly three tongues. Revision 5's 4 side tongues made 5 flames.

- **SIDE_N 4 -> 2**: two side tongues on opposite wedges (0, 6) beside the main flame, 3 flames
  in all. From the front: tongue, main flame, tongue. Seen edge-on the tongues hide behind
  the main flame, as with a flat emblem.
- Tongue and main flame shapes, size, joints, sun and moon unchanged.

## Revision 7 (2026-12-10): end stops

The first print fell apart: the wedges slid all the way out along the spiral. This spec had
said the egg has no end stop. It has one, hidden inside the joints, the same at all 12 seams:

- **Egg**: at mid-height (z 22.5-25.4) the tongue's head carries a peg, which runs in a deeper
  groove at the back of the neighbour's slot. The groove is closed at z 1.0 and from z ~46.5
  up, so neighbours stop about 21 mm either way.
- **Soyombo**: the same, inside the sun (`STOP_ZONE`), where the body walls the groove in.
  The peg's underside and the groove's roof are ramps that print without supports. Neighbours
  stop about 8 mm either way, up to 6 x 8 mm across the ring.
- Outside shape, dovetails and gaps unchanged.

## Approaches

1. build123d `extrude_linear_with_rotation` per wedge + boolean with revolved body —
   fits the repo, but OCC twisted-solid booleans with 0.4 mm gaps are slow and fragile.
2. **manifold3d (chosen)**: `CrossSection` → `extrude(twist_degrees=...)` → intersect
   with a revolved body → mesh 3MF. Fast, booleans guaranteed manifold; adds a
   dependency, mesh-only output.
3. Reshape the egg mesh — dropped: not the user's design, scales baked in.

User picked 2.

## Shape

Profile r(z), revolved about z (all numbers are starting values, tunable constants):

```
 z=56  ·              flame tip (point / small round)
        \__
           \          flame: taper, slight inward curve (ogive)
 z≈34      (          sun: near-sphere bulge, max r ≈ 20
           (
 z≈24   ___)  ← groove (V, ~1.5 mm deep) where the moon horns meet the sun
       /    \         moon rim / horns: ridge, r ≈ 24
      |      |        moon cup: rounded bowl
 z=0   \____/         flat base, r ≈ 14 (stands, bed contact)
```

- Moon: bowl from a flat base (r ≈ 14) widening to a rim ridge (r ≈ 24) at z ≈ 22–24.
- Groove between moon rim and sun: radius never below the joint zone + wall (≥ 14 mm), so
  joints run uninterrupted through it.
- Sun: bulge, max r ≈ 20 at z ≈ 34.
- Flame: tapers from the sun to the tip; wedge ends at the top separate into the flame
  tongues (12 tips spiralling), as on the egg.

Constraint: printed upright without supports, so every downward-facing part of the
profile (the bowl's outside, the sun's underside below the groove) stays ≤ 45 deg from
vertical.

## Mechanism

- 12 wedges, twist rate ≈ 2.2 deg/mm (same handedness as the egg), central hole r = 2.
- Gaps 0.4 mm between wedges (egg-proven; `tests/printing.py` MIN_GAP is 0.2).
- Arrowhead tongue + pocket per seam, egg-like dimensions, at r ≈ 7–12 mm.
- Joints run from just above the base to where the profile narrows below ~13 mm.
  Joint ends at top and bottom: tongue and pocket simply end (as in the egg); the
  captured length is what holds the wedges together.

## Build

- `src/ulzy3d/soyombo.py`: profile, 2D section, wedges, intersect, 3MF writer.
- CLI: `ulzy3d plate soyombo --out build/soyombo.3mf` (and a `make soyombo` target).
- 3MF: one object with 12 parts (or 12 meshes in one object), bottom at z = 0, centred on
  the P2S bed. Written directly as 3MF XML (manifold3d has no 3MF writer).
- Dependency: `manifold3d`.

## Tests

- 12 disjoint bodies; each a valid manifold (genus as expected, no self-intersections).
- Minimum gap between any two neighbours ≥ 0.35 mm along the whole height.
- Screw-slide check: moving one wedge by a screw motion of a few mm leaves it disjoint from
  its neighbours (it slides, it doesn't jam) — inside the joint zone.
- Joint capture: a wedge moved purely radially outward by 1 mm collides with a
  neighbour (it can't fall out sideways).
- Overall size ≈ 56 × 48 mm; flat base contact ≥ MIN_BED_CONTACT; fits P2S.

## Left to the builder

- Exact profile curves (splines or arcs) within the sketch above.
- Exact tongue shape; mesh resolution (circular segments, extrusion slices — twist needs
  enough `n_divisions` for smooth spirals).
- 3MF writer details (Bambu Studio must open it as one object).
- ~~Whether the stretched shape needs an end stop~~: it does, see revision 7.

## Revision 8 (2026-12-10): a flat flame, in one piece

The review: the flame was too sharp. Its needle tips poked the fingers. A main point made of 12
thin wedge slivers felt sharp too.

- **Approaches** (each one rendered, front, side, 3/4 and top, next to the flat spinner):
  - A. The same flame with round tips. Smallest change. It looked like fingers, and the
    slivers stay.
  - B. A flat flame 4.6 mm thick that twists with the wedges, about 50 deg over its height.
    Two wedges carry it, with one seam up the middle. Biggest flame, 18 mm wide.
  - **C (chosen)**. A flat, straight flame, the flat Soyombos' outline, on one wedge. Smaller,
    11 mm wide.
- **Central post**: wedge 0 owns a solid post through the whole height, r 5.4 (`post_r` on
  `ScrewSlideJoint`). It replaces the r 2 hole and its corbelled spike. The other 11 wedges
  start a gap outside it and slide round it. A post is round, so any screw motion keeps it
  clear of them: the flame on top can be any shape inside r 5.4. A wider post would weaken
  the stem, which the other wedges keep round it: each keeps >= 45 mm^2 there.
- **Flame**: the flat figures' outline, redrawn so its tongues never pinch shut: a round bulb,
  open drop-shaped notches, wavy side tongues and an S-curved middle one. Tongues at least
  1.25 mm wide, ends rounded r 0.6. 5 mm thick, all edges rounded r 1.2. 11 mm wide (the post
  shaves 0.3 mm off its widest edges), about 18 mm tall, in the plane of the twist at mid-flame. Its bulb sinks into the top of the sun.
- **Sun**: a whole sphere to the pole now (no waist). Over the post its top is plain and in one
  piece, a round cap under the flame.
- **Stem**: STEM_R 15.5, as since the stem was strengthened. Round the post the other wedges keep
  a ring from r 5.8 to 15.5, which joins their moon parts to their sun parts.
- **Bevels**: radii (5.8, 9), so they start outside the post.
- About 46 x 64 mm (was 70.8). Moon, sun band, frieze, dovetails and end stops unchanged.

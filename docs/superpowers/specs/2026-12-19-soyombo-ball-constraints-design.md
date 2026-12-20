# Soyombo ball as constraints: design

Status: proposed, not yet approved.

## Intent

Restate `soyombo_ball` as `naslakh_ball_twist` already is: variables that say where their value
comes from, rules that say what they rest on, and sizes worked out instead of tuned. Today it is
about 40 module constants, some tied to each other only by comments.

The telling case is the ring. Its gap went 0.2 → 0.3 mm because a printed sun stuck; then `height`,
`rim`, `lug_top` and `floor` were each raised by hand until the ball was held again. With
constraints that is one change (`sun_gap_mm`), and the rest follows.

## Goals

- `design.py`, `solved.lock` and a `model.py` that only builds from the lock.
- Every number has a source and a reason; every rule has a basis and fails when spoiled.
- Ring height is worked out, the least that holds the ball; the ring's lock follows from it.

## Non-goals

- Searching. Every size here has a formula (below).
- New looks: flame, moon, rays and meander keep their shapes.
- Moving the dome's meander or the piece into the engine. No second figure needs them.
- Projecting the flame. A projection (`ball.project`) is for art on a curved face, as the naslakh
  sign on its ball. Here flame and moon lie flat: they are placed and ridged, not projected.
- The other figures. The naslakh sign as an SVG is a follow-up (Art, How it is stored).

## Model: parts, connectors, art

Three kinds of thing, kept apart in the code as here.

**Parts**: the emblem's four, each with the pieces it is made of.

| Part | Pieces | Made by |
|---|---|---|
| **sun** | 3: `dome`, `dome`, `pin` | ball less the meander's ground; the pin lines the domes up |
| **ring** | 2: `hoop`, `cap` | `BayonetSocket`; the cap carries rays and halo |
| **moon** | 1 | `ridge` of its outline |
| **flame** | 1 | `ridge` of its outline, less the cord hole |

**Connectors**: what holds parts to each other. No part knows of them.

| Connector | Between | Kind |
|---|---|---|
| `bridges.moon` | hoop, moon | fused: a low bridge |
| `bridges.flame` | hoop, flame | fused: a low bridge |
| socket | ring, sun | loose: the ball turns, and cannot leave |

Checked on today's figure: hoop, moon and flame without bridges are three bodies, 3.22 mm from hoop to
either; with them, one. Each bridge touches just the two it joins. The pin (dome to dome) and the
bayonet (hoop to cap) work inside one part, so they belong to it.

**Printed pieces** follow: `body` = hoop + bridges + moon + flame; `cap`; `sun1`, `sun2`; `pin`. Seven
pieces designed, five printed.

**Art**: see the next section. Not art: ball, socket, pin, bridges, cord hole. They are mechanism,
set by rules.

## Art

### What it is

An art component is a **flat drawing without a size, that can be redrawn without changing any
mechanism**. All three must hold:

1. *Flat*: an outline in the plane. It could be printed on paper.
2. *No millimetres*: the ring it is drawn against is in the drawing, and gives its scale; it never says how big, deep, steep or
   how many. Those are the design's choices.
3. *Replaceable*: another drawing in its place moves no part and changes no joint. At worst a rule
   fails, and says which.

With the drawing goes its **frame**, what any redrawing must keep: how many outlines and holes, the
tile if it repeats, named **anchors** (places others rely on, such as the flame's cord hole, which a string or key ring goes through).

| Art | Drawn against | Frame | Stored as |
|---|---|---|---|
| `FLAME` | `ring`, 112 units in radius | 1 outline, no holes; anchors `foot` (0, -62), `cord` (3.5, 60) | `flame.svg`, engine |
| `MOON` | `ring`, the same | 1 outline, no holes; anchor `cradle`, its edge under the ring | `moon.svg`, engine |
| `MEANDER` | 1 = a cell | tile 12 x 5, joins itself end to end | text grid, `ulzy3d.ornaments` |
| `RAYS` | `ring`, the same | any number of outlines, each convex, no holes; circle `halo` | `rays.svg`, figure |

**The ring is drawn in each file**, as a circle `ring`. It is the only unit: scale is `ring_radius_mm` over that
circle's radius, place is that circle's centre on the figure's. So no text says "112 = ring radius" for code to
contradict, and what were numbers in code are simply how things are drawn: moon 4/3 of the ring, a sixth
of it away, as the flame is. Checked: placed so, flame, moon and cord hole are today's exactly.

The halo is a trim of the cap, not art, but where it runs is part of the sunburst: its circle is drawn with the rays, and
only its depth is the design's. The rays are one drawing, the whole sunburst: how many, how long and how
wide is all in it, and the design has no number for them.

### How it is stored

As asset files: one SVG per drawing. Whether a shape was first made by eye or by a rule is how it
came about, not what it is; once unitless, nothing in it is left to compute.

```
src/ulzy3d/drawings/flame.svg, moon.svg          shared by figures
figures/soyombo_ball/drawings/rays.svg                   this figure's own
```

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-115 -140 230 448">
  <desc>As in the Mongolian state emblem.</desc>
  <circle id="ring" cx="0" cy="192.6667" r="112"/>
  <path id="outline" d="M-62,0 C..."/>
  <circle id="cord" cx="3.5" cy="-60" r="1"/>
</svg>
```

- `id="outline"` is the drawing; every other `id` is a circle: an anchor at its centre, and a radius
  where one is asked for (`ring`, `halo`). `desc` holds where the drawing comes from (the moon's: two equal circles half a ring
  radius apart).
- The frame stays in code, with the `Art` record: it is what the figure asks of the drawing, so a
  redrawing must not be able to loosen it.
- The loader reads paths of lines, cubics and circular arcs. Inkscape's layers (groups) and its
  notes in its own namespace are read through. Anything else that draws or moves (transforms, text,
  other shapes, images) is refused by name, not skipped: a drawing half read would print.
- Contours are filled even-odd: editors do not keep their direction.
- `Art.digest()` hashes the outline and circles into `solved.lock`. Redraw anything and the lock is refused
  until solved again. The naslakh spec names this gap: its lock cannot see the sign redrawn.

**The meander stays a text grid.** It is an asset already: data, no logic, and readable in a diff.
The bracelets read the same grid cell by cell, which an SVG would not give them.

**What SVG costs**: noisy diffs from editors; a drawing's symmetry no longer holds by construction
(nothing here needs it to); the loader.

Measured through a file and back: the flame's outline differs by 0.002 mm^2, all of it. Arcs come
out finer than today's (160 sides to a circle; the rays' had 32), so the rays gain 3 mm^3 in
903, and the flame 0.6 in 1855.

**The naslakh sign** is art too, by the same test, and belongs in an SVG. Its one parameter in use,
`ring_out`, is a share of the drawing, fixed by choice, and solved for by nothing. Tried: its
outline read back from an SVG gives the same twist, 76, bound by the same rule. It is a follow-up of
its own, since it changes another figure's design, lock and recorded shapes: `ring_out` leaves the
variables, and the ring's two radii become anchors.

### How it is applied

Three steps, always in this order:

1. **Place**: `art.place(scale, at, turn, round_r)`. Now it is an outline in millimetres.
2. **Make**: one general step gives it depth. It takes any outline and knows no art by name.
3. **Join**: the part adds it, cuts it, or is it. *The mechanism wins*: art is trimmed to keep out
   of working surfaces, never the other way round.

| Art | Make | Join |
|---|---|---|
| flame, moon | `ridge`: rises from its edge at one slope to a ridge | is the part |
| rays | `raised`: flat top, bevelled edge | added to the cap, trimmed clear of the halo and the ball |
| meander | `band_ground`: wrapped round the ball | its ground is cut into the domes, so nothing stands out of the ball |

Steps other figures have: `slab`, `engrave`, `wrap_relief` (raised on a curved face), and
`ball.project` with `carry` (right through a ball). On a curved face there are two ways, and they
differ: *wrap* keeps the drawing's sizes along the face (meander), *project* keeps how it looks from
one side (the naslakh sign). Flame, moon and rays lie flat and need neither.

Checks: `art.check()` holds each drawing to its frame; the design's rules hold what was made
(cells >= 1.2 mm, rays clear flame and moon); the joint's own check runs on the parts with their
art on, so art that blocks a mechanism fails there.

Measured: the flame ridged is as today. The moon ridged, for today's two cones, differs by
0.49 mm^3 of 2564. The rays through `raised`, for today's hulls of the same drops, by 0.07 of 903; through
the existing `slab`, stepped and of any outline, by 6.3, so `raised` is worth having. The meander's
ground, as its tile less its ink, is exactly today's.

### What others do

- **BOSL2** (OpenSCAD) textures: a tile in the unit square, height 0 to 1; size, count, depth and
  inset given where it is used. The same cut as here between drawing and use.
- **UFO fonts**: one file per glyph, outline and anchors, with the scale kept once for the font.
  Hence `anchors`, and the one `ring`.
- **cq_warehouse** (CadQuery): `projectToShape` and `embossToShape` are two operations, the second
  "maintaining original face dimensions where possible": project and wrap, above.
- **PrusaSlicer**: SVG kept as the source, still editable after placing; size and depth are set on
  the object, and it is joined, cut, or used as a modifier.
- **build123d**: `import_svg` gives faces labelled by their SVG id. It also has an importer that
  turns an SVG into code, the way drawing to code could go here.

None of those read have anything like the frame or the digest; they are ours, as here sizes and
rules depend on the drawing.

## What was measured (on e3da103)

Whole figure rebuilt at each height, with rim, lugs and floor keeping their place below the top:

| height | ball's play, mm | lip, mm | joint mechanics |
|---|---|---|---|
| 10.6 | 1.011 | 0.647 | fails: ball goes 1.0 mm out, front and back |
| 10.7 | 0.999 | 0.666 | fails, the same |
| **10.8** | 0.987 | 0.685 | **passes** |
| 11.0 (today) | 0.963 | 0.723 | passes |

Every height prints without supports. The failures are only of the
joint's default `max_play`, 1.0, which this design gives up (below).

The play has a closed form. In the socket's own names, with `H = ball_r + gap` and `z = height/2 - foot` (the mouth's edge
above the middle):

    play = z - sqrt(z^2 - (H^2 - ball_r^2))        infinite if the root is of a negative number

On the solids the ball meets the ring 0.002-0.009 mm later than that, their faces being flat and a touch
counting only from 0.001 mm^3: hence 10.7 fails above, its play 0.999.

Other rules today: rays clear flame and moon by 1.56 mm; wall round the cord hole 1.50; dome over
the pin 3.00; bridges 16.5 and 8.05 mm wide; hangs 0.79 deg off upright; meander's narrowest cell
1.28 mm. At 8 periods that cell is 0.97, under the 1.2 limit, and the count must be even, so 6 is
the most there can be.

## Approaches

- **A. Socket only.** Work out the height in a small design; leave the other constants. Least work,
  but the magic numbers stay.
- **B. Whole figure, every size by formula (recommended).** Geometry becomes functions of explicit
  numbers; `design.py` holds the numbers and rules. Same pattern as the naslakh ball, but that nothing is
  searched: there the widths come from slicing a projected drawing, here the rule for the height can be turned round. The
  engine gains two properties and the inverse of one, two small additions to `ulzy3d.design`, the `Art` record, and two steps, `ridge` and `raised`.
- **C. Solve several variables at once** (height, gap, wall, pin). Needs a new solver and weights
  between goals. Every number here is a look, a limit or a formula, so there is nothing for it to find.

## Files

| File | Holds |
|---|---|
| `src/ulzy3d/joints/bayonet.py` | + properties `play` and `hold`, by the formulas here |
| `src/ulzy3d/design/` | + `calc(fn, *exprs)`, for what is no plain sum; `Design(sections=...)`, which `explain` prints by |
| `src/ulzy3d/relief.py` | + `ridge`, `raised`, `edge_points`, `to_edge` |
| `figures/soyombo_ball/art.py` | all the art this figure uses, listed |
| `src/ulzy3d/art.py` | `Art`: drawing, frame, anchors, `place`, `check`, `digest` |
| `src/ulzy3d/emblem.py`, `ornaments.py` | + `FLAME`, `MOON`; `MEANDER` |
| `src/ulzy3d/drawings/`, `figures/soyombo_ball/drawings/` | the SVG files |
| `figures/soyombo_ball/parts.py` | `Sun`, `Ring`, moon, flame; no tuned numbers of its own |
| `figures/soyombo_ball/connectors.py` | `Bridges` |
| `figures/soyombo_ball/figure.py` | `BallSoyombo`: parts and connectors into printed pieces |
| `figures/soyombo_ball/design.py` | variables, rules, objective, `_build` |
| `figures/soyombo_ball/solved.lock` | written by `make solve` |
| `figures/soyombo_ball/model.py` | docstring and `PIECE = DESIGN.lock().piece()` |

## Variables

**A name says its unit.** Lengths end in `_mm`, angles in `_deg`, forces in `_n`, stress in `_mpa`. A name with no such
ending is a plain number, and says of what: `meander_repeats`, `moon_size`.

Ten are yours. Five are settled: picked, not worked out, and any of a range would do. Two are assumed. The rest follow. `make solve`
checks every rule, writes the lock and prints the first four groups, so nothing picked or assumed is out of sight; the fifth only when asked (`explain(all=True)`). It also prints the room of your ten: how far each
could go before a quick rule stops it (`Solution.room`).

### 1. Yours

**Size and looks**

| Variable | Value | Meaning |
|---|---|---|
| `sun_radius_mm` | 15 | the ball; everything else is sized from it |
| `moon_size` | 1 | times as drawn against the ring; from 7/8 up, as a smaller one closes round it |
| `flame_size` | 1 | times as drawn against the ring |
| `ring_wall_mm` | 4.0 | how thick the ring looks from the front, sun to outside |
| `meander_repeats` | 6 | times the meander runs round the sun: fewer, larger relief; even |
| `relief_edge_height_mm` | 3.8 | height of moon and flame at their outline |
| `relief_slope` | 0.75 | mm they rise for each mm in from there, to the ridge; 0 is flat |
| `halo_depth_mm` | 0.5 | the round groove on the ring's front |

**Feel**

| Variable | Value | Meaning |
|---|---|---|
| `sun_gap_mm` | 0.3 | space all round the sun: raise it if a printed sun sticks. At least `min_gap + layer / 2` |
| `fall_out_margin_mm` | 0.5 | safety: the sun must still be held if the space round it comes out this much wider than drawn, by a poor print or by wear. More also lets it shift less in and out, and needs a higher ring |

### 2. The ring's height

| Variable | Value | From | Meaning |
|---|---|---|---|
| `ring_height_mm` | 10.6 | 10.53, by the formula below, up to a whole layer | front to back: the least at which the sun cannot fall out, `fall_out_margin_mm` and all |
| `sun_in_out_play_mm` | 1.01 | `play`, above | shown, not set: press the sun, and it shifts this far in or out |

### 3. Settled

Picked, and said so. No rule gives these: a range works, and they sit inside it. A formula would only dress
them up. Nobody need touch them.

| Variable | Value | Tried | Meaning |
|---|---|---|---|
| `meander_depth_in_cells` | 0.5 | | groove's depth over its width |
| `meander_wall_deg` | 50 | 45 fails by 0.11 deg, 46 to 50 pass | the grooves' sides, from flat: steep enough to print |
| `pin_radius_in_suns` | 0.2 | 0.1 turns in its hole; 0.2 to 0.35 pass | six-sided, to its corners |
| `pin_length_in_suns` | 1 | 0.6 to 1.3 pass | half in either dome |
| `edge_bevel_mm` | 0.4 | | the ring's front outer edge, and the cord hole's |

### 4. Assumed

| Variable | Value | Meaning |
|---|---|---|
| `hand_force_n` | 25 | a careless pull on the tip of moon or flame |
| `safe_stress_mpa` | 25 | what PLA is trusted with, about half of what breaks it |

Only the bridges' widths rest on these, and only on the one over the other: twice the force is half the
stress. 25 N is not far from as much as makes sense: bent front to back, the moon itself meets 25 MPa
at 34 N, the flame's tongue at 45. Bridges for other pulls, 3.8 thick:

| Pull | moon's width | flame's width |
|---|---|---|
| 10 N | 6.2 | 6.7 |
| 15 N | 8.6 | 9.5 |
| **25 N** | 13.3 | 15.2 |

To replace both by one measured number: pull a printed flame's tip with a luggage scale till the bridge gives.

### 5. Worked out

| Variable | Value | From | Meaning |
|---|---|---|---|
| **Sun** | | | |
| `meander_depth_mm` | 0.65 | `meander_depth_in_cells * 2 * pi * sun_radius / (meander_repeats * the drawing's columns)` | |
| **Ring and lock** | | | |
| `ring_radius_mm` | 19.3 | `sun_radius + sun_gap + ring_wall` | outside |
| `tooth_reach_mm` | 0.95 | `turn_fit + 2 * bead` | how far the lock's teeth stand out: two beads of them under the ledge, as one alone holds to nothing beside it |
| `lock_walls_mm` | 1.45 | half of `ring_wall - tooth_reach - turn_fit` | the cap's sleeve, and the hoop behind the teeth |
| `tooth_height_mm` | 1.4 | `2 * load_z_wall + lift` | a tooth at its edge |
| `front_and_floor_mm` | 2.8 | balance, below | cap's front, hoop's floor |
| `ledge_height_mm` | 3.6 | what is left of `ring_height` | over the teeth |
| `halo_radius_mm` | 17.6 | `halo`, as drawn with the rays | the groove's |
| **Pin** | | | |
| `pin_hole_radius_mm` | 3.0 | `pin_radius_in_suns * sun_radius` | |
| `pin_length_mm` | 15 | `pin_length_in_suns * sun_radius` | |
| `pin_end_space_mm` | 0.3 | `min_gap + layer / 2` | spare depth at either end |
| **Moon and flame** | | | |
| `ring_distance_mm` | 3.217 | as drawn, a sixth of the ring's radius | ring to moon, ring to flame; the same at any `moon_size`, `flame_size` |
| `tip_rounding_mm` | 0.6 | `min_xy_wall / 2` | their sharp points end in a curve of this radius: as thin as prints well, and not prickly |
| `moon_scale`, `flame_scale` | | `ring_radius`, the drawn `ring`, sizes above | mm per unit of the drawing |
| `moon_y_mm`, `flame_y_mm` | | `cradle`, `foot` stay where they are drawn | places |
| **Bridges** | | | |
| `bridge_thickness_mm` | 3.8 | `relief_edge_height` | flush with the edges it joins |
| `moon_bridge_width_mm` | 13.3 | least that holds, below | |
| `flame_bridge_width_mm` | 15.2 | least that holds, below | |

Formulas here leave the endings out. A variable is listed after those it is worked
out from, as the engine demands; the limits come before them all.

Limits (`PrintLimits`): `layer`, `bead`, `min_gap`, `min_xy_wall`, `load_z_wall`, `max_slope_deg`,
`elephant_foot`, as they are, and three new ones, so that no figure has to choose them again. Every limit is written into every lock, so
adding them means solving the naslakh ball again; its answer does not change:

| New limit | Value | Meaning | Rests on |
|---|---|---|---|
| `cord_hole` | 3.0 mm across | hole to hang a figure by, for a cord up to 2 mm or a small split ring; its edges bevelled | today's ball; the spinner has 2.5 |
| `push_fit` | 0.06 mm | pin to hole, pressed in by hand | today's pin |
| `turn_fit` | 0.15 mm | between parts turned by hand | today's lock |

No general standard for a cord hole was found, so `cord_hole` is this project's own. Cord of 4 mm
(paracord) does not fit the flame: its tongue has room for 3.6 mm at most.

**The gap round the sun** is yours, since a print may ask for another: stuck, raise it; loose, lower it.
That is the case this design exists for, so it must be one number in this figure, not a shared limit
or a formula to edit. The formula is its floor: `min_gap`, 0.2, is the least between smooth walls, and
a ball's are steps, off by up to half a layer, hence 0.3. One print stuck at 0.2. Change the gap alone
and the rest follows (whole figure built each time, every joint, print and fit check passing):

| `sun_gap_mm` | ring height | play left | front and floor | ledge | ring radius |
|---|---|---|---|---|---|
| **0.30** | **10.6** | 1.01 | 2.8 | 3.6 | 19.30 |
| 0.35 | 11.0 | 1.15 | 2.8 | 4.0 | 19.35 |
| 0.40 | 11.2 | 1.31 | 3.0 | 3.8 | 19.40 |
| 0.45 | 11.6 | 1.43 | 3.0 | 4.2 | 19.45 |

About 0.3 mm of height for each 0.05 of gap. At 0.5 (11.8 high) the print rule refuses the cap by a
hair, a slope of 45.01 deg.

**The bridges** are the least that holds the parts on, whichever way they are pulled. `hand_force_n`
may act on any point of the part's outline, in any direction, and at either end of a bridge (width w,
thickness t) it gives three stresses. With x across the bridge and y along it, from that end to the point:

| Pull | What it does | Stress |
|---|---|---|
| front to back, Fz | bends it through its **thickness**, the weak way | `6 * Fz * y / (w * t^2)` |
| in the figure's plane, Fx, Fy | bends it through its width; Fy also stretches it | `6 * (Fy * x - Fx * y) / (t * w^2) + Fy / (w * t)` |
| front to back, off the middle line | twists it, as on a horn of the moon | `Fz * x / (k * w * t^2)`, k = 1 / (3 + 1.8 t / w) |

(For w >= t; otherwise the two change places in the last.) Together, `sqrt(bending^2 + 3 * twist^2)`,
the bendings added, must stay within `safe_stress_mpa` at the worst point and direction. An earlier draft asked
only the second, which is the strong way: its 7.2 and 8.2 mm would have met 78 MPa, and held 8 N, not 25.

Thickness counts twice, width once, so the bridge is as thick as it can be without standing out: flush
with the edges it joins.

| | moon's | holds | flame's | holds |
|---|---|---|---|---|
| today | 16 x 3.0 | 20 N | 8 x 3.0 | **8 N** |
| least for 25 N, 3.0 thick | 20.1 | 25 N | 23.8, wider than the flame | - |
| **least for 25 N, 3.8 thick** | **13.3** | 25 N | **15.2** | 25 N |

This is beam theory on a short, thick bridge, and takes PLA as alike in all directions; twist also pulls
at the bond between layers, which is weaker. Force and stress are assumed. The test print is to be
bent by hand, the flame's tip first.

Checked at other sizes, all of section 5 following by itself: suns of 12 mm (4 repeats), 15 (4 and 6)
and 18 (6) pass every joint, print and fit check. At 12 the flame has only 0.97 mm round the
cord hole, and 29.6 MPa there, and two rules say so: a smaller figure needs a larger `flame_size`.

### How the lock is worked out

Its sizes share out a height and a wall that are already fixed, so that no layer is weaker than it
need be.

Three layers carry the pull on the cap: its front, the hoop's ledge over the teeth, and the hoop's
floor. With `loss = lift + tooth_reach - turn_fit`, what the teeth's slant takes off the ledge:

    front = floor = (ring_height - tooth_height - loss) / 3, to the nearest layer
    ledge_height  = ring_height - tooth_height - 2 * front

| | front | ledge over the teeth | floor | sleeve | hoop behind |
|---|---|---|---|---|---|
| today's sizes, at 10.8 | 2.8 | **1.75** | 3.8 | 1.5 | 1.35 |
| balanced, at 10.6 | 2.8 | 2.6 | 2.8 | 1.45 | 1.45 |

Measured: balanced, the figure passes every joint and print check at 10.6, 10.8, 11.0, 11.2 and 12.4, ring
radius unchanged. It evens out thickness; it does not predict at what pull the lock breaks, for
which there is no print to go by. With teeth of two beads, suns of 12, 15 and 18 mm pass the same checks.

The lift, the teeth's number and angles, the turn and the click stay `BayonetSocket`'s defaults,
held by its invariants. They are recorded in the lock through `repr(BayonetSocket())`, with each
art's digest and the segments.

## Rules

A rule is there only if a setting (Yours, Settled, Assumed) or a redrawing can break it, and the tests break each one that
way. What holds because a formula made it so is no rule. Two such were: the stress in a bridge as wide as that stress
asks, and a sun held by a ring as high as holding it asks. Each is now an `assert` in `_build`, against slips, and
its formula is tested against solids, where it lives:

- `height_to_hold`: a ball pushed out of the solid ring, at six mixes of ball, gap and margin, is held with the gap 0.01 mm short
  of the margin and falls out 0.01 mm past it.
- `least_width`: the rule "moon and flame hold" measures what was built, not what was meant. It cuts the finished body
  every 0.4 mm from the ring out, the flame to its tip, the moon to the middle of its crescent, and takes area, stiffness
  and centre from each section.

Measured so, the worst place at today's settings is the flame's bridge at the ring, 25.0 MPa, and the moon's bridge, 24.5:
as the formula meant. Elsewhere it sees what the formula cannot:

| Setting | Worst | Where |
|---|---|---|
| `relief_edge_height_mm` 3.0 | 29.3 MPa | flame, at the cord hole, 25 mm out |
| `relief_edge_height_mm` 2.5 | 39.5 | the same; its bridge, 34 mm, is wider than the flame too |
| `sun_radius_mm` 12 | 29.6 | the same |

| Basis | Rule | Tier |
|---|---|---|
| design | hangs upright: tilt < 1.5 deg | mesh |
| physical | socket invariants | section |
| physical | meander cells, narrowest, >= `min_xy_wall` | section |
| physical | dome over the pin >= `min_xy_wall` | section |
| physical | wall round the cord hole >= `min_xy_wall` | section |
| physical | moon and flame hold: worst stress of `hand_force_n`, any point, any direction, cut by cut through the finished body, <= 1.02 x `safe_stress_mpa` | mesh |
| function | art fits its frame (`Art.check`, each) | section |
| design | halo on the cap's front: halo radius + depth < ring radius - `edge_bevel_mm` (18.1 < 18.9) | algebra |
| function | bridges join: each touches the hoop and its own part; the body is one piece | mesh |
| physical | prints without supports (`check_piece`) | mesh |
| evidence | `sun_gap_mm` >= `min_gap + layer / 2` (to 1e-6), yours against the printer's: a printed sun stuck at 0.2 | algebra |
| function | moon and flame stand `ring_distance_mm` clear of the ring (a `moon_size` under 7/8 closes round it) | mesh |
| function | meander periods even, as the domes meet in mid bar | algebra |
| function | pin is a push fit | mesh |
| function | rays clear flame and moon, all the way the cap turns, by >= the joint's lift | mesh |
| function | closed parts do not overlap | mesh |
| function | socket works (`check_mechanics`, its `max_play` 0.05 over `sun_in_out_play_mm`): the solids stop the sun where the formula says | mesh |

"Section" here means quick: it needs the socket or an outline, not the built parts. The height is a formula, so the
slow ones run once (about 12 s), not once for every height tried.

## The ring's height, and its safety

The ring is as low as safety allows: the sun must still be held with the gap `fall_out_margin_mm`, 0.5, wider
than drawn. How much wider it may get is

    hold = sqrt(ball_r^2 + z^2) - ball_r - gap        z as above

and turned round, that gives the height, with no search:

    height_to_hold = 2 * (sqrt((ball_r + gap + margin)^2 - ball_r^2) + foot)

10.53, so 10.6 by whole layers. With no margin it would be 6.63: a ball just held as drawn, and lost with the
first print that comes out a little wide, or a little wear. Checked on the solids at 10.8, where `hold` is
0.54: the ball stays in with the gap at 0.80 and falls out at 0.84 (drawn 0.30). A margin of 0.55 gives
11.0, 0.6 gives 11.2.

**Why play does not set it.** An earlier draft also asked for play of at most 1.0 mm, and that rule decided. It was the
weakest number here: the joint's old default `max_play`, with no print or reason behind it. Today's 11 mm was
picked to meet it too. 10.6 missed it by 0.011 mm, and paid a layer. And play hangs on the gap so steeply that the rule asked
12.4 at a gap of 0.35 and 13.8 at 0.40, where safety asks 11.0 and 11.2. So play is shown, not set; if
a print feels loose, raise the margin, which lowers the play as well.

The margin's 0.5 is a judgement too, not a measurement, but it says what it is for, and the height follows it
gently: 0.05 more is about 0.3 mm of ring.

The mechanics' check then tries the solids with `max_play` 0.05 over the play worked out: contact shows there up to
0.009 mm late, as faces are flat. It shows that the real parts stop the sun where the formula says.

A formula does not step round other rules. If one fails at the height it gives, `make solve` stops
and names that rule; it does not go on to a higher ring unasked.

The plan does the refactor at today's 11 first, shapes unchanged, and puts the formulas in with a last task of its
own, together with the balanced lock. Neither has been printed.

## Safety net

Volume and area of every part, recorded at 11 before anything moves, must hold to 1e-5 through the
refactor:

| part | volume | area |
|---|---|---|
| body | 7443.282974 | 5962.053571 |
| cap | 2635.828989 | 3208.453634 |
| sun1, sun2 | 6727.283125 | 2432.992118 |
| pin | 355.036467 | 315.896825 |

Two exceptions, each re-recorded in a commit of its own: the body when the moon goes over to
`ridge` (about 0.4 mm^3), then both body and cap when the art is read from SVG, its arcs finer
(the cap by about 3 mm^3).

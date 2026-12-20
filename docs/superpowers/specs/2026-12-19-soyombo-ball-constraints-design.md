# Soyombo ball as constraints: design

Status: approved. Built so far: the design, and ring height and lock worked out. Bridges wait for
the pull (Assumed); meander and pin come after them.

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
- New drawings: flame, moon, rays and meander keep their shapes. **The look does change in one place, the bridges**: thicker, flush
  with the edges they join, and the flame's up to twice as wide. How much is decided before they are built (Assumed).
- Moving the dome's meander or the piece into the engine. No second figure needs them.
- How the drawings are stored: as SVG files, in a spec of its own, `2026-12-19-drawings-design.md`. It was built on top of this one's
  ring height and lock, before the print; where it changed a name or a rule, the tables below have it as it is now.
- The other figures.

## Model: parts, connectors, drawings

Three kinds of thing, kept apart in the code as here.

**Parts**: the emblem's four, each with the pieces it is made of.

| Part | Pieces | Made by |
|---|---|---|
| **sun** | 3: `dome`, `dome`, `pin` | ball less the meander's ground; the pin lines the domes up |
| **ring** | 2: `hoop`, `cap` | `BayonetSocket`; the cap carries rays and halo |
| **moon** | 1 | its drawing, ridged: today's two cones |
| **flame** | 1 | its drawing, ridged as today, less the cord hole |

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

**Drawings**: flame, moon, rays, halo's circle and meander. The design treats them as given: it sets the size they are
used at, and asks nothing of how they are made. They come in one record, so that one can be swapped, in a
test or for good:

| `Drawings` | Gives, for a ring of radius `ring_r` | Today |
|---|---|---|
| `flame(ring_r, size)` | outline, mm, where it stands | `emblem.flame_section`, 112 of its units = ring radius |
| `cord(ring_r, size)` | where the cord hole is | (3.5, 60) in the flame's units |
| `moon(ring_r, size)` | its outline | `drawings/moon.svg` |
| `gaps(ring_r)` | ring to moon, ring to flame | as drawn in both, a sixth of the ring |
| `rays(ring_r)` | their outlines | `drawings/rays.svg` |
| `halo_r(ring_r)` | radius of the groove | 17.6 for a ring of 19.3 |
| `band` | the meander's ground and height, for a repeat 1 long | `drawings/meander.svg` |

So the proportions that belong to the drawing (moon 4/3 of the ring and a sixth of it away, the halo's place, the rays'
lengths) stay there and are no variables. `size` scales flame and moon about their point nearest the
ring, which so stays a sixth of its radius away. Checked: at size 1, flame, moon and cord hole are exactly today's.

Ball, socket, pin, bridges and cord hole's size are mechanism, set by rules.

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
  engine gains two properties and the inverse of one, and a few small additions to `ulzy3d.design`.
- **C. Solve several variables at once** (height, gap, wall, pin). Needs a new solver and weights
  between goals. Every number here is a look, a limit or a formula, so there is nothing for it to find.

## Files

| File | Holds |
|---|---|
| `src/ulzy3d/joints/bayonet.py` | + properties `play` and `hold`, by the formulas here |
| `src/ulzy3d/design/` | + `calc(fn, *exprs)`, for what is no plain sum; `Design(sections=...)`, which `explain` prints by; `Design.refused`; `choice(step=...)`, for its room; a lock's derived values compared to 1e-5 |
| `figures/soyombo_ball/drawings.py` | `Drawings`, and `DRAWINGS`: today's drawing code behind it |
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
could go before a quick rule stops it (`Solution.room`), `meander_repeats` by twos.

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
| `sun_gap_mm` | 0.3 | space all round the sun: raise it if a printed sun sticks, lower it if loose. More than 0.2, where one stuck |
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
| `meander_depth_in_bands` | 0.1 | | groove's depth over the band's height: half a groove's width |
| `meander_wall_deg` | 50 | 44 fails, 45 to 50 pass | the grooves' sides, from flat: steep enough to print |
| `pin_radius_in_suns` | 0.2 | 0.1 turns in its hole; 0.2 to 0.35 pass | six-sided, to its corners |
| `pin_length_in_suns` | 1 | 0.6 to 1.3 pass | half in either dome |
| `edge_bevel_mm` | 0.4 | | the ring's front outer edge, and the cord hole's |

### 4. Assumed

| Variable | Value | Meaning |
|---|---|---|
| `hand_force_n` | 25 | a careless pull on the tip of moon or flame |
| `safe_stress_mpa` | 25 | what PLA is trusted with, about half of what breaks it |

Only the bridges' widths rest on these, and only on the one over the other: twice the force is half the
stress. Neither is measured, and they decide how the figure looks:

| Pull | moon's width, 3.8 thick | flame's | moon's, 3.0 thick as today | flame's |
|---|---|---|---|---|
| 10 N | 6.2 | 6.7 | 8.8 | 9.8 |
| 15 N | 8.6 | 9.5 | 12.6 | 14.5 |
| **25 N** | 13.3 | 15.2 | 20.1 | 23.8, wider than the flame |

At 25 N the flame stands on a neck nearly three quarters of its own width, and at the back it merges with the ring. At 10 N
it looks much as today. The flame is then a little stronger than today, 10 N for 8, but the moon half as strong, 10 N for 20.

**So pull first, then decide**, before the new bridges are built. On a printed body of today's, its flame
bridge 8 x 3.0, a luggage scale pulls the flame square to its face until the bridge gives. **Hold it by the ring, not the moon:** held by the moon, the hoop is
loaded as much as the bridge, and may go first (both about 53 MPa for 25 N at the tip; by the ring, 53 in the bridge, 36 in the hoop).

| Hook at | Stress in the bridge | 25 MPa, trusted | 50 MPa, breaks, if the model is right |
|---|---|---|---|
| the tip, 37 mm from the ring | 3.1 MPa per N | 8 N | **16 N** |
| the cord hole, 24 mm | 2.0 MPa per N | 12 N | **25 N** |

Half of the stress it broke at becomes `safe_stress_mpa`. That is the one the scale can measure. `hand_force_n` is
a decision, how much a careless hand may pull, to be made with the widths above and that result at hand. The upper end of
sense is lower than the moon's own 34 N: the hoop meets 25 MPa at about 17 N held by the ring, 9 N held by the moon (Rules).

### 5. Worked out

| Variable | Value | From | Meaning |
|---|---|---|---|
| **Sun** | | | |
| `meander_depth_mm` | 0.65 | `meander_depth_in_bands * the band's height * 2 * pi * sun_radius / meander_repeats`, the height for a repeat 1 long | |
| **Ring and lock** | | | |
| `ring_radius_mm` | 19.3 | `sun_radius + sun_gap + ring_wall` | outside |
| `tooth_reach_mm` | 0.95 | `turn_fit + 2 * bead` | how far the lock's teeth stand out: two beads of them under the ledge, as one alone holds to nothing beside it |
| `lock_walls_mm` | 1.45 | half of `ring_wall - tooth_reach - turn_fit` | the cap's sleeve, and the hoop behind the teeth |
| `tooth_height_mm` | 1.4 | `2 * load_z_wall + lift` | a tooth at its edge |
| `front_and_floor_mm` | 2.8 | equal shares, below | cap's front, hoop's floor |
| `ledge_height_mm` | 3.6 | what is left of `ring_height` | over the teeth |
| `halo_radius_mm` | 17.6 | `halo_r`, as drawn | the groove's |
| **Pin** | | | |
| `pin_hole_radius_mm` | 3.0 | `pin_radius_in_suns * sun_radius` | |
| `pin_length_mm` | 15 | `pin_length_in_suns * sun_radius` | |
| `pin_end_space_mm` | 0.3 | `min_gap + layer / 2` | spare depth at either end |
| **Moon and flame** | | | |
| `moon_distance_mm` | 3.217 | as drawn, a sixth of the ring's radius | ring to moon; the same at any `moon_size` |
| `flame_distance_mm` | 3.217 | as drawn, the same | ring to flame; the same at any `flame_size` |
| `tip_rounding_mm` | 0.6 | `min_xy_wall / 2` | their sharp points end in a curve of this radius: as thin as prints well, and not prickly |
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
or a formula to edit. 0.3 is the value to start from: it rolled, and it is `min_gap`, 0.2, the least between smooth walls, and half a
layer, as a ball's walls are steps. It is no floor. All that prints have shown is that 0.2 stuck, so the rule is
more than 0.2; whether 0.25 rolls, nobody has tried. Change the gap alone
and the rest follows (whole figure built each time, every joint, print and fit check passing):

| `sun_gap_mm` | ring height | play left | front and floor | ledge | ring radius |
|---|---|---|---|---|---|
| 0.25 | 10.4 | 0.84 | 2.6 | 3.8 | 19.25 |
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
at the bond between layers, which is weaker. Force and stress are assumed until the pull (Assumed).

Checked at other sizes, all of section 5 following by itself: suns of 12 mm (4 repeats), 15 (4 and 6)
and 18 (6) pass every joint, print and fit check. At 12 the flame has only 0.97 mm round the
cord hole, and 29.6 MPa there, and two rules say so: a smaller figure needs a larger `flame_size`.

### How the lock is worked out

Its sizes share out a height and a wall that are already fixed, **in equal thicknesses, by choice**. That is a plain way to
share, not a proof of strength: the layers do not carry the same load.

Along the height there are three: the cap's front, the hoop's ledge over the teeth, and the hoop's floor. With `loss = lift + tooth_reach - turn_fit`, what the teeth's slant takes off the ledge:

    front = floor = (ring_height - tooth_height - loss) / 3, to the nearest layer
    ledge_height  = ring_height - tooth_height - 2 * front

| | front | ledge over the teeth | floor | sleeve | hoop behind |
|---|---|---|---|---|---|
| today's sizes, at 10.8 | 2.8 | **1.75** | 3.8 | 1.5 | 1.35 |
| equal, at 10.6 | 2.8 | 2.6 | 2.8 | 1.45 | 1.45 |

What each carries:

- **Front and ledge: a pull on the cap.** It goes from the front down the sleeve, through the teeth, into the ledge and the hoop's wall. It
  never reaches the floor.
- **Floor: a pull on flame or moon.** The bridges join the hoop at its height, and the hoop's back takes their bending.
- The sun pushed at the back is next to nothing for it: about 1 MPa for 25 N.

So the floor's 4.0 to 2.8 is paid for by flame and moon, not by the lock. Worst stress for 25 N on the flame's tip, front to back, the
bridges as for 25 N, over the worst 8 mm³ (solid model, cubes of 0.5 to 0.6 mm; the body alone, without the stiffening cap):

| Held by | Floor 2.8: in the floor | in the wall over it | Floor 4.0: in the floor | in the wall over it |
|---|---|---|---|---|
| the ring's far half | 33 MPa | 36 | 28 | 32 |
| the moon | **68** | 57 | 58 | 44 |

The thinner floor costs about a sixth. 4.0 at the same height would leave front and ledge about 2.1 each for 2.8 and 2.6, so
equal it stays. But either way **the hoop, not the bridge, is then the weakest place**, see Rules.

Measured: with equal layers, the figure passes every joint and print check at 10.6, 10.8, 11.0, 11.2 and 12.4, ring
radius unchanged. At what pull the lock breaks is not predicted: there is no print to go by. With teeth of two beads, suns of 12, 15 and 18 mm pass the same checks.

The lift, the teeth's number and angles, the turn and the click stay `BayonetSocket`'s defaults,
held by its invariants. They are recorded in the lock through `repr(BayonetSocket())`, with a hash of each
drawing's outline, at two sizes of ring, and the segments: redraw anything, and the lock is refused until solved again. Another
machine's rounding is no redrawing: derived values are compared to 1e-5 of themselves, outlines to 1e-4 mm.

## Rules

A rule is there only if a setting (Yours, Settled, Assumed) or a redrawing can break it, and the tests break each one that
way. What holds because a formula made it so is no rule. Two such were: the stress in a bridge as wide as that stress
asks, and a sun held by a ring as high as holding it asks. Neither is an `assert` in
`_build` either: `make solve` tries every number down to 0 to show its room, and there an error would end it. Their
formulas are tested against solids instead, where they live:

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

**It does not see the hoop.** It starts at the ring and goes out, and in the hoop the stress is higher (the table in "How the lock is worked
out"): held by the ring, 25 MPa is met at about 17 N on the flame's tip; held by the moon, at about 9 N. So "holds 25 N" is said of
bridges, flame and moon, not of the body. That counts for choosing `hand_force_n`: bridges for much more than the hoop bears cost looks and
add little. No rule on the hoop for now: a section does not give its stress, and the solid model takes minutes.

| Basis | Rule | Tier |
|---|---|---|
| design | hangs upright: tilt < 1.5 deg | mesh |
| physical | socket invariants | section |
| physical | meander lines: lines and grooves, where narrowest, >= `min_xy_wall` | section |
| function | drawings keep what they must (`Drawing.check`) | algebra |
| physical | dome over the pin >= `min_xy_wall` | section |
| physical | wall round the cord hole >= `min_xy_wall` | section |
| design | bridges narrower than their parts (flame 21.4 mm, moon 51.5) | section |
| physical | moon and flame hold, from the ring out: worst stress of `hand_force_n`, any point, any direction, cut by cut through the finished body, <= 1.02 x `safe_stress_mpa` | mesh |
| design | halo on the cap's front: halo radius + depth < ring radius - `edge_bevel_mm` (18.1 < 18.9) | algebra |
| function | bridges join: each touches the hoop and its own part; the body is one piece | mesh |
| physical | prints without supports (`check_piece`) | mesh |
| evidence | `sun_gap_mm` > 0.2: a printed sun stuck there | algebra |
| function | moon and flame stand `moon_distance_mm` and `flame_distance_mm` clear of the ring (a `moon_size` under 7/8 closes round it) | mesh |
| function | meander periods even, as the domes meet in mid bar | algebra |
| function | pin is a push fit | mesh |
| function | rays clear flame and moon, all the way the cap turns, by >= the joint's lift | mesh |
| function | closed parts do not overlap | mesh |
| function | socket works (`check_mechanics`, its `max_play` 0.05 over `sun_in_out_play_mm`): the solids stop the sun where the formula says | mesh |

"Section" here means quick: it needs the socket or an outline, not the built parts. The height is a formula, so the
slow ones run once (about 12 s), not once for every height tried.

**A bad setting gets a named refusal, never an error.** Tried on the engine as it is: an error while building, of any kind, escapes
`feasible`, and any but `ValueError` and `ArithmeticError` ends `room`, so `make solve`, too. So:

- formulas have an answer everywhere: `least_width` is infinite where no width will do, as at thickness 0, and then the quick rule
  "bridges narrower than their parts" names the trouble. It also gives `relief_edge_height_mm` its lower end in the room;
- rules are asked tier by tier, and a tier that fails ends it: nothing is built from numbers already refused;
- what still cannot be built is reported as `cannot be built: ...`, as `room` does already.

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

The refactor comes first, at today's 11, shapes unchanged; the new sizes go in after that, in three
commits: height and lock, bridges, meander and pin. None has been printed; one test print covers all three, as they fail in
different places.

## Safety net

Volume and area of every part, recorded at 11 before anything moves, must hold to 1e-5 through the
refactor:

| part | volume | area |
|---|---|---|
| body | 7443.282974 | 5962.053571 |
| cap | 2635.828989 | 3208.453634 |
| sun1, sun2 | 6727.283125 | 2432.992118 |
| pin | 355.036467 | 315.896825 |

Then three commits change sizes on purpose, each recording only its own parts again, the rest still holding: height and lock,
body and cap; bridges, body; meander and pin, sun and pin.

## What comes after

Flame, moon, rays and meander are SVG files already (`2026-12-19-drawings-design.md`). Their shapes are the same to 0.2 % of any part's volume,
so what the test print shows is still owed to the sizes set here.

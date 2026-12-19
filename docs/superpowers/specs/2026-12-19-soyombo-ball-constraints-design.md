# Soyombo ball as constraints: design

Status: proposed, not yet approved. Open decision: "The one thing to decide", below.

## Intent

Restate `soyombo_ball` as `naslakh_ball_twist` already is: variables that say where their value
comes from, rules that say what they rest on, and one number solved instead of tuned. Today it is
about 40 module constants, some tied to each other only by comments.

The telling case is the ring. Its gap went 0.2 → 0.3 mm because a printed sun stuck; then `height`,
`rim`, `lug_top` and `floor` were each raised by hand until the ball was held again. With
constraints that is one change (`gap`), and the solver finds the rest.

## Goals

- `design.py`, `solved.lock` and a `model.py` that only builds from the lock.
- Every number has a source and a reason; every rule has a basis and fails when spoiled.
- Ring height is solved: the least that holds the ball.

## Non-goals

- A solver for several variables. Nothing here needs one (below).
- New looks: flame, moon, rays and meander keep their shapes.
- Moving the dome's meander or the piece into the engine. No second figure needs them.
- Projecting the flame. A projection (`ball.project`) is for art on a curved face, as the naslakh
  sign on its ball. Here flame and moon lie flat: they are placed and ridged, not projected.
- The other Soyombo figures.

## Model: four main parts

The figure is the emblem's own four parts. Each is *art* (a flat outline, drawn once, in units of
its own), or a mechanism, made solid by a general step:

| Main part | Art, predefined | Step that makes it solid | Printed as |
|---|---|---|---|
| **sun** | meander `ORNAMENT1` | `band_ground`, cut into the ball | 2 domes + pin |
| **ring** | rays | `BayonetSocket` | hoop (in the body) + cap |
| **moon** | two circles, `emblem.moon_circles` | `ridge` | in the body |
| **flame** | `emblem.flame_section` | `ridge` | in the body |

Only the body joins them: hoop + moon + flame + webs. So five things are printed, but four are
designed, and `design.py` lists its choices under those four headings.

The flame's outline is already predefined art, shared by spinner, gear and ball. What is not
shared is the step after it: `ridged_flame` is tied to this flame, and the moon has a second
method of its own (two cones). Both do the same thing, rise from the edge at one slope until the
faces meet. One `ridge(section, edge, slope)` in the engine does both. Measured: the flame comes out
the same; the moon's volume is 2563.98 mm^3 for 2564.37 (0.02%), 0.49 mm^3 differs in all, and its top is
0.0003 mm lower.

## What was measured (on e3da103)

Whole figure rebuilt at each height, with rim, lugs and floor keeping their place below the top:

| height | ball's play, mm | lip, mm | joint mechanics |
|---|---|---|---|
| 10.6 | 1.011 | 0.647 | fails: ball goes 1.0 mm out, front and back |
| 10.7 | 0.999 | 0.666 | fails, the same |
| **10.8** | 0.987 | 0.685 | **passes** |
| 11.0 (today) | 0.963 | 0.723 | passes |

Every height prints without supports. So today's 11 is one layer above the least.

The play has a closed form. With `H = ball_r + gap` and `z = height/2 - foot` (the mouth's edge
above the middle):

    play = z - sqrt(z^2 - (H^2 - ball_r^2))        infinite if the root is of a negative number

It agrees with the mechanics check, which tries whole tenths of a millimetre, hence 10.7.

Other rules today: rays clear flame and moon by 1.56 mm; wall round the cord hole 1.50; dome over
the pin 3.00; webs 16.5 and 8.05 mm wide; hangs 0.79 deg off upright; meander's narrowest cell
1.28 mm. At 8 periods that cell is 0.97, under the 1.2 limit, and the count must be even, so 6 is
the most there can be.

## Approaches

- **A. Socket only.** Solve the height in a small design; leave the other constants. Least work,
  but the magic numbers stay.
- **B. Whole figure, one solved variable (recommended).** Geometry becomes functions of explicit
  numbers; `design.py` holds the numbers and rules. Same pattern as the naslakh ball. The engine
  gains one property and one step, `ridge`.
- **C. Solve several variables at once** (height, gap, wall, pin). Needs a new solver and weights
  between goals. The other numbers are looks, limits or plain sums, so it would buy nothing.

## Files

| File | Holds |
|---|---|
| `src/ulzy3d/joints/bayonet.py` | + property `play`, the formula above |
| `src/ulzy3d/relief.py` | + `ridge`, `edge_points`, `to_edge`: from the ball's `ridged_flame` |
| `figures/soyombo_ball/parts.py` | sun, ring, body, and `BallSoyombo`; no tuned numbers of its own |
| `figures/soyombo_ball/design.py` | variables, rules, objective, `_build` |
| `figures/soyombo_ball/solved.lock` | written by `make solve` |
| `figures/soyombo_ball/model.py` | docstring and `PIECE = DESIGN.lock().piece()` |

## Variables

| Source | Variables |
|---|---|
| **solved** | `height`: minimise over 8-14, step one layer (0.2) |
| **choice** | `ball_r` 15, `play` 1.0, `lug` 1.0, `fit` 0.15, `flange` 2.8, `ledge` 2.8, `lug_z` 1.4, `cap_bevel` 0.4; `tip_r` 0.6; `rays` 12, `ray_long` 5, `ray_short` 2.8, `ray_foot` 2.1, `ray_tip` 0.6; `halo_r` 17.6, `halo_d` 0.5; `band_n` 6, `band_cut` 0.7, `band_wall` 50; `pin_r` 3, `pin_l` 16, `pin_end` 0.3; `edge` 3.8, `slope` 0.75; `hang_r` 1.5, `hang_bevel` 0.4; `web_h` 3, `web_moon` 8, `web_flame` 4 |
| **override** | `gap` 0.3 (of `min_gap` 0.2); `collar` 1.5 and `hoop_wall` 1.35 (of `min_xy_wall` 1.2); `pin_play` 0.06 (of `min_gap` 0.2: a push fit) |
| **limit** | `layer`, `foot` = `elephant_foot` |
| **derived** | `wall` = collar + lug + fit + hoop_wall (4.0); `ring_r` = ball_r + gap + wall (19.3); `rim` = height - flange; `lug_top` = rim - ledge; `floor` = lug_top - lug_z; `pin_deep` = pin_l / 2 + pin_end; `flame_scale` = ring_r / 112; `flame_gap` = ring_r / 6; `flame_y` = ring_r + flame_gap + BULB * flame_scale |

`flange`, `ledge` and `lug_z` are measured down from the top. At height 11 they give today's rim
8.2, lug top 5.4 and floor 4.0; at any height on the layer grid all three stay on it too.

Drawn, so recorded in the lock but not solved: the meander's grid, the hole's place `HANG`
(3.5, 60) in flame units, segments, and `repr(BayonetSocket())`. The last covers the lock's own
shape (lift, lug and slot angles, turn, bite, bumps), which stays the joint's defaults, judged by
its invariants.

## Rules

| Basis | Rule | Tier |
|---|---|---|
| design | hangs upright: tilt < 1.5 deg | mesh |
| physical | socket invariants | section |
| physical | meander cells, narrowest, >= `min_xy_wall` | section |
| physical | dome over the pin >= `min_xy_wall` | section |
| physical | wall round the cord hole >= `min_xy_wall` | section |
| physical | webs >= 5 x `min_xy_wall` | section |
| physical | prints without supports (`check_piece`) | mesh |
| evidence | gap > 0.2: a printed sun stuck there | algebra |
| function | ball play <= `play` | section |
| function | meander periods even, as the domes meet in mid bar | algebra |
| function | pin is a push fit | mesh |
| function | rays clear flame and moon, all the way the cap turns, by >= the joint's lift | mesh |
| function | closed parts do not overlap | mesh |
| function | socket works (`check_mechanics`) | mesh |

"Section" here means quick: it needs the socket or an outline, not the built parts. `ball play`
turns away 8.0-10.6 in milliseconds; the mechanics (about 12 s a try) run only from there up.

## The one thing to decide

**Solve the height (10.8, recommended) or keep 11.** The naslakh ball was decided this way: solved,
with no margin. But 10.8 leaves the play at 0.99 of the 1.0 allowed, and it has not been printed.
Keeping 11 is the same design with `pinned(11.0, ...)`, reporting 10.8 as its headroom. The plan
does the refactor at 11 first, shapes unchanged, and goes to 10.8 in a last task of its own.

## Safety net

Volume and area of every part, recorded at 11 before anything moves, must hold to 1e-5 through the
refactor:

| part | volume | area |
|---|---|---|
| body | 7443.282974 | 5962.053571 |
| cap | 2635.828989 | 3208.453634 |
| sun1, sun2 | 6727.283125 | 2432.992118 |
| pin | 355.036467 | 315.896825 |

One exception: when the moon goes over to `ridge`, the body loses about 0.4 mm^3 (5e-5) and is
re-recorded, in a commit of its own.

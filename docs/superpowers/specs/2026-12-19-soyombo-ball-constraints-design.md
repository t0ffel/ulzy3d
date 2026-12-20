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
| `webs.moon` | hoop, moon | fused: a low bridge |
| `webs.flame` | hoop, flame | fused: a low bridge |
| socket | ring, sun | loose: the ball turns, and cannot leave |

Checked on today's figure: hoop, moon and flame without webs are three bodies, 3.22 mm from hoop to
either; with them, one. Each web touches just the two it joins. The pin (dome to dome) and the
bayonet (hoop to cap) work inside one part, so they belong to it.

**Printed pieces** follow: `body` = hoop + webs + moon + flame; `cap`; `sun1`, `sun2`; `pin`. Seven
pieces designed, five printed.

**Art**: see the next section. Not art: ball, socket, pin, webs, cord hole. They are mechanism,
set by rules.

## Art

### What it is

An art component is a **flat drawing without a size, that can be redrawn without changing any
mechanism**. All three must hold:

1. *Flat*: an outline in the plane. It could be printed on paper.
2. *No millimetres*: it says what its unit is (`1 = ring radius`), never how big, deep, steep or
   how many. Those are the design's choices.
3. *Replaceable*: another drawing in its place moves no part and changes no joint. At worst a rule
   fails, and says which.

With the drawing goes its **frame**, what any redrawing must keep: how many outlines and holes, the
tile if it repeats, named **anchors** (places others rely on, such as the flame's cord hole).

| Art | Unit | Frame | Stored as |
|---|---|---|---|
| `FLAME` | 112 = ring radius | 1 outline, no holes; anchors `bulb` (0, 0), `cord` (3.5, 60) | `flame.svg`, engine |
| `MOON` | 1 = ring radius | 1 outline, no holes | `moon.svg`, engine |
| `MEANDER` | 1 = a cell | tile 12 x 5, joins itself end to end | text grid, `ulzy3d.ornaments` |
| `RAY`, `RAY_SHORT` | 1 = ring radius | 1 outline, no holes, convex | `ray.svg`, `ray_short.svg`, figure |

The halo fails the test: it is a circle and two numbers, with nothing drawn. It is a trim of the
cap. So the rays' widths and lengths are now drawing, not design variables; their count stays one.

### How it is stored

As asset files: one SVG per drawing. Whether a shape was first made by eye or by a rule is how it
came about, not what it is; once unitless, nothing in it is left to compute.

```
src/ulzy3d/drawings/flame.svg, moon.svg          shared by figures
figures/soyombo_ball/drawings/ray.svg, ray_short.svg     this figure's own
```

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-75 -145 150 215">
  <desc>112 = ring radius. As in the Mongolian state emblem.</desc>
  <path id="outline" d="M-62,0 C..."/>
  <circle id="cord" cx="3.5" cy="-60" r="1"/>
</svg>
```

- `id="outline"` is the drawing; every other `id` is a circle, an anchor at its centre. `desc`
  holds the unit and where the drawing comes from (the moon's: two equal circles half a ring
  radius apart).
- The frame stays in code, with the `Art` record: it is what the figure asks of the drawing, so a
  redrawing must not be able to loosen it.
- The loader reads paths of lines, cubics and circular arcs. Inkscape's layers (groups) and its
  notes in its own namespace are read through. Anything else that draws or moves (transforms, text,
  other shapes, images) is refused by name, not skipped: a drawing half read would print.
- Contours are filled even-odd: editors do not keep their direction.
- `Art.digest()` hashes the outline into `solved.lock`. Redraw anything and the lock is refused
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
| meander | `band_ground`: wrapped round the ball | its ground is cut 0.7 mm into the domes, so nothing stands out of the ball |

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
  Hence `anchors` and `unit`.
- **cq_warehouse** (CadQuery): `projectToShape` and `embossToShape` are two operations, the second
  "maintaining original face dimensions where possible": project and wrap, above.
- **PrusaSlicer**: SVG kept as the source, still editable after placing; size and depth are set on
  the object, and it is joined, cut, or used as a modifier.
- **build123d**: `import_svg` gives faces labelled by their SVG id. It also has an importer that
  turns an SVG into code, the way drawing to code could go here.

None of those read have anything like the frame or the digest; they are ours, as here a solver
depends on the drawing.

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
  gains one property, the `Art` record, and two steps, `ridge` and `raised`.
- **C. Solve several variables at once** (height, gap, wall, pin). Needs a new solver and weights
  between goals. The other numbers are looks, limits or plain sums, so it would buy nothing.

## Files

| File | Holds |
|---|---|
| `src/ulzy3d/joints/bayonet.py` | + property `play`, the formula above |
| `src/ulzy3d/relief.py` | + `ridge`, `raised`, `edge_points`, `to_edge` |
| `figures/soyombo_ball/art.py` | all the art this figure uses, listed |
| `src/ulzy3d/art.py` | `Art`: drawing, unit, frame, anchors, `place`, `check`, `digest` |
| `src/ulzy3d/emblem.py`, `ornaments.py` | + `FLAME`, `MOON`; `MEANDER` |
| `src/ulzy3d/drawings/`, `figures/soyombo_ball/drawings/` | the SVG files |
| `figures/soyombo_ball/parts.py` | `Sun`, `Ring`, moon, flame; no tuned numbers of its own |
| `figures/soyombo_ball/connectors.py` | `Webs` |
| `figures/soyombo_ball/figure.py` | `BallSoyombo`: parts and connectors into printed pieces |
| `figures/soyombo_ball/design.py` | variables, rules, objective, `_build` |
| `figures/soyombo_ball/solved.lock` | written by `make solve` |
| `figures/soyombo_ball/model.py` | docstring and `PIECE = DESIGN.lock().piece()` |

## Variables

| Source | Variables |
|---|---|
| **solved** | `height`: minimise over 8-14, step one layer (0.2) |
| **choice** | `ball_r` 15, `play` 1.0, `lug` 1.0, `fit` 0.15, `flange` 2.8, `ledge` 2.8, `lug_z` 1.4, `cap_bevel` 0.4; `tip_r` 0.6; `rays` 12, `halo_r` 17.6, `halo_d` 0.5; `band_n` 6, `band_cut` 0.7, `band_wall` 50; `pin_r` 3, `pin_l` 16, `pin_end` 0.3; `edge` 3.8, `slope` 0.75; `hang_r` 1.5, `hang_bevel` 0.4; `web_h` 3, `web_moon` 8, `web_flame` 4 |
| **override** | `gap` 0.3 (of `min_gap` 0.2); `collar` 1.5 and `hoop_wall` 1.35 (of `min_xy_wall` 1.2); `pin_play` 0.06 (of `min_gap` 0.2: a push fit) |
| **limit** | `layer`, `foot` = `elephant_foot` |
| **derived** | `wall` = collar + lug + fit + hoop_wall (4.0); `ring_r` = ball_r + gap + wall (19.3); `rim` = height - flange; `lug_top` = rim - ledge; `floor` = lug_top - lug_z; `pin_deep` = pin_l / 2 + pin_end; `flame_scale` = ring_r / 112; `flame_gap` = ring_r / 6; `flame_y` = ring_r + flame_gap + BULB * flame_scale |

`flange`, `ledge` and `lug_z` are measured down from the top. At height 11 they give today's rim
8.2, lug top 5.4 and floor 4.0; at any height on the layer grid all three stay on it too.

Drawn, so recorded in the lock but not solved: each art's digest, segments, and
`repr(BayonetSocket())`. The last covers the bayonet's own shape (lift, lug and slot angles, turn, bite, bumps), which stays the joint's defaults, judged by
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
| function | art fits its frame (`Art.check`, each) | section |
| design | halo on the cap's front: `halo_r + halo_d` < `ring_r - cap_bevel` (18.1 < 18.9) | algebra |
| function | webs join: each touches the hoop and its own part; the body is one piece | mesh |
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

Two exceptions, each re-recorded in a commit of its own: the body when the moon goes over to
`ridge` (about 0.4 mm^3), then both body and cap when the art is read from SVG, its arcs finer
(the cap by about 3 mm^3).

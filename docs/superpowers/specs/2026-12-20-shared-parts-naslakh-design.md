# Shared parts in the engine, and the naslakh ball brought level: design

Status: for review. Nothing is built.

## Intent

`soyombo_ball` and `naslakh_ball_twist` are both designs with variables, rules and a lock. The Soyombo
ball came second and got more: its drawings are files, hashed into the lock, and any setting is either
refused by a named rule or fine. Some of that is general, but sits in its folder. The naslakh ball has
older copies, or lacks it, and so accepts numbers it should refuse.

Goal: what two figures need is in the engine once, and the naslakh ball is held as strictly as the
Soyombo ball.

### What is wrong today, measured

Each setting was put through every rule of the naslakh design, the built ball's too.

| Changed | Today | Should be |
|---|---|---|
| the sign redrawn (`SLIT` 0.065 to 0.03) | the old lock is accepted, though "ground widths" then fails | stale lock |
| `band_n` = 12 | accepted; the meander's cells are 0.98 mm | refused, under the 1.2 mm wall |
| `band_n` = 6.5 | accepted, and built as 6 | refused |
| `band_depth` = 2.2 | accepted; cut 0.94 mm deep at most | refused: too little hoop behind it |
| `lip` = 15 | accepted; the notch is past the ball's middle | refused |
| nothing: today's ball | the meander's ground is 0.70 mm deep at the middle but 0.60 low down | 0.70 all over |

The two depth faults have one cause. `band_cut` reaches a fixed 1.2 mm in along the groove's slant,
whatever the depth asked and however steep the slant is to the surface.

## Goals

1. One meander cutter and one check of its widths, for both balls.
2. A lock that goes stale when any drawing in it changes, in both figures.
3. Every setting in the table refused by a rule that names it.
4. The naslakh sign and its meander come from SVG files.
5. `ScrewBall` gone: the ball's steps and the design do all it did.

## Non-goals

- New looks or sizes. The one change of shape is the meander's ground on the naslakh ball, above.
- The twist solved by formula. It depends on strip widths measured on the sections, so the search stays.
- The solver, `Seam`, `Screw` and the charts.
- A split of the naslakh design into `parts.py` and `figure.py`, as the Soyombo ball has. `ulzy3d/ball/` does that job.
- `soyombo_twist`'s band, raised and chamfered rather than cut, and the bracelets' grids. `ORNAMENT1` stays for them.
- The bridges' strength (`bridge_stress`, `least_width`, `worst_stress`). Only tests call it today, on purpose: the Soyombo
  ball's spec holds it back until a printed bridge has been pulled. It stays in the figure till then. Once a rule
  uses it, it goes beside `joints/beam.py`.

**It has failed if** a shape moves that this spec does not say moves, or if the engine gains a module only one
figure's quirks explain.

## Approaches

1. **Engine first, then the naslakh ball, then `ScrewBall`** *(recommended)*. Each step moves code under shapes already recorded,
   so a mistake shows at once, and the naslakh ball changes only once what it needs is there. More commits.
2. **Naslakh ball first, its faults fixed where they are, sharing later.** The rules come soonest, but the band's check and the
   hashes would be written a second time in the naslakh folder, then removed.
3. **One general ball that both figures configure.** Least code on paper. But one is two parts on a screw and the other five in a
   lock; all they share is a sphere and a band. It would be `ScrewBall` again, with more switches.

## What moves to the engine

| From `figures/soyombo_ball/` | To | Also replaces |
|---|---|---|
| `band_ground`, `band_thin`, `_repeated` | `ulzy3d/band.py` | `ball.features.band_cut` |
| `_contours`, `_rounded`, the hashing in `hashes` | `ulzy3d/drawings/`: `fingerprint` | |
| `rounded` | `ulzy3d/relief.py` | the same two offsets in `soyombo_twist` |
| `_prints` | `ulzy3d/design/rules.py`: `prints(limits)` | naslakh's `_overhangs` |
| the `choices` loop and its error in `design()` | `ulzy3d/design/core.py`: `choose` | |
| `part_names`, `parts`, `assembled_parts` | `ulzy3d/piece.py`: `SolidPiece` | the same in `BallFigure`, spinner, gear |
| `_pin`, its hole in `_dome`, `_pin_fits` | `ulzy3d/joints/pin.py`: `PressPin` | |

What stays: the bridges' shape, ring with rays and halo, the dome, `hang_hole` (spinner and gear hang by holes of other shapes),
the layout on the plate, the `Drawings` record, and rules about this figure alone, as "hangs upright" and "rays clear".

### `band.py`

```python
Band = tuple[CrossSection, float]       # as Drawing.ground() gives it

def band_ground(ball_r, band: Band, n: int, depth, wall_deg, *, segments) -> Manifold
    """What to cut from a ball to leave the band round its z axis, all the way."""
def band_ground_over(ball_r, band: Band, n: int, depth, wall_deg, *, segments) -> Manifold
    """The same over the top of a dome, from edge to edge: half the repeats."""
def band_thin(ball_r, band: Band, n: int, wall) -> list[str]
```

- Both cutters are one wrap with another frame: which way the band runs, against which way is up. Walls slant by
  `wall_deg` from flat against *up*, in print, in either.
- **Reach**, along the slant: `depth / cos(wall_deg + lat) + 0.5` mm, where `lat` is the latitude of the band's edge. Tried: the
  naslakh ball's ground is then as deep as asked, within 0.01 mm, at 0.4, 0.7 and 1.2, from the bottom of the band to near its top; the Soyombo's dome keeps its volume to 2e-8.
  Where `wall_deg + lat` comes to 90 or more there is no such reach: `ValueError`, which `Design.refused` reports as "cannot be built".
- All the way round is two halves joined, each repeat joined to the next while flat, so that a ground running on from one to
  the next leaves no skin.
- The SVG's tile begins in mid bar, the grid's period at a bar's edge. Today's place against the sign is kept by turning the naslakh ball's band half a
  bar, 2.5 deg. Tried: turned so, old and new cut differ by 0.65 mm^3 of 473, before the deeper reach.

### `fingerprint`

`fingerprint(*items) -> str`: 12 hex digits of numbers, points and outlines, rounded to 1e-4 and in an order that does not
hang on the machine. The Soyombo's `Drawings.hashes` calls it once for each drawing. **Its lock must not change by a byte**: that shows the
move changed nothing.

### `choose`, `prints`, `SolidPiece`

- `choose(name, vars, choices)` sets picked variables and raises for any other name. It takes `choice` and `override` variables: the naslakh
  ball's `wall` and `ring_end` are overrides, and picked just as much.
- `prints(limits)` returns the check for the rule; each figure still names the rule and says why.
- `SolidPiece` is a base with `part_names`, `parts` and `assembled_parts`, worked out from `solids()` and, where there is one, `assembled()`. `Piece` stays the
  interface: chains and twists, which are not made this way, do not inherit.

### `PressPin`

`PressPin(hole_r, length, fit, end_space)`, a `Joint`: `pin()`, `hole()`, `check_invariants` (the fit is a push fit; the hole is deeper than
half the pin) and `check_mechanics(halves, pin)`, which is today's `_pin_fits`. `BallSoyombo.joints()` returns it beside the socket, so the checks every
figure must pass ask it too. The design's rule "pin push fit" calls it.

Only one figure uses it. It moves because it is a mechanism with a check, and those live in `joints/`; it is the first step to drop if this is too much.

## The naslakh ball

### Drawings

`src/ulzy3d/drawings/naslakh.svg`, loaded as `NASLAKH` in `naslakh.py`:

- one outline, holes allowed; `ring` is the sign's disc;
- marks `ring_in` (0.85) and `ring_out` (0.95), circles about the ring's centre. The round seams' radii are read from them;
- arcs as arcs, so it can be edited.

`ring_out` stops being a variable: how wide the ring is drawn is part of the drawing. `naslakh()` and its constants go, as the flame's splines
did. Tried: 18 arcs, the same area to 0.001 of a disc of radius 1, twist 76 stopped by "ground widths" as today, and every rule met on the built ball.

The marks must lie on the drawing's own seams. The loader cannot know that, so a test of the file asks it, and so does the rule "drawings keep what they
must", through a check in `naslakh.py`: the outline has edges all along both circles but for the slits.

The meander is `MEANDER`, as on the Soyombo ball. `design(draw=...)` takes other drawings, and both fingerprints go in the lock's `drawn`, with the
chart and how finely it is built, as now.

### Rules

| Rule | Tier | Basis | Asks |
|---|---|---|---|
| drawings keep what they must | algebra | function | `Drawing.check` of both, and the marks on the seams |
| meander lines | section | physical | `band_thin` at `min_xy_wall`. 6 and 7 pass |
| meander meets | algebra | function | whole repeats; `choice(step=1)` |
| notch under the hoop | section | function | `lip + notch` at most the room from the ring's flat up to the hoop's lower ledge: 3.86 mm, of which 2.5 is used. Higher, the hoop covers it and no finger gets in |

No rule for the depth: cut as deep as asked, "behind meander", there already, stops it just before 1.6 mm.

### Names, sections, settings

As the Soyombo design: names end in their unit, `Design(sections=...)` groups them, `design(*, search=..., choices=..., draw=...)`.

| Now | Then | | Now | Then |
|---|---|---|---|---|
| `twist` | `twist_deg` | | `wall` | `strip_width_mm` |
| `R` | `ball_radius_mm` | | `ring_end` | `ring_ledge_mm` |
| `inset` | `sign_in_balls` | | `hoop_end` | `hoop_ledge_mm`, derived from `min_xy_wall` |
| `foot_r` | `foot_radius_mm` | | `notch` | `notch_mm`, derived from `finger_catch` |
| `lip` | `lip_mm` | | `bevel` | `foot_bevel_mm`, derived from `elephant_foot` |
| `band_n` | `meander_repeats` | | `gap` | `min_gap`, the limit itself |
| `band_depth` | `meander_depth_mm` | | `sweep` | `sweep_mm` |
| `band_wall` | `meander_wall_deg` | | `ring_out` | gone, see above |

Sections: *Solved* (twist), *Yours: size and looks*, *Yours: feel* (lip), *Settled* (strip width, ledge, meander's wall, foot), *Worked out*, *Limits*. With
`search="ball_radius_mm"` the two change places and the sections follow.

### What moves in print

Only the meander's ground, up to 0.1 mm deeper in its lower part, about 13 mm^3. Arcs read at 160 sides move the round seams by microns. Both parts'
volumes, areas and mesh hashes are recorded again, each change in a commit of its own that says why.

## `ScrewBall` goes

Its users are the straight sketch and the engine's tests.

- **Straight ball**: the sketch builds the same design at twist 0. Tried: it meets every rule. It gains what the twisted ball has and it lacked: meander, flat, notch.
- **Tests**: `tests/balls.py` holds one small function that composes a toy ball from the steps. The tests of seam, sweep, ring ends, flat, notch and bevels go
  over to it. The recorded toys "toy", "wide", "flat" and "swept" keep their numbers, so the new function is shown to build the same. "banded" is recorded again, with the new cutter.
- **Gone with it**: `seam_groove`, `dimple_cut`, `dimple_rim`, `grip_cut`, their tests, and the toys "grooved" and "handy". No figure uses them; git keeps them. The bevel that
  "handy" also covered gets a toy of its own.
- `figures/naslakh_ball_twist/sketch.py`, the disposable first draft, goes too.

## Order

Each step leaves `make test-all` passing and can be merged alone.

1. **Engine, nothing moves.** `fingerprint`, `rounded`, `prints`, `choose`, `SolidPiece`, then `PressPin`. Both locks and all recorded shapes as they are.
2. **`band.py`.** The Soyombo ball goes over: shapes hold to 1e-5. Then the naslakh ball: its ground deepens, shapes recorded again.
3. **Naslakh drawings**: the file, the marks, `ring_out` gone, fingerprints in the lock. Solved again: 76.
4. **Naslakh rules, names, sections, settings.** Solved again: 76, shapes as after step 3.
5. **`ScrewBall` goes.** README's layout follows.

## Tests

- **Every fault in the first table** becomes a test of the rule, or the stale lock, that now stops it.
- **Band**: depth measured on the solid at several heights, for both cutters and at three depths; 12 repeats refused, 6 not; a band whose ground runs on from repeat
  to repeat leaves no skin.
- **Naslakh**, as the Soyombo ball has them: a list of what a user can set or redraw, each with the rule it breaks; no rule left that nothing in the list breaks;
  extreme settings refused or fine, never an error; only a choice can be chosen; names say their units; a redrawn sign goes through without a change of code. Rules only a change of code
  can break, as "moves", are named in the test as such.
- **The view from above** is still the sign: today's test, against the drawing.

## Left to the builder

- How the two frames of the band cutter are written, so long as there is one wrap.
- Which extreme settings to test.
- Whether `SolidPiece` keeps its meshes once made.

## Calls made here, to check

1. The naslakh meander's ground is made as deep as its number says, rather than the number changed to what is printed today.
2. The bridges' strength stays where it is, until the pull test.
3. `PressPin` moves though only one figure uses it.
4. Groove, dimple and grip are deleted, not kept for later.
5. The straight ball gains the meander, flat and notch.

# Naslakh ball as constraints — design

## Intent

Restate `naslakh_ball_twist` as intent instead of tuned numbers: a sphere, the sign projected on
its top, two parts cut along one helical seam, and the print rules. The solver sets what the
model's comments record as hand-found ("75 deg: as steep as those widths allow"; "45 mm: on 40
the channels come out under a wall's width"). Then compare a variant.

## Goals

- `figures/naslakh_ball_twist/design.py`: the figure as variables, constraints, objective.
- Baseline reproduces today's ball: solver lands near 75 deg at R = 22.5 mm.
- One variant, printed beside the baseline, to judge by eye and hand.
- Every chosen value carries its reason (`why=`); the model's comment history goes.

## Non-goals

- New geometry kernel. `ScrewBall` still meshes it (`ScrewBall.from_design`).
- Other figures. Generalise after this one works.
- A general optimiser. One free variable here: bisection.

## Model

Three levels: what both parts share, what each part owns, what holds between them.

**Shared**

- `ball`: sphere, R = 22.5, cut flat at the foot (r = 11) for both parts.
- `top`: the sign (`naslakh(joined=True, ring_out=0.95)`) scaled to `inset` = 0.88 of R and
  projected orthographically onto the top. Its ink ends at 0.836 R: 56.7 deg from the pole.
  Outside that is ground: the hoop. It is not a separate body.
- `screw`: rate k = twist / 2R (75 deg: 1.667 deg/mm, 0.0291 rad/mm). The twist *is* this motion.
- `seam`: the ink's outline carried along the screw through the ball. One helical surface.
- Exact top view, **soft**: `ScrewBall.seen()` undoes the twist up to where the top falls
  `steep` = 1 mm per mm (r = 15.9 mm, 45 deg on the ball), less beyond. At the ink's edge the
  top view is 1.1 deg, 0.36 mm, off. It gives way to wall width.

**Ink (black)**: the ball inside the seam, exactly. It takes none of the gap.
- Ledge where it ends outside the ring's inner seam: 0.8 mm (`RING_END`, two beads).

**Ground (white)**: the ball outside the seam's `hole`. The hole is the ink, offset by the gap
in a horizontal section (`xy_gap` = 0.2 / cos 30.6° = 0.232), then swept 0.1 mm along the screw
each way (room for layer steps; it widens the gap only where a wall faces round).
- Hoop: ≥ 3.5 mm at the middle (2.5 peeled off). Ends in 1.2 mm ledges (`hoop_end`, three beads),
  9.8 mm above and below the middle.
- Meander: `ORNAMENT1[1:-1]`, 6 periods, its ground cut 0.7 deep, Mercator cells. 5 rows × 12
  columns × 6 periods put it at ±12.4° latitude: derived, not chosen. Down-facing walls ≥ 50°
  from flat. ≥ 2.3 mm of hoop behind it.

**Both parts, within the ring's band** (`flats`, from ring_in to ring_out):
- Pull flat: the band's underside levelled 13.7 mm below the centre, as deep as the ring's
  inner ledge on top. Ink strokes and the ground crossing them both, so the flat is whole.
- Notch round it: 1.2 deep, 1.5 above the flat, roof at 45°. Cut from both parts.
- Bevel at the foot: 0.3, both parts' edges drawn back from each other.

**Between**: the screw joint (`ScrewLattice`): gap ≥ `min_gap`; helix ≤ 35° at the outermost
wall (30.6° today); every horizontal section's strips and gaps ≥ `wall` = 1.6 (`narrow`).

## Moves: the ink screws through the ground

The figure's point. Required: the ink moves inside the ground along the screw, both ways, from
closed to apart, never touching and never tighter than the gap.

- **M1, by construction.** Both bodies are one seam carried by the same screw that moves them,
  so each slides along itself. Only a constant rate does this: the rate is one variable, shared
  by `seam` and `joint`, never two kept equal.
- **M2, features keep it.** A cut never blocks the motion. An addition must lie inside its own
  part's side of the seam, carried by the screw: the pull flat is `below ∩ extruded(section)`,
  so it passes. `Part.add()` refuses anything outside its side; `Part.cut()` is free. The
  meander, ledges, notch and bevels are cuts.
- **M3, verified on the finished parts** (`ScrewLattice.check_mechanics`, mesh tier, slow
  test `test_joint_mechanics`): closed, overlap ≤ 0.001 mm³ and gap ≥ 0.2 − 0.01; the ground
  slid by dz ∈ (0, 2R + 1], 12 steps, both ways: no overlap, gap ≥ 0.2 − 0.01 all the way;
  at full travel, ≥ 1 mm apart.
- **M4, as printed.** Layers step out on slanted walls and rub once turned: the hole is swept
  0.1 mm along the screw (`sweep`). Play grows by 2 · rate · sweep (0.33° today), only where
  walls face round.
- Not required: a click or stop at closed (friction holds it), or limits on rattle.

Off in this figure: seam groove, dimple, grip notches.

## Interface

`ulzy3d.design` gives variables, constraints, projections, motions and parts. The figure is
one file. Values below are today's; `free` is what the solver sets.

```python
"""The naslakh ball: two parts, cut from one ball along one helical seam."""
from ulzy3d.design import (Band, Design, Joint, Part, Screw, Sphere, carry, fixed, free,
                           maximize, project, soft)
from ulzy3d.design.charts import Mercator, Orthographic
from ulzy3d.limits import DEFAULT_LIMITS as L
from ulzy3d.naslakh import RING_IN, Naslakh
from ulzy3d.ornaments import ORNAMENT1

# ---------------------------------------------------------------- choices (taste)
R      = fixed(22.5, why="45 mm across, the reference ball's size")
foot_r = fixed(11.0, why="like the reference's foot, held by a brim")
inset  = fixed(0.88, why="the sign fills 88% of the ball")
wall   = fixed(1.6,  why="strips are tall and thin: 1.2 limit, plus margin")
gap    = fixed(0.2,  why="square to the helical walls")
sweep  = fixed(0.1,  why="layer steps on slanted walls rubbed; 0.12 pinches the ground")

# ---------------------------------------------------------------- free
rate   = free(0.0, 0.05, unit="rad/mm", why="the screw as steep as the strips allow")

# ---------------------------------------------------------------- shared
ball  = Sphere(R).flat(pole=-1, radius=foot_r)
sign  = Naslakh(joined=True, ring_out=RING_IN + 0.10)     # ring as wide as the strokes
top   = project(sign, Orthographic(+1), onto=ball, scale=inset,
                exact=soft(steep=1.0, why="undoing all of it near the rim shears strips"))
screw = Screw(axis=ball.axis, rate=rate)
seam  = carry(top.boundary("ink"), screw, through=ball)

# ---------------------------------------------------------------- the parts
ink = Part("ink", body=seam.inside(), color="black",
           stands_on=ball.foot, supports=ball.below_equator)
ground = Part("ground", body=seam.outside(gap=gap, sweep=sweep), color="white",
              stands_on=ball.foot, supports=ball.below_equator)

ink.end_at(top.seam(RING_IN), ledge=0.8)                    # two beads
ground.end_at(top.seam(sign.ring_out), ledge=1.2,           # three: it stands on supports
              why="a two-bead ledge peeled off its supports")
ground.cut(project(Band(ORNAMENT1[1:-1], periods=6), Mercator(), onto=ball).ground(depth=0.7),
           down_walls=50.0)

ring_band = top.band(RING_IN, sign.ring_out)                # both colours across it
for p in (ink, ground):
    p.level(ring_band, depth=ink.ledge_depth(RING_IN), why="pull by it, not turn")
    p.notch(ring_band, depth=1.2, above=1.5, roof=45.0, why="a finger catches it")
    p.bevel(at=ball.foot, size=0.3, why="the first layer squashes out")

# ---------------------------------------------------------------- constraints
ink.require(ink.widths() >= wall)                           # every horizontal section
ground.require(
    ground.widths() >= wall,
    (ground.hoop(at=0) >= 3.5).because("2.5 mm hoop strands peeled off"),
    ground.behind(ground.cuts, at_least=2.3),
)
joint = Joint(ink, ground, screw, along=seam, gap=gap, travel=2 * R + 1)
joint.require(
    gap >= L.min_gap,
    joint.helix(at=ground.outermost_wall) <= 35.0,          # the inside prints unsupported
    joint.moves(both_ways=True, steps=12,                   # M3: on the finished parts
                keeps=gap, tol=0.01, apart_by=1.0),
)
# M2: ink.add / ground.add refuse anything outside their side of `seam`; cuts are free

DESIGN = Design(
    name="naslakh_ball_twist",
    parts=[ink, ground],
    joints=[joint],
    objective=maximize(rate),
    build=ScrewBall.from_design,
)
# model.py:  PIECE = DESIGN.lock().piece()
```

Proposed, not in the baseline (each would move the answer off 75°):
`ink.connected()`, `ground.connected()`, `top.min_width(...)` on the surface, and
`.thickness()` square to the seam (×cos 30.6° = 0.86 of the horizontal width at the rim).

## Today's figure, checked

| Spec says | Code | Status |
|---|---|---|
| R 22.5, foot 11, both parts on it | `radius`, `foot_r`; `ball` cut at `-low`; test `a_45_mm_ball_on_two_feet` | ✓ |
| orthographic projection, exact from above | `_unwarp` + `seen()`; test `from_above_the_ink_is_the_naslakh` | ✓ soft: 0.36 mm off at the ink's edge |
| one seam; ink exact, ground loses the gap | `sections`: ink, `hole` = ink ⊕ `xy_gap` (+ sweep); ground = ball − hole | ✓ |
| gap 0.2 square to walls | `xy_gap` = gap / cos(helix at `wall_r`) = 0.232 | ✓ |
| sweep 0.1 along the screw | `_swept`; test `side_walls_swept_for_the_layer_steps` | ✓ |
| twist 75, from walls | `twist=75.0`, hand-set; `narrow` passes at 1.6 | ✓ value; solver not there yet |
| widths ≥ 1.6 | `ScrewLattice.wall`, `narrow` on horizontal sections | ✓ horizontal, not square to seam |
| helix ≤ 35° | test `twist_widths_and_gap` | ✓ 30.6° |
| ink moves through ground, both ways, gap kept, apart | `check_mechanics` via `checks/test_every_figure.py::test_joint_mechanics` | ✓ 12 steps on finished parts |
| additions inside their side (M2) | pull flat built as `below ∩ extruded(section)` | ✓ by how it's built; not enforced |
| hoop ≥ 3.5, ledge 1.2 at 9.8 mm | `ring_ends`, `hoop_end`; test (> 3.4, 9.5 < z < 10) | ✓ |
| ink ledge at ring_in | `RING_END` 0.8 | ✓ 0.8, two beads |
| ring as wide as strokes | `RING_OUT − RING_IN == 0.10` tested | ✓ ring; strokes vary 0.095–0.12 |
| meander on white only, ≥ 2.3 behind, ±12.4° | `band_cut`; test `soyombo_meander...` (±4.5–5.5 mm) | ✓ |
| pull flat across both colours, notch, bevel | `flat_band`, `bevels`; test `flat_ring_underneath...` | ✓ |
| supports below the equator | `supported_below` = `low` | ✓ |
| each part one piece | 2D sign: `tests/test_screwball.py:29`; 3D parts: only toy balls | ✗ not asserted for this figure |
| widths on the surface | none | ✗ new |
| no slivers at the side | test `no_slivers_the_slicer_would_leave_out` | ✓ (add to interface as a check) |

## Constraint tiers

| Tier | Cost | Here |
|---|---|---|
| algebra | µs | hoop, ledges, helix ≤ 35°, `ring_out = ring_in + 0.10` |
| section | ms | `narrow` on both sections at the candidate rate |
| mesh | s | slivers, overhangs above `supported_below`, plate fit, joint mechanics |
| slicer | min | `test_sliced_figures` |

The rate only changes the sections through `_unwarp` and `_swept`, so the search runs on the
section tier: bisect `rate`, `narrow` on ink and ground each step, no 3D. Confirm the winner
on mesh. Result pinned in `figures/naslakh_ball_twist/solved.lock`; CI re-solves the cheap tiers
and fails on a stale lock.

## Variants

- **A, baseline**: as above. Acceptance: `rate` → 75 ± 3 deg; meshes pass today's checks.
- **A′, the question turned round** (no print): rate fixed at 75°, R free (18–30), minimise.
  Acceptance: 22.5 ± 1 mm. A and A′ must agree on today's ball: a check on the solver.
- **B, stereographic** (printed): `Stereographic(+1)` for `top`. Keeps angles: the frets' square
  corners stay square on the curve. It spreads the sign outward near the rim, so expect a
  different binding constraint there. Same constraints, re-solved. Compare with A: max twist,
  which constraint binds and where, the look from above and in the hand. Its own figure
  `naslakh_ball_stereo` only if preferred; else `[variants.stereo]` in the lock.

## Report (shape)

```
twist    74.6°  max; set by ground.widths at r=19.4 mm   ← strips tall and thin
hoop     3.69   ≥ 3.5 (slack 0.19)
exact    gave 0.36 mm at the ink's edge (steep = 1)
```

## Open

- Adopt the four proposed constraints? Connectivity is cheap and should be in; surface width
  and true thickness would lower the twist.
- Free `inset` too? It trades sign size for hoop strength; needs a second objective.

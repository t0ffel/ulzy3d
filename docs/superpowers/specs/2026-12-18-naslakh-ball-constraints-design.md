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

Three levels.

**Shared**: what both parts come from.

| Name | Kind | Value / why |
|---|---|---|
| `ball` | `Sphere(radius)` | fixed 22.5: reference size |
| `view` | projection | `Orthographic(+z)`: exact from straight above |
| `cap` | fixed, deg from pole | where the sign ends and the hoop begins; replaces `inset`/`ring_out` |
| `wall` | fixed 1.6 | strips tall and thin: 1.2 limit plus margin |
| `gap` | fixed 0.2 | square to the seam |
| `rate` | **free** | screw rad/mm; objective: maximise |
| `top` | `project(Naslakh(joined=True), view, ball, cap)` | the surface split into ink / ground |
| `screw` | `Screw(axis, rate)` | the motion; the twist *is* this motion |
| `seam` | `carry(top.boundary, screw, ball)` | one helical surface between the parts |
| `foot` | `Flat(pole, r=11)` | both parts stand on it; brim |

**Per part**: each `Part(body, color, stands_on, supports)`, own features, own constraints.

- **ink** (black) = `seam.side(top.ink, shrink=gap/2)` + pull flat (as deep as the ring's
  inner ledge) − notch (1.2 deep, 1.5 up) − bevel 0.3.
  Requires: connected; `min_wall ≥ wall` (inside, square to seam); `top.min_width(ink) ≥ wall`
  (on surface); ledge at `ring_in` ≥ 3 beads.
- **ground** (white) = `seam.side(top.ground, shrink=gap/2)` + `Hoop(below=cap)` + meander
  (`project(Band(ORNAMENT1[1:-1], 6, raised=0.7), Mercator, lat=±12)`) − bevel 0.3.
  Requires: connected (the hoop makes it); `min_wall ≥ wall`; `top.min_width(ground) ≥ wall`;
  hoop ≥ 3.5 at the middle (2.5 peeled); ledge at `cap` ≥ 3 beads; band slopes ≤ 45°.

**Between**: `Joint(ink, ground, screw, along=seam, gap, travel=(0, 2R))`.
Requires: gap ≥ `min_gap` along the whole travel; parts come fully apart.
Its hole is swept `sweep` along the screw (today 0.1): room for layer steps, derived from the
motion, not a separate offset.

## Constraint tiers

| Tier | Cost | Here |
|---|---|---|
| algebra | µs | hoop, ledges, `ring_out = ring_in + stroke_w` |
| section | ms | surface widths, connectivity, wall pulled back through the screw: `t_true = t / √(1+(r·k)²)` |
| mesh | s | true walls, overhangs above `supported_below`, plate fit (today's `checks/`) |
| slicer | min | `test_sliced_figures` |

Solve on the cheap tiers, confirm the winner on mesh. Result pinned in
`figures/naslakh_ball_twist/solved.lock`; `model.py` becomes `PIECE = DESIGN.lock().piece()`.
CI re-solves cheap tiers, fails on a stale lock.

## Soft constraint, made explicit

"Exact from above" is already relaxed: `ScrewBall.seen()` stops undoing the twist where the top
falls steeper than `steep` (1 mm/mm), leaving the rim turned by ~1 mm. In the design that is
`top.exact(within=1.0 mm)`, a soft constraint that gives way to `min_wall`. The report shows
where it gave.

## Variants

- **A, baseline**: as above. Acceptance: `rate` → 75 ± 3 deg; meshes pass today's checks.
- **A′, the same question turned round** (no print): `rate` fixed at 75 deg, `ball.radius`
  free (18–30), minimise. Acceptance: lands at 22.5 ± 1 mm. A and A′ must agree on today's
  ball; that checks the solver, not the figure.
- **B, stereographic** (printed): `view = Stereographic(+z)`. Keeps angles, so the frets'
  square corners stay square on the curve when held; widths grow toward the rim, so expect
  more twist allowed near the middle and a different limit at the rim. Same constraints,
  re-solved. Compare with A: max twist reached, which constraint stops it, the look from above
  and in the hand. Ships as its own figure `naslakh_ball_stereo` only if preferred; else a
  lock entry `[variants.stereo]`.

## Report (shape)

```
twist    74.6°  max; set by ground.min_wall at r=19.4 mm   ← strips tall and thin
hoop     3.69   ≥ 3.5 (slack 0.19)
exact    gave 0.9 mm at the rim to ground.min_wall
```

## Open

- `cap` free too? It trades sign size for hoop strength; needs a second objective.
- `stroke_w` free in `Naslakh`, or fixed at today's 0.10?

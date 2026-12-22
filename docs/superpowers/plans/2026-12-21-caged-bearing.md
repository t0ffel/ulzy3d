# Caged roller bearing: implementation plan

> **For agentic workers:** implement task by task with superpowers:executing-plans.

**Goal:** `soyombo_spinner` turns on a new `CagedRollerBearing`; `RollerBearing` stays as it is.

**Architecture:** a new `Mechanism` in its own module, checked by the shared motion runner. The
figure's design swaps bearings and works out the bars from sun, wall and rollers.

**Tech stack:** Python, manifold3d, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-caged-bearing-design.md`

## Global constraints

- `src/ulzy3d/joints/roller.py` unchanged. The engine imports no figure.
- 14 rollers, radius 2.985, rails 1.4 deep, roller to race 0.3, cage to roller 0.25, swell 1.0,
  ring 0.8 thick, 0.4 empty under it, height 8.0, lean at most 5 deg, `hold` at least 1.5 mm.
- Commits only when asked for.

## Review focus

- A flat underside between two walls that meet at a corner is still a shelf, not a bridge (task 1).
- A cage whose bars do not swell falls off, and is refused (task 2).
- A cage fused to a roller is refused by the rest gaps (task 2).
- Too many rollers leave no bars: refused, not an exception (tasks 2, 3).
- Parts missing or miscounted are named (task 2).

### Task 1: bridges between round walls

Files: `src/ulzy3d/printcheck.py` (`_flat_span`), `tests/test_print.py`.

- [ ] Test: a slab over a ring of 14 round openings gives 14 bridges, no cantilever; a slab in a
  corner of two walls that do not touch stays a cantilever. See the first fail.
- [ ] In `_flat_span`, where the nearest points are not opposite, call it a bridge if a straight
  line through the worst point ends on two walls, both within 1.25 x reach (a corner's are 1.41).
- [ ] `tests/test_print.py` passes.

### Task 2: `CagedRollerBearing`

Files: create `src/ulzy3d/joints/caged.py`; export it in `joints/__init__.py`; tests in
`tests/test_caged.py`.

Produces: `CagedRollerBearing(height, n_rollers, r_mid, r_end, end, gap, lip, cage_gap, swell,
ring, bar, wall, foot, max_play, max_lean, segments)`; properties `roller_h, pitch_r, bore_r,
outer_r, hold`; `build() -> (inner, outer, cage, rollers)`; parts `inner, outer, cage, roller0..`.

- [ ] Tests: default is sound; each invariant refuses its spoiled bearing; swell 0 lets the cage off;
  a loose cage gap leans too far; a missing roller is named; neighbours leaning opposite ways as
  far as they can do not touch, while in `RollerBearing` alternate leans of 2 deg fill the ring.
- [ ] Implement until they pass.

### Task 3: the spinner

Files: `figures/soyombo_spinner/{design,figure,test_soyombo_spinner}.py`, `solved.lock`, `README.md`.

- [ ] Tests first: `cage` among the parts; new spoiled settings (`roller_count=16` for "bars thick
  enough", `most_lean_deg=3` for "bearing works").
- [ ] `race_wall_mm` 2.16 becomes a choice, `cage_bar_mm` is worked out; "no roller-wide hole" goes.
- [ ] `SoyomboSpinner.overhangs(layer)`: `printcheck.overhangs` for the cage, `mesh_overhangs` for
  the rest. Solve the lock, record the shapes, build the 3MF, look at the picture.
- [ ] The whole suite passes.

# Mechanisms, motions, and joints: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Introduce `Mechanism`, `Motion`, `MotionResult`, `RestGap`, and unified `slack` in `src/ulzy3d/joints/`, make `Joint(Mechanism)` the 2-part specialization, and migrate all 8 existing joint/mechanism classes without dropping a single check or changing any printed geometry.

**Architecture:** Build the core `motion.py` runner and `Mechanism` base first, proving them immediately on `RollerBearing` (multi-part, batched `clear`, dodging `blocked`, `lean` to 90°) and `CantileverSnap` (2-part compliant, `slack_parts`, `search="min"`, per-direction `blocked`, `check_slack_limit`). Then migrate the remaining multi-part mechanisms (`PlanetaryGears`, `BayonetSocket`, `ScrewSlideJoint`) and 2-part joints (`RevoluteHinge`, `TBarJoint`, `ScrewLattice`) one class per commit, updating each class's `bind()` resolver and direct callers in the same commit.

**Tech Stack:** Python 3.11+, manifold3d, numpy, pytest; `uv run`.

**Spec:** `docs/superpowers/specs/2026-12-21-mechanism-design.md`

## Global Constraints

- **No geometry changes:** every figure's exported solids stay identical; this is a verification/abstraction refactor only.
- **No check dropped:** every existing check (including non-collision checks in `check_extra()` and every per-motion `hit_vol`, `pairs`, `tol`, `look`) is preserved verbatim.
- **Exact error messages where tested:** keep verbatim wording where `tests/` matches exact strings (e.g. `"expected 18 rollers, got 17"`, `"expected 6 planets, got 5"`, `"rollers lean over 90 deg > 22 deg"`, `"bumps press on the closed cap"`).
- **Safe caching:** never cache group unions by `id()` alone; use a single-slot `(prev_members, union)` cache holding strong references and checking `all(a is b for a, b in zip(prev_members, members))`.
- **Subprocess/memory budget:** run only one full test suite at a time (`make test-all` takes ~11 GB RAM on 6 workers). Use `uv run pytest tests/test_joints.py` for quick iteration.
- **Engine isolation:** `src/ulzy3d/` imports no figure.

## Review Focus

1. **`id()` reuse bug in group-union cache:** a runner test moving a **two-part group** over 50 poses must detect a jam at pose 49 (a single-part group bypasses `batch_boolean` caching and would let a buggy `id()` cache pass). (Task 1)
2. **Dodging escape vs naive blocked:** `RollerBearing` with `lip=0.2, max_play=1.0` must still fail (dodge finds 1.1 mm, not naive 0.6 mm); `barrels` must still report `"rollers lean over 90 deg > 22 deg"`. (Task 2)
3. **Compliant `CantileverSnap` limits:** `insert` must catch jam, no-deflect, non-latch, and strain limit; each retention offset must block independently at `hit_vol=0.05`; `release_squeeze > max_squeeze` must still fail. (Task 3)
4. **Subset/symmetry `pairs` trap:** `PlanetaryGears.tooth_mesh` must not fail by hitting stationary `planet1`; `ScrewSlideJoint.past_stop` must check `wedge{k}` against `wedge{(k+1)%N}` only (not `k-1`). (Tasks 4, 6)
5. **Rest-gap thresholds and touching parts:** `TBarJoint` and `CantileverSnap` must use `rest_gaps() == []`; `ScrewLattice` must require `self.gap` (`tol=0.01, look=self.gap + 0.05`); `ScrewSlideJoint` must require `max(limits.min_gap, self.gap - 0.05)` (`0.35 mm` on `soyombo_twist`). (Tasks 6, 7, 8)
6. **Missing / extra part names:** passing a dict with a missing or extra key must fail immediately with a clear error before connectivity, rest gaps, or motions run. (Task 1)

## Files

| File | Role |
|---|---|
| `src/ulzy3d/joints/motion.py` | New: `PartRef`, `CollisionPair`, `RestGap`, `MotionKind`, `Motion`, `MotionResult`, `check_part_names`, `check_connectivity`, `check_rest_gaps`, `run_motion`, `check_motions` |
| `src/ulzy3d/joints/base.py` | `Mechanism`, `BoundMechanism` (aliased as `BoundJoint`), `Joint(Mechanism)`, `verify_all` |
| `src/ulzy3d/joints/__init__.py` | Re-export `Mechanism`, `Motion`, `MotionResult`, `RestGap`, `BoundMechanism` |
| `src/ulzy3d/joints/roller.py` | Migrate `RollerBearing` to `Mechanism` |
| `src/ulzy3d/joints/snap.py` | Migrate `CantileverSnap` to `Joint(Mechanism)` |
| `src/ulzy3d/joints/planetary.py` | Migrate `PlanetaryGears` to `Mechanism` |
| `src/ulzy3d/joints/bayonet.py` | Migrate `BayonetSocket` to `Mechanism` |
| `src/ulzy3d/joints/screw.py` | Migrate `ScrewSlideJoint` to `Mechanism` |
| `src/ulzy3d/joints/hinge.py` | Migrate `RevoluteHinge` to `Joint(Mechanism)` |
| `src/ulzy3d/joints/tbar.py` | Migrate `TBarJoint` to `Joint(Mechanism)` |
| `src/ulzy3d/joints/lattice.py` | Migrate `ScrewLattice` to `Joint(Mechanism)` |
| `src/ulzy3d/chain.py`, `src/ulzy3d/clasps.py` | Update `bind()` resolvers as each joint migrates |
| `figures/soyombo_spinner/figure.py`, `figures/soyombo_ball/figure.py`, `figures/soyombo_gear/model.py`, `figures/naslakh_ball_twist/design.py`, `src/ulzy3d/ball/figure.py` | Update `bind()` resolvers / direct callers in the same commit as their class |
| `tests/test_motion.py` | New: focused unit tests for `motion.py` (cache safety, `clear`/`blocked` duals, `search="min"`, duplicate names, missing/extra parts, `abs(q) <= max_travel`, sweeping past `max_travel`) |
| `tests/test_joints.py`, `tests/test_ball.py` | Update direct positional `check_mechanics(...)` callers in the same commit as each migrated class |

---

### Task 0: Record baseline error lists before refactoring

**Files:** Test `tests/test_joints.py` (or a temporary check script run via `uv run python`).

- [ ] **Step 1: Snapshot current error lists for all 8 classes** — run good and broken variants of `RollerBearing`, `CantileverSnap`, `PlanetaryGears`, `BayonetSocket`, `ScrewSlideJoint`, `RevoluteHinge`, `TBarJoint`, and `ScrewLattice`, recording their exact `check_mechanics(...)` return lists for before/after comparison in Tasks 2–8.
- [ ] **Step 2: Verify the dodging escape baseline** — run `RollerBearing(lip=0.2, max_play=1.0, ...)` (dodge finds 1.1 mm, naive blocked would find 0.6 mm) and confirm today's code fails with the `"slides"` error.
- [ ] **Step 3: Commit any new baseline regression test** (e.g. `lip=0.2, max_play=1.0` in `tests/test_joints.py`).

---

### Task 1: Core `motion.py` and `Mechanism` / `Joint(Mechanism)` base

**Files:** Create `tests/test_motion.py`, `src/ulzy3d/joints/motion.py`; Modify `src/ulzy3d/joints/base.py`, `src/ulzy3d/joints/__init__.py`.

- [ ] **Step 1: Write `tests/test_motion.py` first (TDD)**
  - Test missing and extra part names rejected before motion checks.
  - Test duplicate motion names raise `ValueError`.
  - Test `kind="blocked"` with non-empty `slack` and `pairs=None` raises `ValueError`.
  - Test `id()` recycling safety: 50 poses of a **two-part moving group** with a jam only at pose 49 must fail (catches stale union cache).
  - Test `kind="blocked"` with negative `q` checks `abs(q) <= max_travel`.
  - Test `kind="blocked"` continues sweeping past `max_travel` and records `stop_q`.
  - Test `kind="clear"` with `search="min"` caches `slack_parts(s)` (assert call count == unique `s` evaluated, not `len(q) * len(s)`).
- [ ] **Step 2: Run `uv run pytest tests/test_motion.py`**. Expected: FAIL (module not written yet).
- [ ] **Step 3: Write `src/ulzy3d/joints/motion.py`**
  - Define types: `Parts = Mapping[str, Manifold]`, `Slack = Any`, `SlackBuilder = Callable[[Slack], dict[str, Manifold]]`, `PoseFn = Callable[[Parts, float, Slack], dict[str, Manifold]]`, `PartRef = str | tuple[str, ...]`, `CollisionPair = tuple[PartRef, PartRef]`, `MotionKind = Literal["clear", "blocked"]`.
  - Define frozen dataclasses: `RestGap(a, b, required, tol=1e-3, look=1.0)`, `Motion(...)` (with `pairs`, `hit_vol=1e-3`, `max_travel=None`, `slack=()`, `slack_parts=None`, `require_slack_at_end=None`, `require_peak_slack=False`, `search="any"`), `MotionResult(name, kind, ok, stop_q=None, fail_q=None, overlap_vol=None, profile=(), peak_slack=None)`.
  - Implement single-slot group-union cache helper: holds `(prev_members, union)` with strong references and checks `all(a is b for a, b in zip(prev_members, members))`; unions with `Manifold.batch_boolean(list(members), OpType.Add)`.
  - Implement `check_part_names(expected, parts)`, `check_connectivity(parts)`, `check_rest_gaps(parts, gaps)`, and `run_motion(motion, parts, default_pairs) -> MotionResult`:
    - Reject duplicate motion names in `check_motions` with `ValueError`.
    - Reject `motion.kind == "blocked"` with non-empty `motion.slack` and `motion.pairs is None` with `ValueError`.
    - For `kind="clear"`: `∀q ∃s` no collision (`overlap <= hit_vol`); record `fail_q` and `overlap_vol` on the first failing `q`; with `search="min"`, require float slack, search outward from last winner, cache `slack_parts(s)` across `q`, record `profile` and `peak_slack`, enforce `require_peak_slack` and `require_slack_at_end`.
    - For `kind="blocked"`: `∃q` (`abs(q) <= max_travel` if set), `∀s` some pair collides (`overlap > hit_vol`); **continue sweeping past `max_travel`** to the end of `samples` so `stop_q` distinguishes `"never blocked"` (`None`) from `"blocked past limit"` (`abs(stop_q) > max_travel`).
- [ ] **Step 4: Add `Mechanism` and `BoundMechanism` to `src/ulzy3d/joints/base.py`**
  - Keep `BoundJoint = BoundMechanism` alias and `verify_all()` unchanged.
  - `Mechanism` provides `part_names()`, `rest_gaps(limits)`, `collision_pairs()`, `motions(*args, **kwargs)`, `describe(motion, result) -> list[str]`, `check_invariants(limits)`, `check_slack_limit(peak_slack, motion, limits)`, `check_extra(parts, *args, results, limits, **kwargs)`, and default `check_mechanics(parts, *args, limits=DEFAULT_LIMITS, **kwargs)`.
  - Make `Joint(Mechanism)` with default 2-part `part_names() = ("a", "b")`, `collision_pairs() = [("a", "b")]`, `rest_gaps(limits) = [RestGap("a", "b", limits.min_gap, tol=1e-6, look=limits.min_gap + 1.0)]`.
  - Unmigrated subclasses continue overriding `check_mechanics(*args, **kwargs)` untouched until migrated.
- [ ] **Step 5: Re-export new symbols in `src/ulzy3d/joints/__init__.py`**.
- [ ] **Step 6: Run `uv run pytest tests/test_motion.py tests/`**. Expected: all pass, no existing behavior changed.
- [ ] **Step 7: Commit.**

---

### Task 2: Migrate `RollerBearing` to `Mechanism`

**Files:** Modify `src/ulzy3d/joints/roller.py`, `figures/soyombo_spinner/figure.py`, `tests/test_joints.py`.

- [ ] **Step 1: Switch `RollerBearing` base from `Joint` to `Mechanism`**.
- [ ] **Step 2: Implement `part_names()`, `rest_gaps(limits)`, `collision_pairs()`, `motions()`, `check_extra()`**:
  - `part_names`: `("inner", "outer", *(f"roller{k}" for k in range(self.n_rollers)))`.
  - `rest_gaps`: `inner`↔`outer`, each `roller`↔`inner`/`outer`/neighbor with `limits.min_gap, tol=1e-3, look=1.0`.
  - `motions`:
    - `spin`: `clear`, batched `pairs=[("outer", ("inner", *rollers))]`, `samples=np.arange(5.0, 360.0, 5.0)`, `hit_vol=1e-3`.
    - `pull_up` / `pull_down`: `blocked` + `(x, z_share)` dodge `slack`, `hit_vol=1e-3`, `max_travel=self.max_play`, `samples=np.arange(0.1, self.height, 0.1)`, `pairs=[("roller0", "inner"), ("roller0", "outer")]`.
    - `roller_up` / `roller_down`: `blocked` + `x` dodge `slack`, roller pushed alone, same `pairs`.
    - `lean`: `blocked` + `(x, z)` `slack`, `hit_vol=1e-3`, `max_travel=self.max_lean + 1`, `samples=range(1, 91)`, `pairs=[("roller0", ("inner", "outer"))]`.
  - Keep `_lean` as a thin wrapper over `run_motion(lean_motion, ...)` (external callers exist in `tests/test_joints.py`).
  - Keep exact error messages tested in `tests/test_joints.py` (including `"expected 18 rollers, got 17"` and `"rollers lean over 90 deg > 22 deg"`).
- [ ] **Step 3: Update all callers of `RollerBearing`** — grep for `RollerBearing`, `check_mechanics`, `verify`, `bind`, and `_lean` across `src/`, `figures/`, `checks/`, `tests/`; update `figures/soyombo_spinner/figure.py` `bind()` resolver (mapping `"body"` → `"outer"`, `"inner"`, `"roller0..N"`) and all direct callers.
- [ ] **Step 4: Compare error lists against Task 0 baseline** (including `lip=0.2, max_play=1.0`).
- [ ] **Step 5: Run `uv run pytest tests/` and `make test FIG=soyombo_spinner`**.
- [ ] **Step 6: Commit.**

---

### Task 3: Migrate `CantileverSnap` to `Joint(Mechanism)`

**Files:** Modify `src/ulzy3d/joints/snap.py`, `src/ulzy3d/clasps.py`, `tests/test_joints.py`.

- [ ] **Step 1: Implement `part_names() = ("catch", "prong")`, `rest_gaps() = []`, `collision_pairs() = [("catch", "prong")]`**.
- [ ] **Step 2: Implement `motions(...)`** taking bound `trajectory`, `squeeze_limit`, `squeeze_step`, `release_squeeze`, `release_trajectory`, `retain_offsets`:
  - `insert`: `clear` + `slack=squeezes(limit, step)`, `slack_parts=lambda sq: {"prong": prong_fn(sq)}`, `search="min"`, `hit_vol=1e-6`, `require_peak_slack=True`, `require_slack_at_end=0.0`.
  - One `blocked` motion per offset in `retain_offsets` (e.g. `f"retain_{i}"`), `hit_vol=0.05`.
  - `release`: `clear` + `slack=(rel_sq,)`, `slack_parts=...`, `hit_vol=1e-6`.
- [ ] **Step 3: Override `check_slack_limit(peak_slack, motion, limits)`** for `peak_slack <= self.deflection` and `strain(peak_slack) <= limits.pla_max_strain`.
- [ ] **Step 4: Keep `release_squeeze <= self.max_squeeze` check in `check_extra()`** (since `release` uses `search="any"`, `check_slack_limit` does not run for it). Keep `sweep_insertion` as a thin wrapper over `run_motion(...)` (called by `checks/test_every_clasp.py` and `tests/test_joints.py`).
- [ ] **Step 5: Update all callers of `CantileverSnap`** — grep for `CantileverSnap`, `check_mechanics`, `verify`, `bind`, and `sweep_insertion` across `src/`, `figures/`, `checks/`, `tests/` (including `BoxClasp`, `LatchClasp`, and `HingedSnapCuff` in `tests/test_joints.py`).
- [ ] **Step 6: Compare error lists against Task 0 baseline; run `uv run pytest tests/`, `make test FIG=bracelet_meander`, and `make test FIG=bracelet_spiral`**.
- [ ] **Step 7: Commit.**

---

### Task 4: Migrate `PlanetaryGears` to `Mechanism`

**Files:** Modify `src/ulzy3d/joints/planetary.py`, `figures/soyombo_gear/model.py`, `tests/test_joints.py`.

- [ ] **Step 1: Switch `PlanetaryGears` base from `Joint` to `Mechanism`**.
- [ ] **Step 2: Implement `part_names`, `rest_gaps`, `collision_pairs`, `motions`**:
  - `tooth_mesh`: `clear`, `hit_vol=1e-3`, `pairs=[("planet0", "hub"), ("planet0", "ring")]` (excludes stationary planets).
  - `ring_turn`: `clear`, batched `pairs=[("ring", ("hub", *planets))]`, `hit_vol=1e-3`.
  - `pull_up` / `pull_down` and `planet_up` / `planet_down`: `blocked` + planet dodge `slack`, `hit_vol=0.02`, `pairs=[("planet0", "hub"), ("planet0", "ring")]`.
  - Preserve `"expected 6 planets, got 5"` error wording.
- [ ] **Step 3: Update all callers of `PlanetaryGears`** — grep for `PlanetaryGears`, `check_mechanics`, `verify`, and `bind` across `src/`, `figures/`, `checks/`, `tests/` (including `verify` calls in `tests/test_joints.py`).
- [ ] **Step 4: Compare error lists against Task 0 baseline; run `uv run pytest tests/` and `make test FIG=soyombo_gear`**.
- [ ] **Step 5: Commit.**

---

### Task 5: Migrate `BayonetSocket` to `Mechanism`

**Files:** Modify `src/ulzy3d/joints/bayonet.py`, `figures/soyombo_ball/figure.py`, `tests/test_joints.py`.

- [ ] **Step 1: Switch `BayonetSocket` base from `Joint` to `Mechanism`**.
- [ ] **Step 2: Implement `part_names = ("ball", "body", "cap")`, `rest_gaps() = []`**:
  - Document and enforce that `parts["ball"]` arrives **seated at the socket centre**.
- [ ] **Step 3: Implement `motions()`**:
  - `cap_insert`: `clear`, `hit_vol=1e-3`.
  - One `ball_pull` (`blocked`, `hit_vol=1e-3`) **per** tilt (all 7 tilts).
- [ ] **Step 4: Keep in `check_extra()`**: `cap_twist` (against `body - bumps`), ball-to-ring `min_gap` over sampled orientations, ball insertion path, lug-past-bump click check, closed cap turn-on / lift-off retention (preserving `"bumps press on the closed cap"`).
- [ ] **Step 5: Update all callers of `BayonetSocket`** — grep for `BayonetSocket`, `check_mechanics`, `verify`, and `bind` across `src/`, `figures/`, `checks/`, `tests/` (translating `ball` to socket centre in `figures/soyombo_ball/figure.py` `bind()`, and updating `verify` calls in `tests/test_joints.py`).
- [ ] **Step 6: Compare error lists against Task 0 baseline; run `uv run pytest tests/` and `make test FIG=soyombo_ball`**.
- [ ] **Step 7: Commit.**

---

### Task 6: Migrate `ScrewSlideJoint` to `Mechanism`

**Files:** Modify `src/ulzy3d/joints/screw.py`, `src/ulzy3d/fidget.py`, `tests/test_joints.py`.

- [ ] **Step 1: Switch `ScrewSlideJoint` base from `Joint` to `Mechanism`**.
- [ ] **Step 2: Implement `part_names = ("wedge0", ..., f"wedge{n-1}")` and `rest_gaps`** with `max(limits.min_gap, self.gap - 0.05), tol=1e-3, look=self.gap + 0.6`.
- [ ] **Step 3: Implement `motions()`**:
  - `slide`: `clear`, `hit_vol=1e-3`.
  - One `past_stop` (`blocked`, `hit_vol=1e-3`, `0.5 mm` steps) **per** wedge `k` and direction, with `pairs=[("wedge{k}", "wedge{(k+1)%N}")]`, so each gets its own `stop_q` in `results`.
- [ ] **Step 4: Keep in `check_extra(..., results=results)`**: radial capture (`1.0`), stop giving way to seam play (`0.5`, reusing `stop_q` from `results`), dovetail still hooked (`5.0`, reusing `stop_q`), mesh genus. Keep `slide_limit` as a thin wrapper over `run_motion(...)` (called by `figures/soyombo_twist/test_soyombo_twist.py`).
- [ ] **Step 5: Update all callers of `ScrewSlideJoint`** — grep for `ScrewSlideJoint`, `check_mechanics`, `verify`, `bind`, and `slide_limit` across `src/`, `figures/`, `checks/`, `tests/`.
- [ ] **Step 6: Compare error lists against Task 0 baseline; run `uv run pytest tests/` and `make test FIG=soyombo_twist`**.
- [ ] **Step 7: Commit.**

---

### Task 7: Migrate `RevoluteHinge` and `TBarJoint` to `Joint(Mechanism)`

**Files:** Modify `src/ulzy3d/joints/hinge.py`, `src/ulzy3d/joints/tbar.py`, `src/ulzy3d/chain.py`, `src/ulzy3d/clasps.py`, `tests/test_joints.py`.

- [ ] **Step 1: Migrate `RevoluteHinge`**:
  - `rest_gaps`: `[RestGap("a", "b", limits.min_gap, tol=1e-6, look=limits.min_gap + 1.0)]`.
  - `motions(axis_x, max_angle)`: `swing` (`clear`, `hit_vol=1e-6`).
  - `check_extra`: `x`/`y`/`z` capture checks (`0.01`, so a pinless hinge fails).
  - Update all callers of `RevoluteHinge` (grep `src/`, `figures/`, `checks/`, `tests/`, including `src/ulzy3d/chain.py`, `HingedSnapCuff`, and `verify` calls in `tests/test_joints.py`).
- [ ] **Step 2: Migrate `TBarJoint`**:
  - `rest_gaps`: `[]` (touches at 0 mm).
  - `motions`: `drop_in` (`clear`, `hit_vol=1e-6`), `pull` (`blocked`, `hit_vol=0.05`).
  - `check_extra`: roof escape (`0.05`), fingertip release window (`1e-6`, using `x_mouth_closed`).
  - Update all callers of `TBarJoint` (grep `src/`, `figures/`, `checks/`, `tests/`, including `ToggleClasp` and `verify` calls in `tests/test_joints.py`).
- [ ] **Step 3: Compare error lists against Task 0 baseline; run `uv run pytest tests/` and `make test FIG="bracelet_meander bracelet_meander_negative bracelet_spiral"`**.
- [ ] **Step 4: Commit.**

---

### Task 8: Migrate `ScrewLattice` to `Joint(Mechanism)` and run full suite

**Files:** Modify `src/ulzy3d/joints/lattice.py`, `src/ulzy3d/ball/figure.py`, `figures/naslakh_ball_twist/design.py`, `tests/test_ball.py`.

- [ ] **Step 1: Migrate `ScrewLattice`**:
  - `part_names`: `("inner", "outer")`.
  - `rest_gaps`: `[RestGap("inner", "outer", self.gap, tol=0.01, look=self.gap + 0.05)]`.
  - `motions`: `slide` (`clear`, overlap only, `hit_vol=1e-3`).
  - `check_extra`: full gap held throughout the slide (`min_gap`), final parting distance, 2D strip widths (`narrow(sections)`).
- [ ] **Step 2: Update all callers of `ScrewLattice`** — grep for `ScrewLattice`, `check_mechanics`, `verify`, and `bind` across `src/`, `figures/`, `checks/`, `tests/` (including `src/ulzy3d/ball/figure.py`, `figures/naslakh_ball_twist/design.py`, and `tests/test_ball.py`).
- [ ] **Step 3: Compare error lists against Task 0 baseline; run `uv run pytest tests/` and `make test FIG=naslakh_ball_twist`**.
- [ ] **Step 4: Run `make test-all`** (only full suite run; wait for any other run to finish first).
- [ ] **Step 5: Commit.**

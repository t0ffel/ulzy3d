# Mechanisms, motions, and joints: design

Status: draft.

## Intent

`ulzy3d`'s [Joint](../../../src/ulzy3d/joints/base.py) currently does double duty: pairwise seams (`RevoluteHinge`, `TBarJoint`, `CantileverSnap`, `ScrewSlideJoint`, `ScrewLattice`) and whole multi-part assemblies (`RollerBearing`, `PlanetaryGears`, `BayonetSocket`). Each multi-part class invents its own `build()` shape, motion helpers (`ring_turn`, `rolled`, `slid`), and verification loops (`decompose`, `min_gap`, collision sweeps, `_escape`, `_lean`).

This spec introduces a small, analytic `Mechanism` abstraction with first-class `Motion` paths and optional compliant/internal state (so `CantileverSnap` fits directly alongside rigid mechanisms), and makes `Joint` a two-part specialization of `Mechanism`.

## Goals

1. One uniform model for parts moving against each other: named parts, explicit rest-clearance rules, collision pairs/groups, and named `Motion` paths with exact quantifier semantics (`"clear"` vs `"blocked"`).
2. One unified **slack** concept covering both compliant flexing (`CantileverSnap` prong squeeze) and multi-body dodging (`RollerBearing` / `PlanetaryGears` escape checks).
3. Move multi-part assemblies (`RollerBearing`, `PlanetaryGears`, `BayonetSocket`, `ScrewSlideJoint`) onto `Mechanism`, and keep `Joint(Mechanism)` as the 2-part specialization so all checks share one base contract.
4. Extract the short repeated loops (connectivity, rest gaps, batched trajectory sweeps, and `clear`/`blocked` slack search) into one shared helper, while leaving genuinely mechanism-specific checks (continuous `min_gap`, `narrow()`, genus, release window, bayonet click) in `check_extra()`.
5. Keep `Piece` compatibility and avoid breaking existing figures during migration.

## Non-goals

- A numerical constraint solver (CadQuery-style mate optimization) or physics engine (MuJoCo/URDF). Nominal working motions in `ulzy3d` are closed-form, and loose-part dodging/escape checks sample discrete slack grids.
- Moving print layout, filament colors, or slicer support rules off `Piece`.
- Redesigning `Chain` or `TwistFidget` internals beyond adapting their `joints()` / `mechanisms()` bindings.
- Animation/video export in `ulzy3d render` (this spec enables posing via `Motion.pose(parts, q, slack=None)`, but CLI flags are a follow-up).

## Concepts

### 1. `Mechanism` (base)

A `Mechanism` describes a set of named rigid (or compliantly flexing) parts that move together by a known analytic pose law, plus closed-form print invariants and motion-based mechanical checks.

```python
Parts = Mapping[str, Manifold]
Slack = Any                                            # e.g. float squeeze, or (x, z_share, spin) dodge
SlackBuilder = Callable[[Slack], dict[str, Manifold]]  # expensive unposed rebuilds, cacheable by Slack alone
PoseFn = Callable[[Parts, float, Slack], dict[str, Manifold]] # cheap rigid transform of already-built Parts
```

Core contract:
- `part_names() -> tuple[str, ...]` — canonical names of the moving bodies (e.g. `("inner", "outer", "roller0", ...)` or `("a", "b")`).
- `rest_gaps(limits: PrintLimits = DEFAULT_LIMITS) -> list[tuple[str, str, float, float, float]]` (or a small `RestGap(a, b, required, tol=1e-3, look=1.0)` dataclass) — pairs that must stay separated at rest, **each with its own required minimum gap, tolerance `tol`, and `min_gap` search distance `look`**. Examples: `max(limits.min_gap, self.gap - 0.05)` with `tol=1e-3, look=self.gap + 0.6` for `ScrewSlideJoint`; `self.gap` with `tol=0.01, look=self.gap + 0.05` for `ScrewLattice` (not the inherited `limits.min_gap`); `tol=1e-6` for `RevoluteHinge`; `[]` for parts that touch by design like closed clasps or `cap`/`body` in `BayonetSocket`.
- `collision_pairs() -> list[tuple[str, str]]` — pairs of part names that must not interpenetrate during motion (may include pairs that touch at rest, like `cap`/`body` or `catch`/`prong`).
- `motions(*args, **kwargs) -> list[Motion]` — returns the named paths to verify for a given bound placement. Multi-part mechanisms with fixed local origins (`RollerBearing`, `PlanetaryGears`, `BayonetSocket`) ignore extra args; reusable joints bound at multiple placements (`RevoluteHinge` with `axis_x` / `max_angle`, `CantileverSnap` with `trajectory` from `x_end`) build their `Motion`s from those bound parameters.
- `check_invariants(limits: PrintLimits = DEFAULT_LIMITS) -> list[str]` — closed-form geometry, wall, clearance, overhang, and strain checks (no 3D sweep).
- `check_mechanics(parts: Parts, *args, limits: PrintLimits = DEFAULT_LIMITS, **kwargs) -> list[str]` — runs the standard checks below. Any `slack_parts` builder lives on its `Motion`.
- `bind(name: str = "", resolve: Callable[[], tuple[tuple, dict]] | None = None, ...) -> BoundMechanism` — same lazy-resolution pattern as `BoundJoint` today.

### 2. `Motion` and `slack`

A `Motion` is one named path parameterized by a scalar driver `q`, optionally paired with hidden **slack** coordinates `s` that the parts are free to take on their own (flexing a prong inward, or shifting/rotating a roller or planet inside its clearance).

```python
MotionKind = Literal["clear", "blocked"]
PartRef = str | tuple[str, ...]
CollisionPair = tuple[PartRef, PartRef]

@dataclass(frozen=True)
class Motion:
    name: str
    samples: Sequence[float]
    pose: PoseFn                              # cheap rigid transform (sees both q and slack s)
    kind: MotionKind = "clear"
    pairs: Sequence[CollisionPair] | None = None  # defaults to mechanism.collision_pairs()
    hit_vol: float = 1e-3                     # mm^3 overlap threshold (1e-6..5.0 across joints)
    max_travel: float | None = None           # for "blocked": must collide at or before abs(q) <= max_travel
    slack: Sequence[Slack] = ()               # hidden coordinates s to search (empty = rigid / single state)
    slack_parts: SlackBuilder | None = None   # optional unposed rebuilds, cacheable by s alone
    require_slack_at_end: float | None = None # for search="min": rest state required at final q (e.g. 0.0)
    require_peak_slack: bool = False          # for search="min": must actually use nonzero slack (> 0)
    search: Literal["any", "min"] = "any"     # "any" short-circuits; "min" requires float slack (ordered)
```

```python
@dataclass(frozen=True)
class MotionResult:
    """Outcome of running one Motion sweep (keyed by unique motion.name in `results`)."""
    name: str
    kind: MotionKind
    ok: bool
    stop_q: float | None = None                        # for "blocked": first q where all slack collided
    fail_q: float | None = None                        # for "clear": first q that collided (or got stuck)
    overlap_vol: float | None = None                   # overlap volume (mm^3) at fail_q / stop_q
    profile: tuple[tuple[float, float | None], ...] = ()  # for search="min": (q, min_needed_slack)
    peak_slack: float | None = None                    # for search="min": max needed slack across q
```

Motion names returned by `motions()` **must be unique**; the runner raises a `ValueError` on duplicates before populating `results: dict[str, MotionResult]`. `run_motion(motion, parts, default_pairs)` returns a `MotionResult`, and raises `ValueError` if `motion.kind == "blocked"` with non-empty `motion.slack` and `motion.pairs is None`.

Errors for a failing `MotionResult` are formatted by one hook on `Mechanism`:
```python
def describe(self, motion: Motion, result: MotionResult) -> list[str]: ...
```
The default implementation formats clear/blocked/limit errors using `result.fail_q`, `result.stop_q`, and `result.overlap_vol`; subclasses override it when tests expect exact wording (e.g. `"jams when turned 30 deg"`, `"rollers lean over 90 deg > 22 deg"`).

`"clear"` and `"blocked"` are exact logical duals:

- **`"clear"`** (working motion or assembly path — spinning a bearing, rolling gears, sliding along a screw, closing a snap, releasing a squeezed snap):
  - Quantifier: **∀ `q` ∈ `samples`, ∃ `s` ∈ `slack`: no pair in `motion.pairs` (default `collision_pairs()`) collides (`overlap <= motion.hit_vol`).**
  - With empty `slack`, simply checks that the rigid pose is collision-free at every `q`.
  - With `search="min"` (e.g. `CantileverSnap` insertion), records `[(q, min_s)]`, checks no `q` is stuck (`min_s is None`), checks `require_peak_slack` and `require_slack_at_end`, and passes `peak_s` to `check_slack_limit(...)`.
- **`"blocked"`** (retention / stop / escape test — pulling a race/hub out while rollers/planets dodge, pulling a wedge past its stop, pulling a closed snap along one direction):
  - Quantifier: **∃ `q` ∈ `samples` (with `abs(q) <= max_travel` if set), ∀ `s` ∈ `slack`: at least one pair in `motion.pairs` (default `collision_pairs()`) collides (`overlap > motion.hit_vol`).**
  - When `max_travel` is set, the runner **keeps sweeping past `max_travel` to the end of `samples`** so it can distinguish *"falls out / escapes completely"* (never blocked in `samples`) from *"slides/leans too far"* (blocked at some `q` with `abs(q) > max_travel`). For example, `RollerBearing.lean` keeps `samples = range(1, 91)` and `max_travel = max_lean + 1` so barrels are still reported leaning 90°.
  - With empty `slack`, checks a pure 1D rigid stop.
  - With non-empty `slack` (e.g. `(x, z_share, spin)` dodges), short-circuits on the first surviving dodge `s` and only reports the mechanism blocked once **no** dodge avoids collision.
  - **Subset / symmetry trap (applies to both `"clear"` and `"blocked"`):** whenever a motion moves only a subset of parts by symmetry, `motion.pairs` **must** exclude stationary siblings. Examples:
    - `RollerBearing` / `PlanetaryGears` pull motions: only `roller0` / `planet0` dodges, so default `collision_pairs()` hits stationary siblings and falsely passes as `"blocked"`.
    - `PlanetaryGears.tooth_mesh` (`clear`): only `planet0` rolls, so default `collision_pairs()` hits stationary `planet1` and falsely fails a good gear set.
    - `ScrewSlideJoint.past_stop` (`blocked`): only wedge `k` moves against `k + 1`; default pairs would count hitting `k - 1` as the stop.

### Performance: batched collision groups

Pairwise checks over all `collision_pairs()` are fine for 2–3 parts, but too slow for many-body sweeps (e.g. `RollerBearing` spin: `0.39 s` batched vs `2.65 s` over 55 pairs, and the solver runs these checks repeatedly).

`Motion` therefore allows a `pairs` entry (`CollisionPair`) to be either:
- a single pair `("a", "b")`, or
- two groups `(("outer",), ("inner", "roller0", ...))`, where each side is unioned with `Manifold.batch_boolean(..., OpType.Add)`.

To keep caching automatic and safe, **`pose` returns the same `Manifold` object identity for unmoved parts**. Each group keeps a single-slot cache `(prev_members, union)` holding strong references to the previous member objects and checking `all(a is b for a, b in zip(prev_members, members))`. Never key by `id()` alone: Python recycles `id()`s as soon as a freed pose is garbage-collected, which can silently serve a stale union and miss a jam.

### 3. Building slack vs posing `(q, s)`

Expensive geometry rebuilds and cheap rigid posing are kept separate:

- **`slack_parts(s) -> dict[str, Manifold]`** (optional) produces *unposed* part overrides that depend **only** on `s` (merged over rest `parts`). This is cached across all `q` samples — e.g. `CantileverSnap`'s `lambda sq: {"prong": self.end(x_end, squeeze=sq)}`.
- **`pose(parts: Parts, q: float, slack: Slack = None) -> dict[str, Manifold]`** is always a cheap rigid transform over already-built solids, and receives **both `q` and `slack`** so coupled slack coordinates like `RollerBearing._escape`'s `z = way * q * z_share` can be expressed directly.

Because rebuilding (`slack_parts(s)`) is separate from transforming (`pose(built, q, s)`), the runner still caches `cache[s] = {**parts, **slack_parts(s)}` for compliant rebuilds while supporting `q`-dependent dodges without losing expressiveness.

One hook on `Mechanism` handles domain-specific limits on the winning slack:
```python
def check_slack_limit(self, peak_slack: Slack, motion: Motion, limits: PrintLimits) -> list[str]:
    return []
```
`CantileverSnap` overrides this to check `peak_slack <= self.deflection` and `strain(peak_slack) <= limits.pla_max_strain`.

### 4. `Joint(Mechanism)`

`Joint` is the two-part specialization of `Mechanism`:

```python
class Joint(Mechanism):
    """A two-part Mechanism: parts named 'a' and 'b' (or overridden names)."""

    def part_names(self) -> tuple[str, str]:
        return ("a", "b")

    def collision_pairs(self) -> list[tuple[str, str]]:
        return [("a", "b")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return [RestGap("a", "b", limits.min_gap, tol=1e-6, look=limits.min_gap + 1.0)]  # override with [] for touching clasps, or self.gap for ScrewLattice
```

It keeps a small helper so 2-part callers don't have to wrap dicts by hand when binding.

## Shared verification pipeline

`Mechanism.check_mechanics(parts, *args, limits=DEFAULT_LIMITS, **kwargs)` runs four steps in order:

1. **Part names & connectivity**: check `missing = set(self.part_names()) - set(parts)` and `extra = set(parts) - set(self.part_names())` (return errors immediately if either is non-empty, avoiding `KeyError` or silently ignored parts), then check every named part satisfies `len(m.decompose()) == 1`.
2. **Rest clearances**: for every `g` in `self.rest_gaps(limits)`, `parts[g.a].min_gap(parts[g.b], g.look) >= g.required - g.tol`. (Empty list for mechanisms whose parts touch at rest.)
3. **Motion sweeps**: evaluate every `Motion` in `self.motions(*args, **kwargs)` according to its `kind` (`"clear"` = `∀q ∃s`, `"blocked"` = `∃q ∀s`). When `slack` is non-empty, the runner caches `slack_parts(s)` per slack value `s` (when supplied), calls `pose(built, q, s)` for each `q`, and invokes `check_slack_limit(...)` on any `search="min"` peak.
4. **Extra check hook**: `self.check_extra(parts, *args, results=results, limits=limits, **kwargs)` for non-collision checks (e.g. `ScrewLattice`'s continuous `min_gap` and `narrow(sections)`, `ScrewSlideJoint`'s genus, `TBarJoint`'s release window using `x_mouth_closed`). `results: Mapping[str, MotionResult]` maps each unique motion name to its `MotionResult`, so `check_extra` reuses what the sweep already found (e.g. `ScrewSlideJoint`'s stop position from `past_stop`) instead of re-sweeping.

All checks live in one small helper module (e.g. `src/ulzy3d/joints/motion.py`) with zero CAD kernel assumptions beyond `manifold3d`'s `^`, `.volume()`, `.decompose()`, and `.min_gap()`.

## Mapping existing classes

**Invariant:** no existing check is dropped during migration. Every check that is not a 1D `Motion` sweep stays verbatim in `check_extra()` until it has a verified equivalent.

| Existing class | New base | `part_names` | `rest_gaps` | `motions` | Kept in `check_extra` |
|---|---|---|---|---|---|
| `RollerBearing` | `Mechanism` | `inner`, `outer`, `roller0..N` | `inner`↔`outer`, each `roller`↔`inner`/`outer`/neighbor (`limits.min_gap`, `tol=1e-3`, `look=1.0`) | `spin` (`clear`, batched, `hit_vol=1e-3`), `pull_up`/`pull_down` (`blocked` + dodge `slack`, `hit_vol=1e-3`, `pairs=[("roller0", "inner"), ("roller0", "outer")]`), `roller_up`/`roller_down` (`blocked` + dodge `slack`, `hit_vol=1e-3`, roller pushed alone, same `pairs`), `lean` (`blocked` + `(x, z)` `slack`, `hit_vol=1e-3`, `max_travel=max_lean + 1`, `pairs=[("roller0", ("inner", "outer"))]`) | — |
| `PlanetaryGears` | `Mechanism` | `hub`, `ring`, `planet0..N` | `hub`↔`ring`, each `planet`↔`hub`/`ring`/neighbor (`limits.min_gap`, `tol=1e-3`, `look=1.0`) | `tooth_mesh` (`clear`, `hit_vol=1e-3`, `pairs=[("planet0", "hub"), ("planet0", "ring")]`), `ring_turn` (`clear`, batched, `hit_vol=1e-3`), `pull_up`/`pull_down` (`blocked` + planet dodge `slack`, `hit_vol=0.02`, `pairs=[("planet0", "hub"), ("planet0", "ring")]`), `planet_up`/`planet_down` (`blocked` + planet dodge `slack`, `hit_vol=0.02`, planet pushed alone, same `pairs`) | — |
| `BayonetSocket` | `Mechanism` | `ball`, `body`, `cap` (**`parts["ball"]` arrives seated at the socket centre**, so `rest_gaps` and `ball_pull` match the assembled state; callers passing an origin-centred ball translate it in `bind()`) | `[]` (`ball`↔`body`/`cap` checked over sampled orientations in `check_extra`; `cap`↔`body` touches at rest) | `cap_insert` (`clear`, `hit_vol=1e-3`), one `ball_pull` (`blocked`, `hit_vol=1e-3`) **per** tilt (all 7 tilts) | `cap_twist` (needs `body - bumps`, not a named part), ball-to-ring `min_gap` over sampled orientations, ball insertion path, lug-past-bump click check, closed cap turn-on / lift-off retention |
| `RevoluteHinge` | `Joint` | `pin`, `knuckle` (or `a`, `b`) | `[RestGap("a", "b", limits.min_gap, tol=1e-6, look=limits.min_gap + 1.0)]` | `swing` (`clear`, `hit_vol=1e-6`) | `x`/`y`/`z` capture checks (`0.01`, so a pinless hinge fails) |
| `TBarJoint` | `Joint` | `bar`, `pocket` | `[]` (touches at 0 mm) | `drop_in` (`clear`, `hit_vol=1e-6`), `pull` (`blocked`, `hit_vol=0.05`) | roof escape check (`0.05`), fingertip release window check (`1e-6`) |
| `ScrewLattice` | `Joint` | `inner`, `outer` | `[RestGap("inner", "outer", self.gap, tol=0.01, look=self.gap + 0.05)]` | `slide` (`clear`, overlap only, `hit_vol=1e-3`) | full gap held throughout the slide (`min_gap`), final parting distance, 2D strip widths (`narrow()`) |
| `ScrewSlideJoint` | `Mechanism` | `wedge0..N` | adjacent `wedge{k}`↔`wedge{(k+1)%N}` (`max(limits.min_gap, self.gap - 0.05)`, `tol=1e-3`, `look=self.gap + 0.6`) | `slide` (`clear`, `hit_vol=1e-3`), one `past_stop` (`blocked`, `hit_vol=1e-3`, `0.5 mm` steps) **per** wedge `k` and direction (`pairs=[("wedge{k}", "wedge{(k+1)%N}")]`, so each gets its own `stop_q` in `results`) | radial capture (`1.0`), stop giving way to seam play (`0.5`), dovetail still hooked (`5.0`), mesh genus |
| `CantileverSnap` | `Joint` | `catch`, `prong` | `[]` (touches at 0 mm) | `insert` (`clear` + squeeze `slack`, `search="min"`, `hit_vol=1e-6`), one `blocked` motion (`hit_vol=0.05`) **per** retention offset/direction (never collapsed into one `retain`), `release` (`clear` + `slack=(release_squeeze,)`, `hit_vol=1e-6`) | overrides `check_slack_limit` for deflection/strain; explicit `release_squeeze <= max_squeeze` check (since `release` uses `search="any"`, `check_slack_limit` does not run for it) |

## Compatibility & migration plan

Keep `BoundJoint` and `verify_all()` working throughout so figures and CI never break mid-refactor:

1. **Build `Motion`, `Mechanism`, `BoundMechanism` (aliased with `BoundJoint`)** in `src/ulzy3d/joints/motion.py` and `base.py`, validated immediately against **`RollerBearing`** (multi-part, batched `clear`, dodging `blocked`, `lean`) and **`CantileverSnap`** (2-part compliant, `slack_parts`, `search="min"`, per-direction `blocked`, `check_slack_limit`) — not toy mechanisms. Those two exercise every hard requirement of the interface.
2. **Make `Joint(Mechanism)`** with an explicit transition adapter: unmigrated subclasses keep their existing `check_mechanics(*args, **kwargs)` override (positional callers such as `hinge.check_mechanics(part_a, part_b, axis_x)` and `verify_all()` continue working unchanged). When a class migrates, update **both** its `bind()` resolver **and** all direct callers (e.g. `figures/naslakh_ball_twist/design.py` and tests under `tests/`) in the same commit.
   - **Error wording:** preserve existing error messages where tests match them verbatim (either via an optional message formatter on `Motion` / `Mechanism`, or keeping custom checks in `check_extra()`), and only update test assertions deliberately when a message improves.
3. **Migrate the remaining multi-part mechanisms**: `PlanetaryGears`, `BayonetSocket`. Verify `make test-all`, confirm identical meshes, **and** verify every existing negative/failure test (and add one where missing, e.g. dodging escape, pinless hinge, tight gap, negative pull) still fails for the same reason — identical meshes alone cannot catch a weakened checker.
4. **Migrate remaining 2-part / ring joints** (`RevoluteHinge`, `TBarJoint`, `ScrewLattice`, `ScrewSlideJoint`). Verify `checks/test_every_clasp.py`, bracelet tests, and `soyombo_twist` tests.
5. **Optional follow-up**: add `Piece.mechanisms()` (defaulting to `Piece.joints()`) and `--pose` support in `ulzy3d render`.

## Decisions

- **Part name mapping at `bind()` time**: binding uses an explicit mapping from `Piece` part names to `Mechanism` part names (e.g. mapping `SoyomboSpinner`'s `"body"` to `RollerBearing`'s `"outer"`), keeping `Piece` part names decoupled from `Mechanism` part names.

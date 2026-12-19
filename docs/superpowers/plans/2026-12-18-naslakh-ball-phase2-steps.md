# Naslakh ball, phase 2: the ball and its twist as steps — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ScrewBall` split into composable steps (sphere, chart, projection, screw, seam,
features, parts, figure) in `src/ulzy3d/ball/`; `ScrewBall` rebuilt as one composition of them;
`naslakh_ball_twist` composed from the steps directly; every mesh byte-identical to today's.

**Architecture:** Move code, don't rewrite it. Each `ScrewBall` method's body moves into the
step that owns it, parameterised by the objects it reads (`Sphere`, `Top`, `Screw`, `Seam`).
`Part` applies adds then cuts in call order, so compositions can reproduce today's boolean
order exactly. Golden hashes recorded in Task 1 guard every later task.

**Tech Stack:** Python 3.11+, manifold3d, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-naslakh-ball-constraints-design.md`, section
"Phase 2: the ball and its twist as steps".

## Global Constraints

- **Byte-identical meshes.** The golden hashes of Task 1 must hold after every task. Hash =
  first 16 hex chars of `sha256(vertices.tobytes() + triangles.tobytes())` of each
  `(v, t)` in `piece.parts()`, C-contiguous arrays. Naslakh today: ink `67452386babc9f46`
  (213067 vertices), ground `64ba598f56f17a1c` (193724 vertices).
- If a step cannot reproduce a hash, keep today's exact boolean expression, **including
  empty Manifolds** (`seam_groove`, `grip_cut`, `dimple_cut` are empty in the naslakh ball):
  today ink = `(ball ^ ext(ink)) + flat.ink − (groove + ring_ends + flat.cut) − grip − bev.ink`;
  ground = `((ball − ext(hole)) + flat.ground) − (groove + ring_ends + flat.cut) − band −
  dimple − bev.ground`, where the shared cut is built as `(groove + ring_ends) + flat.cut`.
- `src/ulzy3d/design/` stays geometry-free; geometry lives in `src/ulzy3d/ball/`.
- The engine imports no figure (tested); engine tests use toys.
- `solved.lock` unchanged: `{"base": {"binding": ["ground widths"], "twist": 75.0, "twist_max": 76.0}}`.
- Constants keep their values and move with their code: `SPACE` 6.0, `STEP` 0.25, `REACH` 1.0,
  `RING_END` 0.8, `GROOVE_STEPS` 12, `BEVEL_STEPS` 4, `DIMPLE_STEP` 0.4, `SWEEP_STEPS` 16,
  `SWEEP_TOL` 0.001. `ulzy3d.screwball` re-exports `RING_END`, `SWEEP_TOL` (tests import them).
- Decided in the spec: `wall_r = chart.radial(edge) + 0.5` with `edge = scale`; `seen()` takes
  the radius after the chart; the chart supplies its r = 0 limit; `Part.add` refuses additions
  outside the part's side (`(m − side).volume() > 1e-6` → `ValueError`).
- `make test-engine` after engine tasks; `make test FIG=naslakh_ball_twist` after figure tasks.

## Review Focus

1. **A hash that changes silently because a test was regenerated.** Golden values are literals
   recorded in Task 1 and never rewritten afterwards; a task that needs them changed is BLOCKED.
2. **`Part.add` with an addition that pokes outside its side** (e.g. a flat cut too wide):
   `ValueError` naming the part and the excess volume. (Task 3 test.)
3. **A Stereographic chart at r = 0 and at the edge:** finite and equal to the limit at 0,
   exact at the edge, monotone between. (Task 2 test.)
4. **`ScrewBall` attributes the engine tests read** (`sections`, `lattice`, `rate`, `low`,
   `turned`, `seen`, `ball`, `ring_ends`, `band_cut`, `seam_groove`, `dimple_cut`,
   `dimple_rim`, `grip_cut`, `flat_h`, `flat_band`, `bevels`, `assembled()`, `slid()`,
   `solids()`, `_extruded`, `supported_below`, `summary()`): all still there, delegating.
   (Task 3: the 25 tests in `tests/test_screwball.py` pass unchanged.)
5. **Figure tests that used `replace(P, ...)`** to probe variants: they build the variant
   through the design instead (`DESIGN.build(DESIGN, {**env, "sweep": 0.12})`), not by
   reaching into a `ScrewBall`. (Task 4.)

---

## File Structure

| File | Responsibility |
|---|---|
| `src/ulzy3d/ball/__init__.py` | re-exports |
| `src/ulzy3d/ball/sphere.py` | `Sphere` |
| `src/ulzy3d/ball/charts.py` | `Chart`, `Orthographic`, `Stereographic` |
| `src/ulzy3d/ball/screw.py` | `Screw` |
| `src/ulzy3d/ball/seam.py` | `Top`, `project`, `Seam`, `carry` |
| `src/ulzy3d/ball/features.py` | `ring_ends`, `band_cut`, `flat_band`, `bevels`, `seam_groove`, `dimple_cut`, `grip_cut` |
| `src/ulzy3d/ball/figure.py` | `Part`, `BallFigure` |
| `src/ulzy3d/screwball.py` | `ScrewBall` as a composition |
| `tests/test_ball.py` | step tests |
| `tests/test_golden.py` | engine golden hashes (toy balls) |
| `figures/naslakh_ball_twist/design.py`, `model.py`, `test_naslakh_ball_twist.py` | the figure composed from steps |

---

### Task 1: Golden hashes, before anything moves

**Files:** Create `tests/test_golden.py`; Modify `figures/naslakh_ball_twist/test_naslakh_ball_twist.py`

**Interfaces:**
- Produces: a helper defined in each of the two test files (no shared module: engine tests
  and figure tests stay apart): `mesh_hashes(piece) -> dict[str, str]` (part name → 16-hex
  hash, as Global Constraints).

- [ ] **Step 1: Record engine toy hashes.** In `tests/test_golden.py`, build these toys
  exactly as `tests/test_screwball.py` does (copy their constructors; don't import that test
  module): `TOY`, `HANDY`, `FLAT`, `SWEPT`, and the inline `grooved`, `wide`, `banded` balls.
  Compute `mesh_hashes` for each with today's code; paste the results as literals:

```python
GOLDEN = {"toy": {"ink": "...", "ground": "..."}, ...}   # recorded at <commit>, never regenerated

@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_meshes_are_todays(name):
    assert mesh_hashes(TOYS[name]) == GOLDEN[name]
```

- [ ] **Step 2: Figure golden test** in the figure's test file:

```python
def test_meshes_are_todays():
    assert mesh_hashes(P) == {"ink": "67452386babc9f46", "ground": "64ba598f56f17a1c"}
```

- [ ] **Step 3: Run** `uv run pytest tests/test_golden.py figures/naslakh_ball_twist -k todays -v` → PASS (on today's code, by construction).
- [ ] **Step 4: Run twice more in fresh processes** to confirm determinism → PASS each time.
- [ ] **Step 5: Commit** `git commit -m "Golden mesh hashes, before ScrewBall is split into steps"`

---

### Task 2: Sphere, charts, projection, screw, seam

**Files:** Create `src/ulzy3d/ball/{__init__,sphere,charts,screw,seam}.py`; Test `tests/test_ball.py`

**Interfaces:**
- Consumes: today's `ScrewBall` code (moved, not rewritten).
- Produces:
  - `@dataclass(frozen=True, eq=False) Sphere(radius: float, foot_r: float, segments: int =
    192)`: `low` (= √(R² − foot_r²)), `solid() -> Manifold` (cached; today's `ball`),
    `supported_below` (= `low`).
  - `class Chart(Protocol)`: `radial(r: ndarray, edge: float, R: float) -> ndarray` (sign mm
    → section mm, `edge` kept fixed); `seen(r: ndarray, R: float) -> ndarray`.
    `Orthographic(steep: float = 1.0)`: identity radial (ignores `edge`, `R`); `seen` = today's
    `ScrewBall.seen` with `k = steep`. `Stereographic(steep: float = 1.0)`: θ_e = asin(edge/R),
    R′ = edge / (2 tan(θ_e/2)), θ = 2 atan(r / 2R′), section r = R sin θ; `radial(0) = 0`
    (the ratio's limit at 0 is R/R′); `seen` as Orthographic.
  - `@dataclass(frozen=True, eq=False) Top(sign: CrossSection, chart: Chart, sphere: Sphere,
    scale: float)`: `edge` (= scale), `seam_r(c: float) -> float` = `chart.radial(c·scale,
    edge, R)`.
  - `project(sign, chart, sphere, scale) -> Top`.
  - `@dataclass(frozen=True, eq=False) Screw(rate: float, start: float, height: float,
    divisions: int = 120)`: `turned(z)` (deg), `extrude(cs) -> Manifold`, `slide(m, dz)`;
    classmethod `through(sphere, twist, divisions=120)`: rate = twist / 2R, start = −R − REACH,
    height = 2(R + REACH).
  - `@dataclass(frozen=True, eq=False) Seam(top, screw, gap, sweep, wall)`: cached
    `lattice` (ScrewLattice(rate, gap, wall_r = chart.radial(edge, edge, R) + 0.5, travel =
    2R + 1, wall)), `sections` (dict ink/hole/ground: today's `_unwarp` with the point radius
    passed through `chart.radial` before `seen`, then `hole` = ink ⊕ `xy_gap` (Miter), swept by
    today's `_swept` if sweep > 0, ground = circle(R) − hole), `extruded(name)`,
    `inside()` (= sphere.solid() ^ extruded("ink")), `outside()` (= sphere.solid() −
    extruded("hole")). Task 3 replaces `inside`/`outside` with `part(name)`.
  - `carry(top, screw, gap=0.2, sweep=0.0, wall=None) -> Seam`.

- [ ] **Step 1: Failing tests** in `tests/test_ball.py`:

```python
def test_seam_sections_are_screwballs(): # TOY and SWEPT built both ways
    for b in (TOY, SWEPT):
        s = carry(project(b.ink, Orthographic(b.steep), Sphere(b.radius, b.foot_r, b.segments),
                          b.inset * b.radius), Screw.through(Sphere(b.radius, b.foot_r), b.twist,
                          b.divisions), b.gap, b.sweep, b.wall)
        for k in ("ink", "hole", "ground"):
            assert s.sections[k].area() == b.sections[k].area()
            assert s.sections[k].num_vert() == b.sections[k].num_vert()
        assert s.lattice == b.lattice

def test_stereographic_keeps_the_edge_and_has_a_limit_at_the_centre():
    f = lambda r: Stereographic().radial(np.asarray(r, float), 18.81, 22.5)
    assert f([18.81])[0] == pytest.approx(18.81, abs=1e-9)
    assert np.isfinite(f([0.0])[0]) and f([0.0])[0] == 0.0
    assert f([1e-6])[0] / 1e-6 == pytest.approx(22.5 / (18.81 / (2 * math.tan(math.asin(18.81 / 22.5) / 2))), rel=1e-4)
    assert np.all(np.diff(f(np.linspace(0, 18.81, 50))) > 0)

def test_screw_through_matches_screwball():
    s = Screw.through(Sphere(12.0, 5.0), 60.0)
    assert s.rate == TOY.rate and s.turned(3.0) == TOY.turned(3.0)
```

(`TOY`, `SWEPT`: copy their constructors from `tests/test_screwball.py`. Equality on
`ScrewLattice` is dataclass equality.)

- [ ] **Step 2: Run** `uv run pytest tests/test_ball.py -v` → FAIL (ImportError)
- [ ] **Step 3: Implement** by moving bodies from `screwball.py` (copy now; Task 3 deletes the originals).
- [ ] **Step 4: Run** `uv run pytest tests/test_ball.py tests/test_golden.py -v` and `make test-engine` → PASS
- [ ] **Step 5: Commit** `git commit -m "ball: sphere, charts, projection, screw and seam as steps"`

---

### Task 3: Features, parts, figure; ScrewBall as their composition

**Files:** Create `src/ulzy3d/ball/{features,figure}.py`; Modify `src/ulzy3d/screwball.py`, `src/ulzy3d/ball/__init__.py`; Test `tests/test_ball.py`

**Interfaces:**
- Consumes: Task 2.
- Produces:
  - Features, bodies moved from the `ScrewBall` methods of the same names:
    `ring_ends(sphere, seam, ends: Sequence[tuple[float, float]]) -> Manifold` (each (inner
    seam radius in mm, ledge thickness)); `band_cut(sphere, grid, n, depth, wall_deg) ->
    Manifold`; `flat_band(sphere, seam, r_in, r_out, flat_z, notch, lip) -> dict[str,
    Manifold]` (ink, ground, cut; `flat_z` mm below centre); `flat_depth(sphere, seam, r_in,
    ring_end) -> float` (today's `flat_h` default); `bevels(sphere, seam, size) -> dict`;
    `seam_groove(sphere, seam, depth, half_width) -> Manifold`; `dimple_cut(sphere, depth,
    radius) -> Manifold`; `dimple_rim(sphere, radius) -> float`; `grip_cut(sphere, seam, r0,
    r1, r_ring, n, w, d) -> Manifold`. Each returns `Manifold()` when its size argument is 0
    or empty, as today.
  - `class Part`: `Part(name, body: Manifold, side: Manifold)`; `add(m) -> Part` (refuses
    outside `side`, Global Constraints); `cut(m) -> Part`; `solid() -> Manifold` = body, then
    each add, then each cut, in call order.
  - `Seam.part(name) -> Part`: "ink" → body `sphere.solid() ^ extruded("ink")`, side
    `extruded("ink")`; "ground" → body `sphere.solid() − extruded("hole")`, side
    `extruded("ground")`. Replaces Task 2's `inside()`/`outside()`.
  - `@dataclass(frozen=True, eq=False) BallFigure(name, sphere, top, screw, seam, parts:
    list[Part], features: dict[str, Any] = {} via field(default_factory=dict), summary_text:
    str = "")`: `loose = True`; `assembled() -> dict[str, Manifold]` (cached); `solids()`
    (part i translated up `sphere.low` and across i·(2R + SPACE)); `slid(dz)` (ground slid by
    `screw.slide`); Piece methods `part_names`, `parts`, `assembled_parts`, `joints` (today's
    `lattice.bind(name=f"{name}/screw", resolve=...)`), `summary`, `supported_below`.
  - `ScrewBall`: same fields and public attributes (Review Focus 4), now cached properties
    delegating to one internal `BallFigure` built from the steps, reproducing today's boolean
    order exactly (Global Constraints).

- [ ] **Step 1: Failing tests**

```python
def test_part_refuses_an_addition_outside_its_side():
    side = Manifold.cube((2, 2, 2))
    p = Part("p", side, side)
    with pytest.raises(ValueError, match="p"):
        p.add(Manifold.cube((3, 3, 3)))

def test_part_applies_adds_then_cuts_in_order():
    a = Manifold.cube((2, 2, 2)); b = Manifold.cube((1, 1, 1))
    assert Part("p", a, a).cut(b).add(b).solid().volume() == pytest.approx(7.0)  # adds first
```

- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement** features and figure by moving method bodies; rewrite `ScrewBall`
  as the composition. Delete the moved originals from `screwball.py`.
- [ ] **Step 4: Run** `uv run pytest tests/test_ball.py tests/test_golden.py tests/test_screwball.py -v`,
  `make test-engine`, `make test FIG=naslakh_ball_twist` → all PASS, golden hashes unchanged.
  A changed hash: restore today's exact expression per Global Constraints; never edit `GOLDEN`.
- [ ] **Step 5: Commit** `git commit -m "ball: features, parts and the figure; ScrewBall composed of them"`

---

### Task 4: The naslakh ball composed from the steps

**Files:** Modify `figures/naslakh_ball_twist/design.py`, `model.py`, `test_naslakh_ball_twist.py`

**Interfaces:**
- Consumes: Tasks 2–3.
- Produces: `design.py` without `BASE`/`ScrewBall`: `_build(d, env) -> BallFigure` composing
  the steps as the spec's "The figure, composed" block, with today's values (foot 11, inset 0.88, rings (RING_IN, 0.95), ring_end 0.8,
  hoop_end 1.2, band `ORNAMENT1[1:-1]` × 6 at 0.7 with walls ≥ 50°, flats at the ring band
  with the default depth, notch 1.2, lip 1.5, bevel 0.3, divisions 120, segments 192,
  steep 1.0) and the same boolean order as today. The "Why these values" comment block stays
  with the values. `summary_text` = today's `ScrewBall.summary()` string for this ball.
  Constraints read the figure: `fig.seam.sections`, `fig.seam.lattice`, `fig.assembled()`,
  `fig.features["band"]`, `fig.top.seam_r(...)`, `fig.sphere.radius`; names and limits
  unchanged.
- `model.py` unchanged apart from its docstring if it names `ScrewBall`.
- Figure tests: replace `P.<ScrewBall attr>` with the step objects (`P.sphere.radius`,
  `P.seam.lattice`, `P.top.scale`, …); `replace(P, x=...)` becomes a build through the design
  (`DESIGN.build(DESIGN, {**DESIGN.lock().env, ...})`) or, for non-variable fields, a local
  composition with the changed value. `test_piece_is_todays_ball` (field comparison with
  `BASE`) is removed: `test_meshes_are_todays` replaces it.

- [ ] **Step 1: Rewrite `design.py`**; run `uv run pytest figures/naslakh_ball_twist -k todays -v` → PASS
- [ ] **Step 2: Migrate the figure tests**; run `make test FIG=naslakh_ball_twist` → all PASS
- [ ] **Step 3: Run** `make solve FIG=naslakh_ball_twist` → `solved.lock` unchanged (`git diff --exit-code`)
- [ ] **Step 4: Commit** `git commit -m "Naslakh ball: composed from the ball's steps, not ScrewBall"`

---

### Task 5: Docs

**Files:** Modify `README.md`, `docs/superpowers/specs/2026-12-18-naslakh-ball-constraints-design.md`, `src/ulzy3d/screwball.py` docstring

- [ ] **Step 1:** README Layout: add `ball/` with one line per module (as the engine list does);
  `screwball.py` line: "ScrewBall: the steps of `ball/` composed into one class, for the
  straight sketch and the engine's tests". The naslakh paragraph unchanged.
- [ ] **Step 2:** Spec "Phases": phase 2 done; note the golden hashes as the acceptance met.
- [ ] **Step 3:** `make test-all` → PASS
- [ ] **Step 4: Commit** `git commit -m "Docs: the ball's steps"`

---

## Self-review notes

- Spec coverage: steps table (Tasks 2–3), decided items (wall_r, seen after chart, r = 0 limit:
  Task 2; golden net: Task 1; M2 enforced: Task 3), the figure composed (Task 4), variant B as
  a chart swap (Stereographic in Task 2; building it waits on the user).
- Risks: byte-identity under refactor (Global Constraints give the exact expressions); the
  figure test migration is the largest edit (Task 4).

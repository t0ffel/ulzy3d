# Naslakh ball as constraints — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `naslakh_ball_twist` defined as variables, constraints and an objective in
`figures/naslakh_ball_twist/design.py`; a solver sets its twist; the result is pinned in a lock
file; a stereographic variant can be solved and built for comparison.

**Architecture:** A small engine package `ulzy3d.design` (variables, constraints, one-variable
solver, lock file) plus a declarative ball layer (`Sphere`, projections, `Screw`, seam, `Part`,
`Joint`) that only records intent. `ScrewBall.from_design` turns the record into today's
`ScrewBall`, which still makes all geometry. Constraints are tiered: algebra and section tiers
drive the solver (no 3D); the mesh tier runs in tests.

**Tech Stack:** Python 3.11+, manifold3d, numpy, pytest, `tomllib` (read) for the lock.

**Spec:** `docs/superpowers/specs/2026-12-18-naslakh-ball-constraints-design.md`

## Global Constraints

- No new dependencies. Geometry stays in `ScrewBall`; `ulzy3d.design` makes none of its own.
- The engine imports no figure; figures import the engine, never each other (README rule, tested).
- Today's ball must not change unless the user agrees: R 22.5, twist 75.0, inset 0.88,
  wall 1.6, gap 0.2, sweep 0.1, foot_r 11.0, ring_out 0.95, hoop_end 1.2, band
  `ORNAMENT1[1:-1]` × 6 at depth 0.7, flats (RING_IN, 0.95), notch 1.2, bevel 0.3.
- The free variable is **`twist`, degrees over the ball's height** (`ScrewBall.twist`), not the spec's
  `rate`: same thing (rate = twist / 2R), and the lock stays readable. Solved values are
  rounded down to whole degrees for a maximum, and up to the step for a minimum.
- Measured today: `narrow` passes at 75°, fails at 78° (ground) and at 80° (both), 0.25 s a
  check. If the solver's twist is not 75, **stop and ask the user** before writing it to the lock.
- Every chosen value carries `why=`; `model.py`'s comment history is removed once each reason
  lives in a `why`.
- Run `make test FIG=naslakh_ball_twist` before each commit that touches the figure;
  `make test-engine` for engine-only tasks.

## Review Focus

1. **Bisection assumes feasibility only gets worse as twist grows.** If a check passes again at
   a higher value, bisection returns a wrong edge. Expected: `solve` checks both ends and the
   result's next step, and raises `Infeasible` with the failing constraint's message otherwise.
   (Test in Task 2.)
2. **A stale lock.** Someone changes `wall` or `PrintLimits` and the lock keeps the old twist.
   Expected: the figure test re-solves the cheap tiers and fails, naming the variable and both
   values. (Test in Task 5.)
3. **A Var used in a design but missing from `Design.vars`.** Expected: `Design(...)` raises
   at construction, naming it, not a `KeyError` deep inside a solve. (Test in Task 1.)
4. **Variant B infeasible at every twist.** Estimate: with the sign's edge kept at 56.7°, the
   stereographic chart narrows the ring in plan by ×0.55 (1.98 → ~1.1 mm < 1.6). Expected:
   `solve` raises `Infeasible("ink widths: ...")` at twist 0; the comparison report says so;
   nothing crashes. (Test in Task 7.)
5. **The orthographic chart must leave today's sections exactly as they are.** Expected: identical
   area and outline count with `chart=None` and with `Orthographic()`. (Test in Task 3.)

---

## File Structure

| File | Responsibility |
|---|---|
| `src/ulzy3d/design/__init__.py` | re-exports the public names below |
| `src/ulzy3d/design/core.py` | `Var`, `Expr`, `fixed`, `free`, `Constraint`, `Measure`, tiers |
| `src/ulzy3d/design/solve.py` | `Design`, `Solution`, `maximize`, `minimize`, `Infeasible`, lock file |
| `src/ulzy3d/design/charts.py` | `Orthographic`, `Stereographic`: radial maps sign → section |
| `src/ulzy3d/design/ball.py` | `Sphere`, `Naslakh`, `project`, `soft`, `Screw`, `carry`, `Seam`, `Part`, `Joint`, `Band` |
| `src/ulzy3d/screwball.py` | + `chart`, `ring_end` fields; `seam_r()`; `from_design()` |
| `src/ulzy3d/figures.py`, `cli.py`, `Makefile` | `--variant` / `VARIANT=` |
| `figures/naslakh_ball_twist/design.py` | the figure as intent; `DESIGN`, `VARIANTS` |
| `figures/naslakh_ball_twist/solved.lock` | pinned solve results (TOML) |
| `figures/naslakh_ball_twist/model.py` | `PIECE = DESIGN.lock().piece()`, `VARIANTS` |
| `tests/test_design.py` | engine tests for core, solve, charts, ball layer |
| `figures/naslakh_ball_twist/test_naslakh_ball_twist.py` | + lock, A′, moves, connectivity |

---

### Task 1: Variables, expressions, constraints

**Files:**
- Create: `src/ulzy3d/design/__init__.py`, `src/ulzy3d/design/core.py`
- Test: `tests/test_design.py`

**Interfaces:**
- Produces:
  - `Env = Mapping[str, float]`; `Tier = Literal["algebra", "section", "mesh"]`
  - `class Expr`: `eval(env) -> float`; `+ - * /` with numbers or Exprs → `Expr`;
    `>=`, `<=` → `Constraint` (tier from the operands: "algebra" unless a `Measure` is involved);
    `vars() -> set[Var]`
  - `@dataclass(eq=False) class Var(Expr)`: `lo, hi, unit="", why="", step=None`; `name` set
    by `Design` (Task 2); `free: bool` (lo < hi)
  - `fixed(value, unit="", why="") -> Var`; `free(lo, hi, unit="", why="", step=None) -> Var`
  - `@dataclass(frozen=True) class Constraint`: `name, tier, check: Callable[[Env, Any],
    list[str]], why="", slack: Callable[[Env, Any], float] | None = None`;
    `because(why) -> Constraint`; `named(name) -> Constraint`. `check(env, built)` returns
    error strings, empty when met; `built` is `None` for "algebra", the built piece otherwise.
  - `@dataclass(frozen=True) class Measure`: `name, tier, fn: Callable[[Env, Any], float]`;
    `>=` / `<=` a number or Expr → `Constraint` with `slack`.

- [ ] **Step 1: Write the failing tests**

```python
def test_expr_evaluates_and_compares_to_a_constraint():
    R, t = fixed(22.5), free(0, 120, unit="deg")
    R.name, t.name = "R", "twist"
    e = 2 * R + 1
    assert e.eval({"R": 22.5}) == 46.0
    c = (t / (2 * R) <= 2.0).named("rate")
    assert c.tier == "algebra" and c.check({"R": 22.5, "twist": 75.0}, None) == []
    assert c.check({"R": 22.5, "twist": 99.0}, None)          # 2.2 > 2.0: an error
    assert c.slack({"R": 22.5, "twist": 45.0}, None) == pytest.approx(1.0)

def test_measure_makes_a_tiered_constraint():
    m = Measure("hoop", "section", lambda env, b: b)
    c = (m >= 3.5).because("2.5 peeled off")
    assert c.tier == "section" and c.why == "2.5 peeled off"
    assert c.check({}, 3.69) == [] and c.check({}, 3.0)

def test_fixed_is_not_free():
    assert not fixed(1.0).free and free(0, 1).free
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_design.py -v`
Expected: FAIL, `ModuleNotFoundError: ulzy3d.design`

- [ ] **Step 3: Implement `core.py` as in Interfaces; `__init__.py` re-exports it**

Error strings name the constraint and both sides: `"rate: 2.20 > 2.00"`.

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest tests/test_design.py -v` → PASS

- [ ] **Step 5: Commit** — `git commit -m "design: variables, expressions and tiered constraints"`

---

### Task 2: Design, solver, lock file

**Files:**
- Create: `src/ulzy3d/design/solve.py`; Modify: `src/ulzy3d/design/__init__.py`
- Test: `tests/test_design.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `maximize(v: Var)`, `minimize(v: Var) -> Objective` (`Objective = tuple[str, Var]`)
  - `class Infeasible(Exception)`
  - `@dataclass(frozen=True) class Design`: `name: str, vars: dict[str, Var], objective:
    Objective, build: Callable[[Design, Env], Any], constraints: list[Constraint] = [],
    parts: list = [], joints: list = [], lock_file: Path | None = None, variant: str = "base"`.
    `__post_init__` names each Var by its key and raises `ValueError` naming any Var reachable
    from `constraints`/`parts`/`joints` that is not in `vars`, and if more than one Var is free.
    With none free, `solve()` only evaluates and reports.
    `all_constraints() -> list[Constraint]`: own + each part's + each joint's.
    `solve(upto: Tier = "section") -> Solution`; `lock() -> Solution` (reads `lock_file`,
    section `[variant]`, no solving; `FileNotFoundError`/`KeyError` if missing).
  - `@dataclass(frozen=True) class Solution`: `design, env: dict[str, float], binding:
    list[str]` (errors just past the optimum), `slack: dict[str, float]`;
    `piece()` → `design.build(design, env)`; `explain() -> str`; `write_lock()` (rewrites only
    its own `[variant]` table, keeps the others).

Solve: bisect the free Var on `[lo, hi]` to its `step` (default `(hi-lo)/1000`). A value is
feasible when every constraint of tier ≤ `upto` returns no errors; `built = design.build(design,
env)` once per value, only if a non-algebra constraint is in play. Before bisecting check the
feasible end (`lo` for maximize, `hi` for minimize) and raise `Infeasible` with its errors if it
fails; after, check the result's next step is infeasible (else `Infeasible("not monotone ...")`).

Lock format:

```toml
[base]
twist = 75.0
binding = ["ground widths: piece 3 at x=... narrower than 1.60 mm somewhere"]
```

- [ ] **Step 1: Write the failing tests**

```python
def toy(**kw):
    x, cap = free(0, 10, step=0.5), fixed(6.3)
    return Design("toy", {"x": x, "cap": cap}, maximize(x), build=lambda d, env: None,
                  constraints=[(x <= cap).named("cap")], **kw)

def test_maximize_floors_to_the_step_and_names_what_binds():
    s = toy().solve()
    assert s.env["x"] == 6.0 and "cap" in s.binding[0]

def test_infeasible_at_the_feasible_end_raises():
    x = free(0, 10)
    d = Design("t", {"x": x}, maximize(x), build=lambda d, e: None,
               constraints=[(x <= -1).named("never")])
    with pytest.raises(Infeasible, match="never"):
        d.solve()

def test_not_monotone_raises():
    x = free(0, 10, step=1)
    bump = Constraint("bump", "algebra", lambda env, b: [] if env["x"] < 4 or env["x"] > 6 else ["no"])
    with pytest.raises(Infeasible, match="monotone"):
        Design("t", {"x": x}, maximize(x), build=lambda d, e: None, constraints=[bump]).solve()

def test_a_var_missing_from_vars_is_refused():
    x, y = free(0, 1), fixed(2)
    with pytest.raises(ValueError, match="not in vars"):
        Design("t", {"x": x}, maximize(x), build=lambda d, e: None, constraints=[x <= y])

def test_lock_round_trip_keeps_other_variants(tmp_path):
    f = tmp_path / "solved.lock"
    toy(lock_file=f).solve().write_lock()
    toy(lock_file=f, variant="other").solve().write_lock()
    assert toy(lock_file=f).lock().env["x"] == 6.0
    assert toy(lock_file=f, variant="other").lock().env["x"] == 6.0
```

- [ ] **Step 2: Run to see them fail** — `uv run pytest tests/test_design.py -v` → FAIL (ImportError)
- [ ] **Step 3: Implement `solve.py` as in Interfaces**
- [ ] **Step 4: Run to see them pass** — same command → PASS
- [ ] **Step 5: Commit** — `git commit -m "design: one-variable solver, explain, lock file"`

---

### Task 3: Charts, and ScrewBall reads its seams through one

**Files:**
- Create: `src/ulzy3d/design/charts.py`
- Modify: `src/ulzy3d/screwball.py` (fields; `_unwarp`; `ring_ends`, `grip_cut`, `flat_h`,
  `flat_band`, `lattice.wall_r`)
- Test: `tests/test_design.py`, `tests/test_screwball.py`

**Interfaces:**
- Produces:
  - `class Chart(Protocol)`: `radial(R: float, edge: float) -> Callable[[np.ndarray], np.ndarray]`:
    maps a sign radius in mm (sign scaled by `inset * R`) to a section radius in mm, keeping
    `edge` fixed.
  - `Orthographic()`: identity.
  - `Stereographic()`: θ_e = asin(edge / R); ρ = 2R′ tan(θ/2) with R′ = edge / (2 tan(θ_e/2));
    section radius = R sin θ.
  - `ScrewBall.chart: Chart | None = None` (None = orthographic); `ScrewBall.ring_end: float = RING_END`
    (replaces the module constant's uses inside the class).
  - `ScrewBall.seam_r(c: float) -> float`: the section radius of the sign's round seam at `c`
    (of the strokes' disc): `radial(c * inset * R)`. Every `c * self.inset * self.radius`
    in the class becomes `self.seam_r(c)`; `_unwarp` scales each point by `radial(r) / r`
    before turning it. `edge` = `max(self.rings) * inset * R`.

- [ ] **Step 1: Write the failing tests**

```python
def test_orthographic_leaves_sections_as_they_were():
    from dataclasses import replace
    P = NASLAKH        # module-level in the test: ScrewBall(...) with the Global Constraints
                       # values; engine tests never import a figure
    a, b = P.sections, replace(P, chart=Orthographic()).sections
    for k in ("ink", "ground"):
        assert a[k].area() == pytest.approx(b[k].area(), rel=1e-9)
        assert a[k].num_contour() == b[k].num_contour()

def test_stereographic_keeps_the_edge_and_the_centre_grows():
    f = Stereographic().radial(22.5, 18.81)
    assert f(np.array([18.81]))[0] == pytest.approx(18.81, abs=1e-9)
    assert f(np.array([1.0]))[0] == pytest.approx(1.29, abs=0.01)     # R / R'
    assert np.all(np.diff(f(np.linspace(0, 18.81, 50))) > 0)
```

- [ ] **Step 2: Run to see them fail** — `uv run pytest tests/test_design.py tests/test_screwball.py -v -k "orthographic or stereographic"` → FAIL
- [ ] **Step 3: Implement charts and the ScrewBall changes**
- [ ] **Step 4: Run engine and figure tests** — `make test-engine && make test FIG=naslakh_ball_twist` → all PASS (nothing moved)
- [ ] **Step 5: Commit** — `git commit -m "ScrewBall: round seams and the sign read through a chart"`

---

### Task 4: The ball layer and `ScrewBall.from_design`

**Files:**
- Create: `src/ulzy3d/design/ball.py`; Modify: `src/ulzy3d/screwball.py` (`from_design`),
  `src/ulzy3d/design/__init__.py`
- Test: `tests/test_design.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces: record classes; every argument may be a number, `Var` or `Expr`. Each maps to
  `ScrewBall` fields as below; `ScrewBall.from_design(design: Design, env: Env) -> ScrewBall`
  evaluates them, named `design.name` (plus `-{variant}` if not "base").

| Interface (spec) | ScrewBall field(s) |
|---|---|
| `Sphere(R).flat(pole=-1, radius=foot_r)` | `radius`, `foot_r` |
| `Naslakh(joined, ring_out)` → `.section()`, `.ring_out` | `ink = naslakh(joined, ring_out)` |
| `project(sign, view, onto, scale, exact=soft(steep, why))` → `Top` | `inset=scale`, `chart=view`, `steep` |
| `Top.seam(c)`, `Top.band(a, b)`, `Top.boundary("ink")` | `rings`, `flats` |
| `Screw(axis, twist)` (deg over 2R; `.rate` derived) | `twist` |
| `carry(boundary, screw, through) -> Seam`; `Seam.inside()`, `Seam.outside(gap, sweep)` | `gap`, `sweep` |
| `Part(name, body, color, stands_on, supports)` | `part_names` order: ink, ground |
| `Part.end_at(top.seam(c), ledge)` | ink: `ring_end`; ground (outermost seam): `hoop_end` |
| `Part.cut(Band(grid, periods).ground(depth), down_walls)` | `band`, `band_n`, `band_depth`, `band_wall` |
| `Part.level(band, depth=None)` (None: ledge depth, today's default) | `flats`, `flat_z` |
| `Part.notch(band, depth, above, roof=45)` | `notch`, `notch_lip` |
| `Part.bevel(at, size)` | `bevel` |
| `Part.require(*constraints)` | — (collected by `Design.all_constraints`) |
| `Part.widths() >= wall` | section: `narrow(b.sections[name], wall)`; also sets `wall` |
| `Part.hoop(at=0)` → `Measure` | section: `R - (b.seam_r(max(rings)) + b.lattice.xy_gap)` |
| `Part.behind(at_least)` → `Constraint` | section: `R - band_depth - (b.seam_r(max(rings)) + xy_gap) >= at_least` |
| `Part.connected()` | mesh: `len(b.assembled()[name].decompose()) == 1` |
| `Joint(a, b, screw, along, gap, travel)`; `.helix()` → `Measure` | section: `b.lattice.helix_deg(b.lattice.wall_r)` |
| `Joint.moves(both_ways, steps, keeps, tol, apart_by)` | mesh: `b.lattice.check_mechanics(ink, ground, sections, steps=steps)` |

Spec's `Part.add()` is left out (YAGNI): the only addition is the pull flat, made by
`level()` inside its side; Task 6 pins that (M2).

- [ ] **Step 1: Write the failing test**

```python
def test_from_design_rebuilds_todays_ball():
    old = NASLAKH             # as in Task 3
    d = today_design()        # helper in the test: the spec's interface with today's values,
                              # twist fixed at 75 (no free Var)
    new = ScrewBall.from_design(d, d.solve().env)
    for f in ("radius", "twist", "inset", "wall", "gap", "sweep", "foot_r", "rings",
              "hoop_end", "band", "band_n", "band_depth", "flats", "notch", "bevel", "steep"):
        assert getattr(new, f) == getattr(old, f), f
    assert new.sections["ground"].area() == pytest.approx(old.sections["ground"].area(), rel=1e-9)
```

- [ ] **Step 2: Run to see it fail** — `uv run pytest tests/test_design.py -v -k from_design` → FAIL
- [ ] **Step 3: Implement `ball.py` per the table and `ScrewBall.from_design`**
- [ ] **Step 4: Run to see it pass**, then `make test-engine` → PASS
- [ ] **Step 5: Commit** — `git commit -m "design: the ball layer, built by ScrewBall.from_design"`

---

### Task 5: The figure as a design: variant A, lock, model.py

**Files:**
- Create: `figures/naslakh_ball_twist/design.py`, `figures/naslakh_ball_twist/solved.lock`
- Modify: `figures/naslakh_ball_twist/model.py`, `figures/naslakh_ball_twist/test_naslakh_ball_twist.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `design.py` exports `design(view: Chart = Orthographic(), variant: str = "base",
  free_var: str = "twist") -> Design`, `DESIGN = design()`. Written as the spec's Interface section,
  with `twist = free(0, 120, unit="deg", step=1.0, why="as steep as the strips allow")`,
  `lock_file=Path(__file__).with_name("solved.lock")`, objective `maximize(twist)`, and the
  constraints: ink/ground `widths() >= wall`; `hoop(at=0) >= 3.5`; `behind(at_least=2.3)`;
  `gap >= L.min_gap`; `joint.helix() <= 35.0`; mesh tier: `ink/ground.connected()`,
  `joint.moves(both_ways=True, steps=12, keeps=gap, tol=0.01, apart_by=1.0)`.
  `model.py`: `PIECE = DESIGN.lock().piece()`, no other code, no comment history (each reason
  is a `why=`).

- [ ] **Step 1: Write the failing tests** (append to the figure's test file)

```python
from figures.naslakh_ball_twist.design import DESIGN

def test_piece_comes_from_the_lock():
    assert DESIGN.lock().env["twist"] == P.twist == 75.0

def test_lock_is_fresh():
    """Re-solved on the cheap tiers, the twist is what the lock says."""
    got, pinned = DESIGN.solve().env["twist"], DESIGN.lock().env["twist"]
    assert got == pinned, f"twist: lock {pinned}, solves to {got}: `make solve FIG=...`"

def test_twist_is_set_by_the_strip_widths():
    assert any("widths" in b for b in DESIGN.solve().binding)
```

- [ ] **Step 2: Run to see them fail** — `uv run pytest figures/naslakh_ball_twist -v -k "lock or set_by"` → FAIL
- [ ] **Step 3: Write `design.py`; run `uv run python -c "from figures.naslakh_ball_twist.design import DESIGN as D; s=D.solve(); print(s.explain())"`**
  Expected: twist 75, 76 or 77. **If not 75: stop, show `explain()` to the user and ask
  whether to pin the solved value or keep 75 (then `free(0, 120)` becomes `fixed(75.0)` with
  the user's reason, and the stale-lock test compares that).** Blocked until answered.
- [ ] **Step 4: `write_lock()`; replace `model.py`; add `make solve FIG=...`** to the Makefile:
  `uv run python -c "...design import DESIGN; s = DESIGN.solve(); print(s.explain()); s.write_lock()"`
- [ ] **Step 5: Run** — `make test FIG=naslakh_ball_twist` → PASS (old tests unchanged, new ones pass)
- [ ] **Step 6: Commit** — `git commit -m "Naslakh ball: defined by its constraints, its twist solved and locked"`

---

### Task 6: Checks the spec adds: A′, moves (M2/M3), one piece each

**Files:**
- Modify: `figures/naslakh_ball_twist/test_naslakh_ball_twist.py`

**Interfaces:**
- Consumes: `design(free_var="radius")` from Task 5: twist fixed 75, `R = free(18, 30,
  step=0.5)`, objective `minimize(R)`.

- [ ] **Step 1: Write the tests**

```python
@pytest.mark.slow
def test_the_question_turned_round_lands_on_todays_ball():
    """A′: twist fixed at 75 deg, the smallest ball that allows it."""
    assert design(free_var="radius").solve().env["R"] == pytest.approx(22.5, abs=1.0)

@pytest.mark.slow
def test_mesh_tier_constraints_hold():
    s = DESIGN.lock()
    b = s.piece()
    errs = [e for c in DESIGN.all_constraints() if c.tier == "mesh" for e in c.check(s.env, b)]
    assert not errs, errs        # moves both ways (M3), ink and ground each one piece

@pytest.mark.slow
def test_the_pull_flat_stays_on_its_own_side():
    """M2: an addition inside its part's side of the seam does not block the screw."""
    for k, sec in (("ink", P.sections["ink"]), ("ground", P.sections["ground"])):
        assert (P.flat_band[k] - P._extruded(sec)).volume() < 1e-6, k
```

- [ ] **Step 2: Run** — `uv run pytest figures/naslakh_ball_twist -v -k "turned_round or mesh_tier or own_side"`.
  Expected: PASS. If A′ misses 22.5 ± 1, or a part is not one piece, report the number or
  the pieces to the user: that is a finding about the figure, not a test to loosen.
- [ ] **Step 3: Commit** — `git commit -m "Naslakh ball: the turned question, the motion and one piece each, tested"`

---

### Task 7: Variant B, stereographic, built by name

**Files:**
- Modify: `figures/naslakh_ball_twist/design.py` (`VARIANTS`), `model.py`, `solved.lock`,
  `src/ulzy3d/figures.py`, `src/ulzy3d/cli.py`, `Makefile`, `README.md`
- Test: `figures/naslakh_ball_twist/test_naslakh_ball_twist.py`, `tests/test_figures.py`

**Interfaces:**
- Produces:
  - `design.py`: `VARIANTS = {"stereo": design(view=Stereographic(), variant="stereo")}`
  - `model.py`: `VARIANTS = {k: v.lock().piece() for k, v in design.VARIANTS.items()}` if
    solved; a variant with no lock entry is left out.
  - `figures.load(name, variant: str | None = None) -> Piece`: `VARIANTS[variant]` from the
    model; `KeyError` naming the variants on offer; checks `piece.name == f"{name}-{variant}"`.
  - `ulzy3d plate|export|render NAME --variant V`; `make figure|render FIG=... VARIANT=...`;
    output `build/NAME-V/NAME-V.3mf`.

- [ ] **Step 1: Write the failing tests**

```python
def test_stereo_variant_solves_or_says_why():
    d = VARIANTS["stereo"]
    try:
        s = d.solve()
    except Infeasible as e:
        assert "widths" in str(e)         # predicted: the ring narrows ~x0.55 in plan
    else:
        assert 0 < s.env["twist"] <= 120

def test_load_a_variant_by_name():           # tests/test_figures.py, toy folder fixture
    # give the toy figure `kit` in its model VARIANTS = {"v": <piece named "kit-v">}
    assert figures.load("kit", "v").name == "kit-v"
    with pytest.raises(KeyError, match="v"):
        figures.load("kit", "nope")
```

- [ ] **Step 2: Run to see them fail** → FAIL (ImportError / no `variant` argument)
- [ ] **Step 3: Implement `VARIANTS`, `figures.load(variant)`, `--variant`, `VARIANT=`**
- [ ] **Step 4: Solve B: `make solve FIG=naslakh_ball_twist VARIANT=stereo`**
  - Feasible: `write_lock()`, `make render FIG=naslakh_ball_twist VARIANT=stereo`, then
    `make figure ...` for a test print.
  - Infeasible (expected): no lock entry; report the binding constraint and the narrowest ring
    width to the user. Options for them: thinner `wall` for B, a wider ring, or matching the
    chart at the ring rather than the edge. Do not choose for them.
- [ ] **Step 5: Comparison** — append to the spec's Variants section a table: A vs B, max twist,
  binding constraint and where, render paths. README: one line on `VARIANT=`.
- [ ] **Step 6: Run** — `make test FIG=naslakh_ball_twist && make test-engine` → PASS
- [ ] **Step 7: Commit** — `git commit -m "Naslakh ball: a stereographic variant, solved and compared"`

---

## Self-review notes

- Spec coverage: model and interface (Tasks 4–5), moves M1 (Task 4: one `Screw` feeds seam
  and joint), M2/M3 (Task 6), M4 sweep (Global Constraints, Task 4 table), tiers (Tasks 1–2),
  lock + stale check (Tasks 2, 5), A/A′/B (Tasks 5–7), report (`explain`, Task 2),
  connectivity from Open (Tasks 5–6). Not planned, as the spec leaves them open: surface
  widths, thickness square to the seam, `inset` free.
- Deviation from spec: free var `twist` (deg) instead of `rate`; `Part.add()` omitted.

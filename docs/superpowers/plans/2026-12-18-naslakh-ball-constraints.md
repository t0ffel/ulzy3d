# Naslakh ball as constraints — Implementation Plan (phase 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `naslakh_ball_twist` defined by variables with reasons and constraints in
`figures/naslakh_ball_twist/design.py`, built from a lock file, with its twist pinned at 75°
and the solver reporting the headroom; plus a measured answer on whether variant B is feasible.

**Architecture:** A small engine package `ulzy3d.design`: variables (fixed, free, pinned),
tiered constraints, a one-variable bisection, a JSON lock. The figure writes its constraints
directly against a built `ScrewBall` (`dataclasses.replace` of today's call). No ball
interface, no charts: those are phase 2 in the spec.

**Tech Stack:** Python 3.11+, manifold3d, numpy, pytest, `json`.

**Spec:** `docs/superpowers/specs/2026-12-18-naslakh-ball-constraints-design.md`

## Global Constraints

- No new dependencies. `ulzy3d.design` makes no geometry.
- The engine imports no figure (tested); engine tests use toy pieces, never a real figure.
- Today's ball does not change: the built `PIECE` equals today's `ScrewBall(...)` call in every
  dataclass field (`ink` compared by area).
- Variable keys: `twist` (deg over the height), `R` (mm), `inset`, `wall`, `gap`, `sweep`.
- `twist` is **pinned** at 75.0, searched 0–120, step 1. Measured: feasible 0–76, ground fails
  from 77, ink from 79; monotone (0–120 at 10° steps, and 72–80).
- Hoop: `R − (max(rings) · inset · R + xy_gap) > 3.4` (as `test_naslakh_ball_twist.py:78`).
  3.458 today; R = 22.0 gives 3.376.
- Joint rules come from `ScrewLattice.check_invariants(L)` (`max_slope_deg` 45, `min_gap`,
  `min_xy_wall`): no new limit numbers.
- `model.py` keeps exporting `RING_OUT` (the existing tests use it 6 times).
- Run `make test FIG=naslakh_ball_twist` before each commit touching the figure;
  `make test-engine` for engine tasks.

## Review Focus

1. **A pinned value that is infeasible** (someone sets `wall` 1.8): `solve()` raises
   `Infeasible` naming the failing constraints and the pinned value. (Task 2 test.)
2. **Stale lock**: constraints change, the lock doesn't. The figure test re-solves and fails,
   pointing at `make solve`. (Task 3 test.)
3. **A `Var` used but missing from `Design.vars`**: `Design(...)` raises `ValueError` naming it.
   (Task 2 test.) Lambdas read `env` by key: a wrong key is a `KeyError` at the first solve.
4. **Two searched variables** (A′ forgets to fix twist): `Design(...)` raises `ValueError`.
   (Task 2 test.)
5. **Lock file missing, or without the variant**: `lock()` raises with the path and
   "make solve FIG=..." in the message. (Task 2 test.)

---

## File Structure

| File | Responsibility |
|---|---|
| `src/ulzy3d/design/__init__.py` | re-exports |
| `src/ulzy3d/design/core.py` | `Var`, `Expr`, `fixed`, `free`, `pinned`, `Constraint`, `Measure` |
| `src/ulzy3d/design/solve.py` | `Design`, `Solution`, `maximize`, `minimize`, `Infeasible`, `scan`, lock |
| `tests/test_design.py` | engine tests |
| `figures/naslakh_ball_twist/design.py` | `RING_OUT`, `BASE`, `design()`, `DESIGN` |
| `figures/naslakh_ball_twist/solved.lock` | JSON |
| `figures/naslakh_ball_twist/model.py` | `PIECE = DESIGN.lock().piece()`, `RING_OUT` |
| `figures/naslakh_ball_twist/test_naslakh_ball_twist.py` | + design tests |
| `Makefile` | `make solve FIG=...` |

---

### Task 1: Variables, expressions, constraints

**Files:** Create `src/ulzy3d/design/__init__.py`, `src/ulzy3d/design/core.py`;
Test `tests/test_design.py`

**Interfaces:**
- Produces:
  - `Env = Mapping[str, float]`; `Tier = Literal["algebra", "section", "mesh"]`;
    `TIERS = ("algebra", "section", "mesh")`, cheapest first.
  - `class Expr`: `eval(env) -> float`; `+ - * /` with numbers or Exprs → `Expr`;
    `>=`, `>`, `<=`, `<` → `Constraint` (tier "algebra"); `vars() -> set[Var]`.
  - `@dataclass(eq=False) class Var(Expr)`: `lo: float, hi: float, value: float | None,
    step: float | None, unit: str, why: str, name: str = ""` (`name` set by `Design`);
    property `searched` = lo < hi. Builders:
    `fixed(value, unit="", why="")`: lo = hi = value;
    `free(lo, hi, step=None, unit="", why="")`: value None;
    `pinned(value, lo, hi, step=None, unit="", why="")`: searched, builds at `value`.
  - `@dataclass(frozen=True) class Constraint`: `name: str, tier: Tier, check: Callable[[Env,
    Any], list[str]], why: str = "", slack: Callable[[Env, Any], float] | None = None`;
    `because(why)`, `named(name)` return copies. `check` returns errors, empty when met; its
    second argument is `None` for "algebra", the built piece otherwise.
  - `@dataclass(frozen=True) class Measure`: `name: str, tier: Tier, fn: Callable[[Env, Any],
    float]`; `>=`, `>`, `<=`, `<` a number → `Constraint` named `name`, with `slack`.

- [ ] **Step 1: Failing tests**

```python
def test_expr_constraint_with_slack():
    R, t = fixed(22.5), free(0, 120)
    R.name, t.name = "R", "twist"
    c = (t / (2 * R) <= 2.0).named("rate")
    env = {"R": 22.5, "twist": 45.0}
    assert c.tier == "algebra" and c.check(env, None) == []
    assert c.slack(env, None) == pytest.approx(1.0)
    assert c.check({"R": 22.5, "twist": 99.0}, None)

def test_measure_strict_and_tiered():
    c = (Measure("hoop", "section", lambda env, b: b) > 3.4).because("3.5 nominal")
    assert (c.name, c.tier, c.why) == ("hoop", "section", "3.5 nominal")
    assert c.check({}, 3.458) == [] and c.check({}, 3.4)
    assert c.slack({}, 3.458) == pytest.approx(0.058)

def test_kinds_of_var():
    assert not fixed(1.0).searched and free(0, 1).searched
    p = pinned(75.0, 0, 120, step=1)
    assert p.searched and p.value == 75.0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_design.py -v` → FAIL (`ModuleNotFoundError`)
- [ ] **Step 3: Implement** `core.py` per Interfaces; `__init__.py` re-exports.
- [ ] **Step 4: Run** same → PASS
- [ ] **Step 5: Commit** `git commit -m "design: variables, expressions and tiered constraints"`

---

### Task 2: Design, solve, lock

**Files:** Create `src/ulzy3d/design/solve.py`; Modify `__init__.py`; Test `tests/test_design.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `maximize(v)`, `minimize(v) -> tuple[str, Var]`; `class Infeasible(Exception)`.
  - `@dataclass(frozen=True) class Design`: `name: str; vars: dict[str, Var]; objective:
    tuple[str, Var]; build: Callable[[Design, Env], Any]; constraints: list[Constraint] =
    field(default_factory=list); lock_file: Path | None = None; variant: str = "base"`.
    `__post_init__`: names each Var by its key; `ValueError` for a Var in an `Expr` constraint
    that is not in `vars` ("not in vars"), and for more than one searched Var ("searched").
  - `Design.feasible(env, upto: Tier = "section") -> list[str]`: errors of every constraint up
    to `upto`, each `f"{name}: {error}"`; builds once, only if a non-algebra constraint applies.
  - `Design.solve(upto="section") -> Solution`:
    - nothing searched: env from values; `Infeasible` if `feasible(env)` is not empty.
    - free Var: bisect `[lo, hi]` to `step` (default `(hi − lo)/1000`) toward the objective;
      `Infeasible` if the feasible end (lo for maximize, hi for minimize) fails; result floored
      (maximize) or ceiled (minimize) to the step. Assumes monotone; does not check it.
    - pinned Var: as free, giving `headroom`; then `Infeasible` if the pinned value fails
      (message names the value and the errors); env uses the pinned value.
    - `binding`: names (not messages) of constraints failing one step past the searched edge.
  - `Design.lock() -> Solution`: reads table `variant` of `lock_file`; a missing file or table
    raises `FileNotFoundError` / `KeyError` with the path and "make solve FIG=...".
  - `@dataclass(frozen=True) class Solution`: `design; env: dict[str, float]; headroom:
    dict[str, float]; binding: list[str]; slack: dict[str, float]`. `piece()` =
    `design.build(design, env)`. `explain() -> str`: per Var its value, kind, headroom, why;
    then each constraint with its slack. `as_lock() -> dict`: searched Var's value,
    `f"{key}_max"` / `f"{key}_min"` headroom, `binding`. `write_lock()` rewrites its own table,
    keeps the others; JSON, `indent=1`, sorted keys.
  - `scan(design, values: Iterable[float], upto="section") -> list[tuple[float, list[str]]]`.

- [ ] **Step 1: Failing tests**

```python
def toy(x=None, **kw):
    x, cap = x or free(0, 10, step=0.5), fixed(6.3)
    return Design("toy", {"x": x, "cap": cap}, maximize(x), build=lambda d, env: None,
                  constraints=[(x <= cap).named("cap")], **kw)

def test_maximize_floors_and_names_what_binds():
    s = toy().solve()
    assert s.env["x"] == 6.0 and s.binding == ["cap"]

def test_pinned_builds_at_its_value_and_reports_headroom():
    s = toy(pinned(5.0, 0, 10, step=0.5)).solve()
    assert s.env["x"] == 5.0 and s.headroom == {"x_max": 6.0}

def test_pinned_infeasible_raises():
    with pytest.raises(Infeasible, match="cap"):
        toy(pinned(8.0, 0, 10, step=0.5)).solve()

def test_nothing_searched_evaluates_or_raises():
    assert toy(fixed(5.0)).solve().env["x"] == 5.0
    with pytest.raises(Infeasible, match="cap"):
        toy(fixed(7.0)).solve()

def test_two_searched_or_a_missing_var_are_refused():
    x, y = free(0, 1), free(0, 1)
    with pytest.raises(ValueError, match="searched"):
        Design("t", {"x": x, "y": y}, maximize(x), build=lambda d, e: None)
    with pytest.raises(ValueError, match="not in vars"):
        Design("t", {"x": x}, maximize(x), build=lambda d, e: None, constraints=[x <= y])

def test_lock_round_trip_keeps_other_variants(tmp_path):
    f = tmp_path / "solved.lock"
    toy(lock_file=f).solve().write_lock()
    toy(lock_file=f, variant="other").solve().write_lock()
    assert toy(lock_file=f).lock().env["x"] == 6.0
    assert json.loads(f.read_text()).keys() == {"base", "other"}

def test_missing_lock_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="make solve"):
        toy(lock_file=tmp_path / "none.lock").lock()

def test_scan_lists_errors_per_value():
    assert [bool(e) for _, e in scan(toy(), [5, 7])] == [False, True]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_design.py -v` → FAIL
- [ ] **Step 3: Implement** `solve.py` per Interfaces.
- [ ] **Step 4: Run** same → PASS; `make test-engine` → PASS
- [ ] **Step 5: Commit** `git commit -m "design: one-variable solve with pinned values, explain, JSON lock"`

---

### Task 3: The figure as a design: A, A′, scan, mesh tier

**Files:** Create `figures/naslakh_ball_twist/design.py`, `solved.lock`; Modify `model.py`,
`test_naslakh_ball_twist.py`, `Makefile`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces, in `design.py`:
  - `RING_OUT = 0.95`; `BASE = ScrewBall(...)`: today's call from `model.py`, verbatim.
  - `design(search: str = "twist") -> Design`.
    `search="twist"`: `twist = pinned(75.0, 0, 120, step=1.0, unit="deg", why=...)`,
    `R = fixed(22.5, ...)`, objective `maximize(twist)`, `lock_file` beside the file.
    `search="R"` (A′): `twist = fixed(75.0)`, `R = free(18.0, 30.0, step=0.5, unit="mm")`,
    objective `minimize(R)`, no lock. Fixed in both: `inset` 0.88, `wall` 1.6, `gap` 0.2,
    `sweep` 0.1, each with the spec's `why`.
  - `build = lambda d, env: replace(BASE, twist=env["twist"], radius=env["R"],
    inset=env["inset"], wall=env["wall"], gap=env["gap"], sweep=env["sweep"])`.
  - Constraints, names exact (the lock and tests use them):
    - `"ink widths"`, `"ground widths"`: section, `narrow(b.sections[k], b.wall)`.
    - `"joint invariants"`: section, `b.lattice.check_invariants(L)`.
    - `"hoop"`: `Measure` section, `b.radius − (max(b.rings) · b.inset · b.radius +
      b.lattice.xy_gap)`, `> 3.4`, why "3.5 nominal; 2.5 mm strands peeled off".
    - `"behind meander"`: `Measure` mesh, `b.band_cut.min_gap(b.assembled()["ink"], 3.0) −
      b.lattice.xy_gap`, `>= 2.3`.
    - `"ink one piece"`, `"ground one piece"`: mesh, `len(b.assembled()[k].decompose()) == 1`.
    - `"moves"`: mesh, `b.lattice.check_mechanics(a["ink"], a["ground"], sections=[s["ink"],
      s["ground"]])`, `a = b.assembled()`, `s = b.sections`.
  - `DESIGN = design()`.
- `model.py`: `from .design import DESIGN, RING_OUT`; `PIECE = DESIGN.lock().piece()`. The
  comment history goes; each reason lives in a `why`.
- `Makefile`: `solve:` with `$(call named,$(MODELS))`, per FIG:
  `uv run python -c "from figures.$(f).design import DESIGN as D; s = D.solve(); print(s.explain()); s.write_lock()"`.

- [ ] **Step 1: Failing tests** (append to the figure's test file)

```python
import json
from dataclasses import fields
from figures.naslakh_ball_twist.design import BASE, DESIGN, design
from ulzy3d.design import scan

def test_piece_is_todays_ball():
    for fl in fields(BASE):
        if fl.name != "ink":
            assert getattr(P, fl.name) == getattr(BASE, fl.name), fl.name
    assert P.ink.area() == pytest.approx(BASE.ink.area(), rel=1e-12)

def test_lock_is_fresh():
    got, pinned = DESIGN.solve().as_lock(), json.loads(DESIGN.lock_file.read_text())["base"]
    assert got == pinned, "re-solved differs from solved.lock: run `make solve FIG=naslakh_ball_twist`"

def test_twist_pinned_at_75_with_headroom_to_76_set_by_the_ground():
    s = DESIGN.solve()
    assert s.env["twist"] == 75.0 and s.headroom == {"twist_max": 76.0}
    assert s.binding == ["ground widths"]

@pytest.mark.slow
def test_feasibility_only_worsens_with_twist():
    ok = [not e for _, e in scan(DESIGN, range(0, 121, 4))]
    assert ok == sorted(ok, reverse=True)          # all True, then all False

@pytest.mark.slow
def test_the_question_turned_round_lands_on_todays_ball():
    """A′: twist fixed at 75, the smallest ball; the hoop binds (22.0 gives 3.376 mm)."""
    s = design(search="R").solve()
    assert s.env["R"] == 22.5 and "hoop" in s.binding

@pytest.mark.slow
def test_mesh_tier_holds():
    errs = DESIGN.feasible(DESIGN.lock().env, upto="mesh")
    assert not errs, errs
```

- [ ] **Step 2: Run** `uv run pytest figures/naslakh_ball_twist -v -k "todays or fresh or pinned or worsens or turned or mesh_tier"` → FAIL (ImportError)
- [ ] **Step 3: Write `design.py`**; run `make solve FIG=naslakh_ball_twist`. Expected
  explain: twist 75 pinned, headroom 76, binding ground widths; hoop slack 0.058. Any other
  result: stop and show the user.
- [ ] **Step 4: Replace `model.py`**; add the `solve` target.
- [ ] **Step 5: Run** `make test FIG=naslakh_ball_twist` → PASS, old tests untouched. If "one
  piece" or A′ fails, report it to the user as a finding; do not loosen the test.
- [ ] **Step 6: Commit** `git commit -m "Naslakh ball: defined by its constraints, twist pinned at 75, locked"`

---

### Task 4: Variant B probe

**Files:** the spec's Variants section only; no code is kept.

- [ ] **Step 1: Run the probe** from the worktree root:

```bash
uv run python - <<'EOF'
import math, numpy as np
from dataclasses import replace
from manifold3d import CrossSection
from figures.naslakh_ball_twist.design import BASE
from ulzy3d.joints.lattice import narrow
R, s = BASE.radius, BASE.inset * BASE.radius
edge = max(BASE.rings) * s                              # 18.81 mm, kept
th_e = math.asin(edge / R); Rp = edge / (2 * math.tan(th_e / 2))
radial = lambda r: R * np.sin(2 * np.arctan(r / (2 * Rp)))   # sign mm -> section mm
def warp(cs, step=0.25 / s):                            # in units of the sign's disc
    out = []
    for p in cs.to_polygons():
        p = np.asarray(p)
        p = np.vstack([a + (b - a) * np.arange(n)[:, None] / n
                       for a, b in zip(p, np.roll(p, -1, axis=0))
                       for n in [max(1, math.ceil(np.linalg.norm(b - a) / step))]])
        r = np.hypot(*p.T) * s
        k = np.where(r > 1e-9, radial(r) / np.maximum(r, 1e-9), R / Rp)   # limit at r = 0
        out.append(p * k[:, None])
    return CrossSection(out)
for t in (0.0, 75.0):
    b = replace(BASE, ink=warp(BASE.ink), twist=t)
    print(t, {k: narrow(b.sections[k], b.wall)[:1] for k in ("ink", "ground")})
EOF
```

Expected per the spec: ink fails at 0° (the ring, about 1.1 mm).

- [ ] **Step 2: Record** the result in the spec's Variant B: feasible or not, at what twist,
  which constraint, the narrowest width reported.
- [ ] **Step 3: Stop and ask the user** which way B goes: thinner wall for B, wider ring,
  chart matched at the ring, or drop B. Phase 2 (charts in `ScrewBall`, `--variant`) is planned
  only after that answer.
- [ ] **Step 4: Commit** `git commit -m "Spec: variant B measured"`

---

## Self-review notes

- Spec coverage: variables and pinned twist (Tasks 1–3); tiers (1–2); lock and stale check
  (2–3); hoop > 3.4, behind (mesh), joint invariants (3); M1 by one twist value (3); M2 by
  construction, untested (spec); M3 `moves` (3); M4 `sweep` fixed (3); A and A′ (3); monotone
  scan (3); B probe (4). Phase 2 items stay in the spec, unplanned.
- Review points addressed: 1 hoop limit 3.4 with gap; 2 twist pinned 75, headroom 76; 3 no claim
  of catching non-monotone, scan test instead; 4 `RING_OUT` kept; 5 `default_factory`; 6 widths
  as plain `Constraint`, `wall` explicit; 7 behind as the existing 3D measure; 8 helix via
  `check_invariants`; 9–10 phase 2 notes; 11 M2 untested, said so; 12 B probe before plumbing;
  13 keys `twist`/`R`; 14 JSON, names only; 15 all fields compared; 16 nothing-searched raises;
  17 phased.

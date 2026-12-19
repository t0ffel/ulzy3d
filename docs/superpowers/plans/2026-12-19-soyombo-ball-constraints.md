# Soyombo Ball Constraints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Define `soyombo_ball` by variables and rules, and solve its ring height.

**Architecture:** Four main parts: sun, ring, moon, flame. Moon and flame are flat art made solid by
one engine step, `ridge`. Geometry moves to functions of explicit numbers (`parts.py`); `design.py` holds
the numbers, rules and objective; `model.py` builds from `solved.lock`. The refactor keeps every
shape (height pinned at 11); the last task frees the height.

**Tech Stack:** Python, manifold3d, numpy, scipy, `ulzy3d.design`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-soyombo-ball-constraints-design.md`

## Global Constraints

- Follow `figures/naslakh_ball_twist/design.py` in layout, section comments and tone.
- Figures import the engine, never each other; the engine imports no figure.
- Every `Var` has a source other than `fixed` and a `why`; every rule a `basis` and a `why`.
- Move the reasons now in `model.py`'s comments into `why=`; do not lose any.
- One searched variable: `height`. No change to `ulzy3d.design`.
- Shapes hold to `rel=1e-5` (spec, Safety net) through Task 4, but for the body's one
  re-recording in Task 2.

## Review Focus

- Heights where the mouth does not hold the ball at all: `play` is infinite, not a NaN or an error (Task 1).
- `_build` at a hopeless height: checking section rules must not build the parts or raise (Task 4).
- The joint's defaults changed later: the lock is refused as stale (Task 4).
- A smaller or larger `ball_r`: ring, moon and flame follow it, with no leftover 15 or 19.3 (Task 3).
- `band_n` arrives as a float from the env: used as an int where it counts (Task 3).

---

### Task 1: The net, and the ball's play

**Files:**
- Modify: `src/ulzy3d/joints/bayonet.py` (beside `mouth_r`)
- Test: `tests/test_joints.py` (after the BayonetSocket invariants), `figures/soyombo_ball/test_soyombo_ball.py`

**Interfaces:**
- Produces: `BayonetSocket.play -> float` (property): mm the ball can shift along the axis.

- [ ] **Step 1: Add `SHAPES` (the spec's table) and `test_shapes_are_todays`** to the figure's
  tests, over `PIECE.assembled()`, in the style of `tests/test_golden.py`. Run it: PASS, as
  nothing has moved yet.

- [ ] **Step 2: Write the failing test**

```python
def test_bayonet_socket_play_is_how_far_the_ball_shifts():
    s = BayonetSocket(gap=0.3, height=11.0, rim=8.2, lug_top=5.4, floor=4.0)
    assert s.play == pytest.approx(0.963, abs=1e-3)
    ball, ring = Manifold.sphere(s.ball_r, 512), s.hoop() + s.cap()
    def hits(d): return (ball.translate((0, 0, s.height / 2 + d)) ^ ring).volume() > 1e-3
    assert hits(s.play + 0.05) and not hits(s.play - 0.05)
    assert replace(s, height=6.0).play == np.inf
```

- [ ] **Step 3: Run it.** `uv run pytest tests/test_joints.py -k play` — FAIL, no attribute `play`.
- [ ] **Step 4: Implement `play`** by the spec's formula. Leave `check_invariants` as it is.
- [ ] **Step 5: Run** `uv run pytest tests/test_joints.py figures/soyombo_ball -k "bayonet or shapes"` — PASS.
- [ ] **Step 6: Commit** "BayonetSocket: the ball's play as a number; soyombo_ball's shapes recorded".

### Task 2: One ridge for flame and moon

**Files:**
- Modify: `src/ulzy3d/relief.py`, `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`
- Test: `tests/test_relief.py`

**Interfaces:**
- Produces, in `ulzy3d.relief`:

```python
edge_points(section: CrossSection, step: float = 0.2) -> np.ndarray   # (n, 2), evenly spaced, ccw
to_edge(p: np.ndarray, edge: np.ndarray) -> np.ndarray                # distances, as the ball's
ridge(section: CrossSection, edge: float, slope: float, step: float = 0.2) -> Manifold
```

- [ ] **Step 1: Write the failing tests**

```python
def test_ridge_rises_from_the_edge_to_the_middle():
    disc = ridge(CrossSection.circle(10, 160), edge=3.0, slope=0.5)      # a low cone on a drum
    assert disc.bounding_box()[5] == pytest.approx(3 + 0.5 * 10, abs=0.02)
    assert disc.slice(2.9).area() == pytest.approx(np.pi * 100, rel=2e-3)
    bar = ridge(CrossSection.square((20, 6)), edge=2.0, slope=1.0)
    assert bar.bounding_box()[5] == pytest.approx(5.0, abs=0.02)

@pytest.mark.parametrize("bad", ["holed", "two pieces"])
def test_ridge_takes_one_outline_without_holes(bad): ...    # ValueError, saying which
```

- [ ] **Step 2: Run** `uv run pytest tests/test_relief.py -k ridge` — FAIL, no `ridge`.
- [ ] **Step 3: Move** `flame_outline`'s resampling, `to_edge`, `within` and `ridged_flame`'s Voronoi
  method there, the section an argument.
- [ ] **Step 4: The ball's flame uses it.** Run the figure's tests — PASS, shapes unchanged. Commit
  "relief: ridge, the soyombo ball's flame made general".
- [ ] **Step 5: The ball's moon uses it** (`rounded(disc - disc)`), the two cones go. Check that old
  and new moon differ by under 1 mm^3 in all, then re-record `SHAPES["body"]`.
- [ ] **Step 6: Run** `make test FIG=soyombo_ball` — PASS. Commit "soyombo_ball: the moon ridged as
  the flame is".

### Task 3: Shapes as functions of their numbers

**Files:**
- Create: `figures/soyombo_ball/parts.py`
- Modify: `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`

**Interfaces:**
- Produces, in `parts.py` (all lengths mm; bodies are today's, with globals made arguments):

```python
# sun
band_ground(ball_r, band: tuple[str, ...], n: int, cut, wall_deg) -> Manifold
band_cell(ball_r, band, n: int) -> float      # narrowest cell: c = 2*pi/(n*cols); ball_r*c/cosh(rows/2*c)
dome(ball_r, foot, pin_r, pin_deep, ground: Manifold) -> Manifold
pin(pin_r, pin_l, play) -> Manifold
# ring
rays(socket, n: int, long, short, foot_r, tip_r) -> Manifold
ring_cap(socket, rays: Manifold, halo_r, halo_d) -> Manifold
# moon and flame: art only; relief.ridge makes them solid
moon_art(ring_r, tip_r) -> CrossSection
flame_art(scale, y, tip_r) -> CrossSection
# what is done to the flame, and what joins the body
hang_hole(at, r, bevel, outline, edge, slope, height) -> Manifold
webs_plan(ring_r, flame_gap, half_moon, half_flame) -> CrossSection
web_widths(plan: CrossSection, ring_r) -> list[float]     # in a 0.1 mm ring 0.7 outside ring_r

@dataclass(frozen=True)
class Built:    body, cap, dome, pin, around: Manifold    # around: flame + moon + webs

class BallSoyombo:
    def __init__(self, socket, make: Callable[[], Built], *, ball_r, pin_l, moon_d, outline, hang_at)
```

  `rounded` moves unchanged. `BallSoyombo` keeps its present methods, calls
  `make` once, on first use, and exposes it as `built`; it lays the pin on the bed by its bounding
  box. `SPACE` stays a constant of
  `parts.py`.

- [ ] **Step 1: Write the failing tests**

```python
def test_band_cells():
    assert parts.band_cell(15.0, BAND, 6) == pytest.approx(1.278, abs=1e-3)
    assert parts.band_cell(15.0, BAND, 8) == pytest.approx(0.969, abs=1e-3)

def test_parts_are_made_only_when_asked_for():
    def make(): raise AssertionError("built")
    p = parts.BallSoyombo(f.SOCKET, make, ball_r=15.0, pin_l=16.0, moon_d=51.5, outline=None, hang_at=(0, 0))
    assert p.part_names() and p.summary()
```

- [ ] **Step 2: Run them** — FAIL, no module `parts`.
- [ ] **Step 3: Write `parts.py`**; `model.py` keeps its constants for now and passes them in.
  Adapt the existing tests to the new calls, keeping what each asserts.
- [ ] **Step 4: Look for leftovers.** `grep -nE "\b(15|19\.3|112)\b" figures/soyombo_ball/parts.py`
  finds no size that should have been an argument.
- [ ] **Step 5: Run** `make test FIG=soyombo_ball` — PASS, `test_shapes_are_todays` among them.
- [ ] **Step 6: Commit** "soyombo_ball: shapes are functions of their numbers".

### Task 4: The design, height pinned at 11

**Files:**
- Create: `figures/soyombo_ball/design.py`, `figures/soyombo_ball/solved.lock` (by `make solve`)
- Modify: `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`

**Interfaces:**
- Consumes: Task 1's `play`, Task 3's `parts`.
- Produces: `design() -> Design`, `DESIGN`; lock variant `"base"`.

Variables, rules, tiers and bases: exactly the spec's two tables, rule names as below. The choices
stand under four headings, sun, ring, moon and flame, and body (webs).
`height = pinned(11.0, 8.0, 14.0, step=LIMITS.layer, unit="mm", why=...)`, objective
`minimize(height)`. `_build` passes `max_play=env["play"]`, `foot`, `bevel=env["cap_bevel"]` and the
derived heights to `BayonetSocket`. A push fit means: closed, no overlap above 1e-3 mm^3; gap
above 0 and at most `pin_play`; turned 4 deg either way, it hits.

- [ ] **Step 1: Write the failing tests.** Those of the naslakh ball, for this figure: every number
  and rule says what it rests on; `feasible(lock env, "mesh") == []` (slow); lock matches a fresh
  `solve("section")` in `height` and `height_min`. And:

```python
@pytest.mark.parametrize("name, value, rule", [
    ("height", 10.6, "ball play"),          ("gap", 0.2, "gap that rolls"),
    ("hoop_wall", 1.1, "socket invariants"), ("band_n", 8, "meander cells"),
    ("band_n", 7, "meander meets"),         ("pin_l", 20.0, "dome over the pin"),
    ("hang_r", 2.3, "wall round the cord"), ("web_flame", 2.5, "webs"),
    ("band_wall", 40.0, "prints without supports"),
    ("pin_play", 0.25, "pin push fit"),     ("pin_play", -0.05, "parts apart"),
    ("ray_long", 10.0, "rays clear"),
])
def test_a_number_changed_breaks_the_rule_behind_it(name, value, rule): ...
    # env = DESIGN._env(**{"height": DESIGN.lock().env["height"], name: value}): derived ones follow

def test_a_hopeless_height_is_refused_not_an_error():
    assert DESIGN.feasible(DESIGN._env(height=8.0), "section")

def test_lock_is_stale_when_the_joints_defaults_change():
    d = replace(design(), drawn={**DESIGN.drawn, "joint": "another"})
    with pytest.raises(ValueError, match="stale lock"):
        d.lock()
```

  "hangs upright" depends on `HANG`, drawn, not a variable. Its control: the rule's measure with
  the piece's `hang_at` moved to flame units (10, 60) gives 2.27 deg, over 1.5.

- [ ] **Step 2: Run them** — FAIL, no module `design`.
- [ ] **Step 3: Write `design.py`.** Run `make solve FIG=soyombo_ball` (about 2 minutes: some 8
  tries at 12 s). Expected: `height = 11 [pinned]`, `height_min=10.8`, binding `socket works`: just
  under 10.8 the play is still within 1.0, but the mechanics' check already fails.
- [ ] **Step 4: Cut `model.py`** to its docstring and `PIECE = DESIGN.lock().piece()`. Delete the
  tests a rule now covers: overlap, pin fit, hanging tilt and hole wall, webs, ray clearance. Keep
  the cord passing through, rays' height, and all the others.
- [ ] **Step 5: Run** `make test FIG=soyombo_ball` and `uv run pytest tests/test_figures.py` — PASS,
  shapes unchanged.
- [ ] **Step 6: Commit** "soyombo_ball: defined by its constraints, height pinned at 11, locked".

### Task 5: The height solved (only if 10.8 is chosen)

**Files:**
- Modify: `design.py`, `solved.lock`, `test_soyombo_ball.py` in `figures/soyombo_ball/`; the spec

- [ ] **Step 1: Change the test:** `DESIGN.lock().env["height"] == pytest.approx(10.8)`. Run — FAIL, 11.
- [ ] **Step 2: `pinned(11.0, 8.0, 14.0, ...)` → `free(8.0, 14.0, ...)`**, then
  `make solve FIG=soyombo_ball`. Expected: 10.8, binding `socket works`.
- [ ] **Step 3: Re-record `SHAPES`** once, with a comment saying why. Pin unchanged; body and cap
  change. The domes do not: if they do, stop, something else moved.
- [ ] **Step 4: Run** `make test FIG=soyombo_ball`, then `make test-slicer FIG=soyombo_ball` — PASS.
- [ ] **Step 5: Set the spec's status** to done, with the numbers as solved.
- [ ] **Step 6: Commit** "soyombo_ball: ring height solved, 10.8, the least that holds the ball".
- [ ] **Step 7: `make figure FIG=soyombo_ball`**, for a test print: does the sun roll, and stay in?

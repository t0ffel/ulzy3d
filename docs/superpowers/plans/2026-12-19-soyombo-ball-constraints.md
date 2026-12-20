# Soyombo Ball Constraints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Define `soyombo_ball` by variables and rules, and work out its ring height.

**Architecture:** Four main parts: sun, ring, moon, flame. Parts, the connectors between them and the drawings they use are
separate modules. Geometry moves to functions of explicit numbers; `design.py` holds the numbers and rules; `model.py`
builds from `solved.lock`. The refactor keeps every shape (height held at 11) through Task 3; the formulas go in after that, in three tasks.

**Tech Stack:** Python, manifold3d, numpy, scipy, `ulzy3d.design`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-soyombo-ball-constraints-design.md`

## Global Constraints

- Follow `figures/naslakh_ball_twist/design.py` in layout, section comments and tone.
- Figures import the engine, never each other; the engine imports no figure.
- Every `Var` has a source other than `fixed` and a `why`; every rule a `basis` and a `why`.
- Move the reasons now in `model.py`'s comments into `why=`; do not lose any.
- Nothing is searched: no `free`, no `pinned`. `ulzy3d.design` gains only Task 3's additions.
- Variable names, meanings and sections exactly as in the spec's Variables; `design.py` follows its order,
  with the limits first: the engine refuses a variable derived from one listed after it.
- Shapes hold to `rel=1e-5` (spec, Safety net) through Task 3, with no exception.
- This plan comes first. The art plan follows it, on its own branch, after the test print: no SVG and no `Art` here.
- No bare number in a formula, but for geometry's own (halves, the three layers of the lock). What is picked is a
  variable under `Settled` or `Assumed`, where `make solve` shows it.

## Review Focus

- Heights where the mouth does not hold the ball at all: `play` is infinite, not a NaN or an error (Task 1).
- Extreme settings (no margin, a 6 mm sun, relief edge 0): refused by name, nothing raises; `room()` runs to its end (Tasks 3, 4, 5).
- The joint's defaults changed later: the lock is refused as stale (Task 3).
- A smaller or larger `ball_r`: ring, moon and flame follow it, with no leftover 15 or 19.3 (Task 2).
- `meander_repeats` arrives as a float from the env: used as an int where it counts (Task 2).

---

### Task 1: The net, and the ball's play

**Files:**
- Modify: `src/ulzy3d/joints/bayonet.py` (beside `mouth_r`)
- Test: `tests/test_joints.py` (after the BayonetSocket invariants), `figures/soyombo_ball/test_soyombo_ball.py`

**Interfaces:**
- Produces, beside the class: `height_to_hold(ball_r, gap, foot, hold) -> float`, the spec's, not rounded.
- Produces: `BayonetSocket.play -> float` (property): mm the ball can shift along the axis;
  `BayonetSocket.hold -> float`: mm the gap could grow before the ball falls out.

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

@pytest.mark.parametrize("ball_r, gap, margin", [
    (15, 0.3, 0.5), (15, 0.4, 0.5), (12, 0.3, 0.5), (18, 0.3, 0.5), (15, 0.3, 1.0), (15, 0.3, 0.1)])
def test_height_to_hold_is_where_a_solid_ball_stops_falling_out(ball_r, gap, margin):
    h = height_to_hold(ball_r, gap, 0.3, margin)
    front = round((h - 2.4) / 0.6) * 0.2
    s = BayonetSocket(ball_r=ball_r, gap=gap, height=h, rim=h - front, lug_top=front + 1.4, floor=front,
                      lug=0.95, collar=1.45, segments=256)
    assert s.hold == pytest.approx(margin)
    ball = Manifold.sphere(ball_r, 256)
    def stays(gap):     # pushed out, front and back
        ring = (w := replace(s, gap=gap)).hoop() + w.cap()
        return all(any((ball.translate((0, 0, h / 2 + way * d)) ^ ring).volume() > 1e-3
                       for d in np.arange(0.2, ball_r, 0.1)) for way in (1, -1))
    assert stays(gap + margin - 0.01) and not stays(gap + margin + 0.01)
    assert replace(s, height=6.0, gap=0.3 + margin).hold < margin

def test_height_to_hold_is_the_hold_turned_round():
    assert height_to_hold(15, 0.3, 0.3, 0.5) == pytest.approx(10.528, abs=1e-3)
    for gap, want in ((0.2, 0.0), (0.3, 0.5), (0.4, 1.3)):
        s = BayonetSocket(gap=gap, height=height_to_hold(15, gap, 0.3, want))
        assert s.hold == pytest.approx(want, abs=1e-9)
```

- [ ] **Step 3: Run it.** `uv run pytest tests/test_joints.py -k "play or height_to_hold"` — FAIL, no such attributes.
- [ ] **Step 4: Implement `play`, `hold` and `height_to_hold`** by the spec's formulas. Leave `check_invariants` as it is.
- [ ] **Step 5: Run** `uv run pytest tests/test_joints.py figures/soyombo_ball -k "bayonet or height_to_hold or shapes"` — PASS.
- [ ] **Step 6: Commit** "BayonetSocket: the ball's play as a number; soyombo_ball's shapes recorded".

### Task 2: Drawings, parts, connectors

**Files:**
- Create, in `figures/soyombo_ball/`: `drawings.py`, `parts.py`, `connectors.py`, `figure.py`
- Modify: `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`

**Interfaces** (lengths mm; bodies are today's, with globals made arguments):

```python
# drawings.py: the spec's table; today's code behind it
@dataclass(frozen=True)
class Drawings:
    flame: Callable[[float, float], CrossSection]               # (ring_r, size); sharp, not yet rounded
    cord: Callable[[float, float], np.ndarray]
    moon: Callable[[float, float], tuple[tuple[float, float], tuple[float, float]]]
    rays: Callable[[float, float, float, float], Manifold]      # (ring_r, z, height, bevel)
    halo_r: Callable[[float], float]
    band: tuple[str, ...]
    def hashes(self) -> dict[str, str]     # for the lock: 12 hex of sha256 of each, outlines (the rays' by
                                           # `project()` and a slice in mid bevel) as sorted contours to 1e-4, for a
                                           # ring of 112 at size 1 and one of 23 at 1.2. `np.round(p, 4) + 0.0`: without
                                           # the sum -0.0 and 0.0 hash apart, and points at x = 0 are either by chance
DRAWINGS = Drawings(...)
# size s scales about the point nearest the ring, (0, 7/6 ring_r) for the flame, (0, -7/6 ring_r) for the moon,
# read off `moon_circles`: the inner circle's lowest point. Rays and halo: today's for 19.3, scaled by ring_r / 19.3,
# but for `height` and `bevel`, which are given

# parts.py
@dataclass(frozen=True)
class Sun:   dome: Manifold; pin: Manifold     # two of the domes
@dataclass(frozen=True)
class Ring:  hoop: Manifold; cap: Manifold
def sun(ball_r, foot, pin_r, pin_l, pin_deep, pin_play, band: Sequence[str], band_n, band_cut, band_wall) -> Sun
def ring(socket, rays: Manifold, halo_r, halo_d) -> Ring
def ridged_flame(outline: np.ndarray, edge, slope) -> Manifold
def ridged_moon(circles, round_r, edge, slope) -> Manifold
def rounded(section, r) -> CrossSection
def hang_hole(at, r, bevel, outline: np.ndarray, edge, slope, height) -> Manifold
def band_cell(ball_r, band: Sequence[str], n: int) -> float   # narrowest: c = 2*pi/(n*cols); ball_r*c/cosh(rows/2*c)

# connectors.py: knows sizes and places, imports neither drawings nor parts
@dataclass(frozen=True)
class Bridges:
    ring_r: float; gap: float; h: float; half_moon: float; half_flame: float
    moon_inner: tuple[float, float]            # (centre y, radius) of the crescent's inner edge
    moon: Manifold (property); flame: Manifold (property)
    def widths(self) -> dict[str, float]       # "moon", "flame": in a 0.1 mm ring, 0.7 outside ring_r

def bridge_stress(width, thickness, points: np.ndarray, force) -> float
    # MPa, by the spec's three stresses. points: (n, 2) mm, x across, y along, from the bridge's end;
    # the worst over them and over directions, 24 round by 9 from the plane to square to it
def least_width(thickness, outline: np.ndarray, ends: tuple[float, float], force, allowed) -> float
    # bisected, from 0 to 1000 mm; `inf` where that will not do, or thickness or allowed is not above 0. ends: y of the
    # bridge's two ends, each asked. Cached
def worst_stress(body: Manifold, outline: np.ndarray, start, stop, force) -> tuple[float, float]
    # (MPa, y): the same pulls, on the finished body cut square to y every 0.4 mm from start to stop, its section's
    # area A, centre, second moments and reach integrated from the contour. Twist: T * (3 + 1.8 * b^2 / A) / (A * b),
    # b the lesser of its width and height. Flame: all pieces of the cut (two beside the cord hole), points beyond
    # it only; moon: the piece through x = 0, all its points

# figure.py
@dataclass(frozen=True)
class Built:
    sun: Sun; ring: Ring; moon: Manifold; flame: Manifold; bridges: Bridges
    body: Manifold (cached property)           # ring.hoop + bridges + moon + flame
class BallSoyombo:
    def __init__(self, socket, make: Callable[[], Built], *, pin_l, moon_d, flame_outline, hang_at, bridges)
```

  `BallSoyombo` keeps its present methods and printed names (`body`, `cap`, `sun1`, `sun2`, `pin`).
  It calls `make` once, on first use, as `built`, and lays the pin on the bed by its bounding box.
  `bridges`, `flame_outline` and `hang_at` are given apart from `make`: quick rules read them without
  building. `SPACE` is a constant of `figure.py`.

- [ ] **Step 1: Write the failing tests**

```python
def test_sun_is_three_pieces_and_ring_two():
    b = f.PIECE.built
    assert [len(m.decompose()) for m in (b.sun.dome, b.sun.pin, b.ring.hoop, b.ring.cap)] == [1] * 4
    assert list(f.PIECE.assembled()) == ["body", "cap", "sun1", "sun2", "pin"]

def test_only_the_bridges_join_the_body():
    b = f.PIECE.built
    assert len((b.ring.hoop + b.moon + b.flame).decompose()) == 3
    assert len(b.body.decompose()) == 1
    for bridge, its, other in ((b.bridges.moon, b.moon, b.flame), (b.bridges.flame, b.flame, b.moon)):
        assert (bridge ^ its).volume() > 1 and (bridge ^ b.ring.hoop).volume() > 1
        assert (bridge ^ other).volume() == 0

def test_a_bridge_is_judged_the_weak_way_too():
    tip = np.array([[0.0, 30.0]])                         # straight out: bends, no twist
    weak, strong = 6 * 25 * 30 / (15 * 3**2), 6 * 25 * 30 / (3 * 15**2)
    s = connectors.bridge_stress(15, 3, tip, 25)
    assert s == pytest.approx(np.hypot(weak, strong), rel=0.02) and s > 4 * strong
    assert connectors.bridge_stress(3, 15, tip, 25) == pytest.approx(s, rel=1e-6)

def test_a_bridge_is_judged_by_twist():
    horn = np.array([[25.0, 0.0]])                        # level with the bridge's end, off to the side
    twist = 25 * 25 * (3 + 1.8 * 3 / 15) / (15 * 3**2)
    assert connectors.bridge_stress(15, 3, horn, 25) >= np.sqrt(3) * twist * 0.999

def test_least_width_is_infinite_where_none_will_do():
    tip = np.array([[0.0, 37.2]])
    assert connectors.least_width(0.0, tip, (0.0, 3.2), 25, 25) == np.inf
    assert connectors.least_width(3.8, tip, (0.0, 3.2), 25, 0) == np.inf

def test_least_width_just_holds():
    tip = np.array([[0.0, 37.2]])
    w = connectors.least_width(3.8, tip, (0.0, 3.2), 25, 25)
    assert connectors.bridge_stress(w, 3.8, tip, 25) == pytest.approx(25, rel=1e-4)

def test_drawings_follow_the_ring_and_keep_their_distance():
    d = drawings.DRAWINGS
    for ring_r, size in ((19.3, 1.0), (19.3, 0.9), (23.0, 1.2)):
        assert d.flame(ring_r, size).bounds()[1] == pytest.approx(ring_r * 7 / 6, abs=1e-3)
        (_, _), (y, r) = d.moon(ring_r, size)
        assert y - r == pytest.approx(-ring_r * 7 / 6)
    assert d.cord(19.3, 1.0) == pytest.approx((0.603125, 43.539881), abs=1e-6)
    assert d.halo_r(19.3) == pytest.approx(17.6)

def test_a_hash_tells_a_redrawing():
    d = drawings.DRAWINGS
    moved = replace(d, cord=lambda r, s: d.cord(r, s) + (0.1, 0))
    assert {k for k, v in moved.hashes().items() if v != d.hashes()[k]} == {"cord"}
    crooked = replace(d, flame=lambda r, s: d.flame(r, s if s == 1 else 1.0))     # drawn the same, scaled wrongly
    assert {k for k, v in crooked.hashes().items() if v != d.hashes()[k]} == {"flame"}

def test_a_hash_does_not_hang_on_the_last_bits():
    d, rng = drawings.DRAWINGS, np.random.default_rng(1)
    def shaken(r, s):
        return CrossSection([p + rng.normal(0, 1e-11, p.shape) for p in d.flame(r, s).to_polygons()])
    assert all(replace(d, flame=shaken).hashes() == d.hashes() for _ in range(5))

def test_band_cells():
    assert parts.band_cell(15.0, drawings.DRAWINGS.band, 6) == pytest.approx(1.278, abs=1e-3)
    assert parts.band_cell(15.0, drawings.DRAWINGS.band, 8) == pytest.approx(0.969, abs=1e-3)

def test_pieces_are_made_only_when_asked_for():
    def make(): raise AssertionError("built")
    p = figure.BallSoyombo(f.SOCKET, make, pin_l=16.0, moon_d=51.5, flame_outline=None,
                           hang_at=(0, 0), bridges=None)
    assert p.part_names() and p.summary()
```

- [ ] **Step 2: Run them** — FAIL, no module `drawings`.
- [ ] **Step 3: Write `drawings.py`**, then `parts.py`, `connectors.py` and `figure.py`. `model.py` keeps
  its constants for now and passes them in. Adapt the existing tests to the new calls, keeping what
  each asserts.
- [ ] **Step 4: Look for leftovers.** `grep -nE "\b(15|19\.3|112)\b" figures/soyombo_ball/{parts,connectors,figure}.py`
  finds no size that should have been an argument.
- [ ] **Step 5: Run** `make test FIG=soyombo_ball` — PASS, every shape unchanged.
- [ ] **Step 6: Commit** "soyombo_ball: drawings, parts and connectors apart".

### Task 3: The design, height held at 11

**Files:**
- Create: `figures/soyombo_ball/design.py`, `figures/soyombo_ball/solved.lock` (by `make solve`)
- Modify: `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`,
  `src/ulzy3d/limits.py`, `src/ulzy3d/design/`, `tests/test_design.py`,
  `figures/naslakh_ball_twist/solved.lock` (solved again, for the new limits)

**Interfaces:**
- Consumes: Task 1's `play`, Task 2's `drawings`, `parts`, `connectors`, `figure`.
- Produces, in `ulzy3d.design`: `calc(fn: Callable[..., float], *args: Expr | float) -> Expr`, for roots and
  rounding, with a `__str__` naming `fn` and its arguments, as a lock writes rules down; `Design(..., sections:
  Mapping[str, tuple[str, ...]] = {})`: every variable in exactly one section when given, else
  ValueError; `explain` then prints the variables by section, in order, each with its source in
  brackets as now, and the rules by basis after; `explain(room=False, all=False)`, `room` as it is: without `all`, sections whose name
  starts with `Worked out` or `Limits` are left out, with a line saying how many variables, and so are numbers
  outside a `Yours` section from the room's. Without sections, as today. Tests in `tests/test_design.py`.
- Produces, there too: `Design.refused(upto: Tier = "mesh", **override) -> list[str]`: env worked out, then rules asked tier by tier, the first
  tier that fails ends it; `ValueError` and `ArithmeticError`, in the env or a build, become `cannot be built: ...`. With nothing
  searched, `solve` uses it. `feasible` stays as it is. Its tests: a build that raises is one entry, not an error; a mesh rule is not
  asked, nor its piece built, when a section rule fails; `solve` then raises `Infeasible` with that rule's name.
- Produces, there too, both tried on the engine as it is:
  - a lock's *derived* values are compared to `DRIFT = 1e-5` of themselves, not bit for bit: the bridges' widths come out of sines and
    cut outlines, whose last bits differ between machines, and `model.py` reads the lock on import. All else stays exact. Tests: a
    derived value 1e-9 off is accepted, 1e-3 off refused; a choice 1e-9 off refused.
  - `choice(..., step=None)`: with a step, `room` walks it in whole steps, down to 0 and up to double. `meander_repeats` has 2, else
    its room ends at the first try, 6.06, which is not even. Test: 6 by steps of 2 under a rule that asks for even numbers has room.
- Produces: `design(*, choices: Mapping[str, float] = {}, draw: Drawings = DRAWINGS) -> Design`, `DESIGN`; lock variant `"base"`.
  `choices` puts other values in place of choices, by name (another name: ValueError), for tests and
  trials; `draw` swaps drawings. `drawn` is
  `{**draw.hashes(), "joint": repr(BayonetSocket()), "segments": SEGMENTS}`.

Variables, rules, tiers and bases: exactly the spec's tables, rule names as below, the
variables in the spec's sections: `Yours: size and looks`, `Yours: feel`, `Ring height`, `Settled`, `Assumed`, `Worked out: sun`, and so
on, and `Limits` last. `Design(..., limits=LIMITS)`, and `LIMITS` handed to every check that takes limits, as the naslakh
design does. The three new limits go into `PrintLimits`.
The objective is `minimize(ring_height_mm)`: the engine wants one, and with nothing searched it only names
the goal. For this task every shape stays as
it is, so where the spec's formula gives another value than today's, the variable is a choice holding today's:
`ring_height_mm` 11,
`meander_depth_mm` 0.7, `pin_length_mm` 16, `moon_bridge_width_mm` 16, `flame_bridge_width_mm` 8, `bridge_thickness_mm` 3.0,
`tooth_reach_mm` 1.0,
`ledge_height_mm` 2.8, and, in place of `lock_walls_mm` and `front_and_floor_mm`, `sleeve_wall_mm` 1.5 and
`front_mm` 2.8 (the hoop's wall, 1.35, and the floor, 4.0, are what is left). Tasks 4 to 6 put in the formulas. The rule
"moon and flame hold" waits for Task 5, as does "bridges narrower than their parts": today's bridges do not pass it (the moon's meets 32 MPa, the flame's 79, for 25). `_build` passes
`max_play=env["sun_in_out_play_mm"] + 0.05`, a named constant with the spec's reason beside it, `foot`, `bevel=env["edge_bevel_mm"]` and the
derived heights to `BayonetSocket`. A push fit means: closed, no overlap above 1e-3 mm^3; gap
above 0 and at most `push_fit`; turned 4 deg either way, it hits.

- [ ] **Step 1: Write the failing tests.** Those of the naslakh ball, for this figure: every number
  and rule says what it rests on; `feasible(lock env, "mesh") == []` (slow); lock's env equals a
  fresh `solve("section")`'s. And:

```python
SPOILED = [     # only what a user can do: set a choice, or redraw
    ({"moon_size": 0.8}, "moon stands clear"),
    ({"sun_gap_mm": 0.2}, "gap that rolls"),
    ({"ring_wall_mm": 3.2}, "socket invariants"),
    ({"meander_repeats": 8}, "meander cells"),
    ({"meander_repeats": 7}, "meander meets"),
    ({"meander_wall_deg": 45.0}, "prints without supports"),
    ({"pin_radius_in_suns": 0.4}, "dome over the pin"),
    ({"pin_radius_in_suns": 0.1}, "pin push fit"),
    ({"flame_size": 0.8}, "wall round the cord"),
    ({"halo_depth_mm": 1.4}, "halo on the cap's front"),
    ({"relief_edge_height_mm": 7.0}, "parts apart"),
    (LONG_RAYS, "rays clear"),          # each of these a Drawings: rays scaled by 1.25, tips 30 mm out, not 24
    (LONG_RAYS, "socket works"),        # the cap jams
    (LEANING, "hangs upright"),         # `cord` at (10, 60) of the flame's units: 2.27 deg
    (FAR_OFF, "bridges join"),          # flame and cord 10 mm further from the ring
]

@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED)
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule): ...
    # design(choices=change), or design(draw=change), and `feasible` at every tier; its env at "mesh": `rule` is among those that fail

def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule in SPOILED} == {c.name for c in DESIGN.constraints}

def test_names_say_their_units():
    ends = {"mm": "_mm", "deg": "_deg", "N": "_n", "MPa": "_mpa"}
    for k, v in DESIGN.vars.items():
        if v.source != "limit":
            assert k.endswith(ends.get(v.unit, "")) and (v.unit or not k.endswith(tuple(ends.values()))), k

def test_lock_is_stale_when_the_joints_defaults_change():
    assert DESIGN.drawn["joint"] == repr(BayonetSocket())      # recorded at all: a key only added here would be stale too
    d = replace(design(), drawn={**DESIGN.drawn, "joint": "another"})
    with pytest.raises(ValueError, match="stale lock"):
        d.lock()
```

  Any of the redrawings makes `lock()` raise "stale lock".

- [ ] **Step 2: Run them** — FAIL, no module `design`.
- [ ] **Step 3: Add the three limits, then solve the naslakh ball again.** Every limit is in its lock, so it
  is refused as stale until `make solve FIG=naslakh_ball_twist` (about 2 minutes). In the diff of its
  `solved.lock` only the three new names under `limits` may appear; twist stays 76 (tried: so it does).
- [ ] **Step 4: Write `design.py`.** Run `make solve FIG=soyombo_ball` (one build). Expected:
  `ring_height_mm = 11 [choice]`, `sun_in_out_play_mm = 0.963 [derived]`.
- [ ] **Step 5: Cut `model.py`** to its docstring and `PIECE = DESIGN.lock().piece()`. Delete the
  tests a rule now covers: overlap, pin fit, hanging tilt and hole wall, ray clearance. Keep
  the cord passing through, rays' height, and all the others; the bridges' width too
  (`test_webs_are_strong_enough`), until Task 5 brings the rule on their strength: "bridges join" only asks that they touch.
- [ ] **Step 6: Run** `make test FIG="soyombo_ball naslakh_ball_twist"` and `uv run pytest tests/test_figures.py
  tests/test_design.py` — PASS, shapes unchanged.
- [ ] **Step 7: Commit** "soyombo_ball: defined by its constraints, height held at 11, locked".

## The new sizes: three tasks, three commits

Task 3's ten stand-ins give way to the spec's formulas in three groups. Each changes only its own parts, so `SHAPES` is
re-recorded for those alone, and the others holding to 1e-5 shows that nothing else moved. Each state in between was tried as a
whole figure: it passes every joint, print and overlap check.

| Task | Stand-ins that go | Parts that change | Seen on the print as |
|---|---|---|---|
| 4. height and lock | `ring_height_mm`, `tooth_reach_mm`, `ledge_height_mm`, `sleeve_wall_mm`, `front_mm` | body, cap | sun sticks or falls out; cap does not click or hold |
| 5. bridges | `moon_bridge_width_mm`, `flame_bridge_width_mm`, `bridge_thickness_mm` | body | flame or moon breaks off |
| 6. meander and pin | `meander_depth_mm`, `pin_length_mm` | sun1, sun2, pin | meander blurred; halves loose or not level |

One test print after all three: they fail in different places, so it tells which commit to go back to.

### Task 4: Height and lock

**Files:**
- Modify: `design.py`, `solved.lock`, `test_soyombo_ball.py` in `figures/soyombo_ball/`

- [ ] **Step 1: Change the test:** `DESIGN.lock().env["ring_height_mm"] == pytest.approx(10.6)`. Add:

```python
def test_the_lock_shares_its_height_and_wall_equally():      # a choice, no claim of strength
    s = f.PIECE.socket
    ledge = s.rim - (s._cone - s.collar_r - s.fit)
    assert (s.height - s.rim, ledge, s.floor) == pytest.approx((2.8, 2.6, 2.8))
    assert (s.collar, s.outer_r - s.channel_r) == pytest.approx((1.45, 1.45))

@pytest.mark.parametrize("choices", [{"fall_out_margin_mm": 0.0}, {"sun_radius_mm": 6.0}, {"ring_wall_mm": 2.0}])
def test_extreme_settings_are_refused_or_fine_but_never_an_error(choices): ...
    # design(choices=choices).refused(): a list, each entry beginning with a rule's name or "cannot be built"

@pytest.mark.slow
def test_more_margin_is_a_higher_ring_and_less_play(): ...
    # `fall_out_margin_mm` 0.6, solved "mesh": 11.2, and sun_in_out_play_mm 0.94 (0.005)

@pytest.mark.slow
@pytest.mark.parametrize("gap, height", [(0.25, 10.4), (0.35, 11.0), (0.40, 11.2)])
def test_a_wider_gap_is_one_change(gap, height): ...
    # the case this design is for: `sun_gap_mm` alone changed, solved "mesh": `ring_height_mm` == height,
    # ring_radius_mm == 19 + gap, and every other choice as it was
```

  Run — FAIL: 11, and (2.8, 1.75, 4.0).
- [ ] **Step 2: `ring_height_mm` becomes a `calc`:** `height_to_hold`, up to a whole layer, less 1e-6 of
  one for rounding. `tooth_reach_mm`, `lock_walls_mm`, `front_and_floor_mm` and `ledge_height_mm` by the spec's formulas, in place of
  their stand-ins. Then `make solve FIG=soyombo_ball`. Expected: 10.6, play 1.01, teeth 0.95, walls 1.45.
- [ ] **Step 3: Run** `make test FIG=soyombo_ball` — only `SHAPES` fails, and only for body and cap. Re-record those two, with a
  comment saying why; run again — PASS.
- [ ] **Step 4: Commit** "soyombo_ball: ring height worked out, 10.6, the least that holds the ball with room to spare; its lock shared out equally".

### Before Task 5: the pull

Not for an agent: it takes hands, a printed body of today's (bridges 8 x 3.0 and 16 x 3.0) and a luggage scale. Only the
bridges rest on it: Tasks 1-4 and 6 need not wait.

- [ ] **Pull the flame,** square to its face, until it gives. Hold the body by the ring's far half, cap off, not by the moon: there the hoop may
  go first. Hook through the cord hole: near 25 N supports the model; at the
  tip: near 16 N. Note the N, the hook's place, and where it broke.
- [ ] **Broke at the bridge:** `safe_stress_mpa` = half of 2.0 x N (hole) or 3.1 x N (tip). Broke elsewhere: the bridge is stronger than
  that; use the number as a lower bound.
- [ ] **Choose `hand_force_n`** by the spec's picture and table, and by what the hoop bears: about 17 N held by the ring, 9 N by the moon. Write both, and the result, into the spec. Both stay in the section
  `Assumed`, their `why` saying which is now measured and which chosen.

**Task 5 does not start without this.** If it is late, do Task 6's Steps 2 and 3 first; its two tests
need the bridges, so they and the rest come after Task 5. No printed body to spare: print one of today's.

### Task 5: Bridges

Widths and stresses below are for 25 N and 25 MPa; with other numbers, work them out again first: the two widths, the two
`relief_edge_height_mm` controls, the room's lower end and, in Task 6, what fails at a sun of 12.

**Files:**
- Modify: `design.py`, `solved.lock`, `test_soyombo_ball.py` in `figures/soyombo_ball/`

**Found while building Task 2:** `worst_stress`, run to the flame's very tip, gives 25.2 MPa 2 mm from it with bridges for 25 N (the
moon 24.4), not 25.0 at the ring; with a relief edge of 3.0, 31.7 there, not 29.3 at the cord hole; with 2.5, 38.6 at the hole, not
39.5. So close to where the pull acts a beam's formula says little: settle first where the cuts stop, then check the numbers below.

- [ ] **Step 1: Write the failing tests.** `SPOILED` gains `({"relief_edge_height_mm": 3.0}, "bridges narrower than their parts")`,
  23.8 of 21.4 mm, and `({"relief_edge_height_mm": 2.5}, "moon and flame hold")`, 39.5 MPa (2), 25 mm out, at the cord
  hole. The extreme settings gain `{"relief_edge_height_mm": 0.0}`. And:

```python
YOURS = {k for title, names in DESIGN.sections.items() if title.startswith("Yours") for k in names}

def test_room_runs_to_its_end():        # `make solve` prints it: every one of yours is tried down to 0 and up to double
    room = DESIGN.lock().room()
    assert set(room) >= YOURS
    low = room["relief_edge_height_mm"]
    assert low.below == ["bridges narrower than their parts"] and 3.0 < low.lo < 3.8
    assert (room["meander_repeats"].hi, room["meander_repeats"].above) == (6, ["meander cells"])
```

- [ ] **Step 2: Put in** `hand_force_n` and `safe_stress_mpa`, the section `Assumed`, the three formulas in place
  of their stand-ins, and the rules "moon and flame hold" and "bridges narrower than their parts". No `assert` in `_build`.
  `test_webs_are_strong_enough` goes: the first of them covers it. Then
  `make solve FIG=soyombo_ball`. Expected: 13.3 and 15.2 mm wide, 3.8 thick (to 0.1).
- [ ] **Step 3: Run** `make test FIG=soyombo_ball` — only `SHAPES` fails, and only for the body. Re-record it; run again — PASS.
- [ ] **Step 4: Commit** "soyombo_ball: bridges as wide as a pull on the flame and moon asks".

### Task 6: Meander and pin

**Files:**
- Modify: `design.py`, `solved.lock`, `test_soyombo_ball.py` in `figures/soyombo_ball/`; the spec

- [ ] **Step 1: Write the failing tests**

```python
def test_only_ten_are_for_the_user_to_choose():
    picked = {k for k, v in DESIGN.vars.items() if v.source in ("choice", "override")}
    other = set(DESIGN.sections["Settled"]) | set(DESIGN.sections["Assumed"])
    assert len(YOURS) == 10 and len(other) == 7 and picked == YOURS | other      # none hidden

@pytest.mark.slow
@pytest.mark.parametrize("radius, repeats, fails", [(12.0, 4, ["wall round the cord", "moon and flame hold"]), (18.0, 6, [])])
def test_other_suns_work_out_by_themselves(radius, repeats, fails): ...
    # d = design(choices=...), not solved, as `solve` raises on what is to fail here: the rules named in
    # d.feasible(d._env(), "mesh") are `fails`, and no others
```

- [ ] **Step 2: Put in** the settled `meander_depth_in_cells` and `pin_length_in_suns`, and the two formulas in place of their stand-ins.
  Then `make solve FIG=soyombo_ball`. Expected: 0.65 deep, pin 15 long.
- [ ] **Step 3: Run** `make test FIG=soyombo_ball` — only `SHAPES` fails, and only for sun1, sun2 and pin. Re-record those; run again — PASS.
  Commit "soyombo_ball: meander and pin sized from the sun".
- [ ] **Step 4: Run** `make test-slicer FIG=soyombo_ball` — PASS.
- [ ] **Step 5: Set the spec's status** to done, with the numbers as solved. Commit "Soyombo ball constraints: built".
- [ ] **Step 6: `make figure FIG=soyombo_ball`**, one test print for all three, looked at in their order:
  - height and lock: does the sun roll, and stay in (stuck, raise `sun_gap_mm`, loose, lower it, and solve again)? Does the cap turn, click and hold?
  - bridges: pull the flame and a horn of the moon to `hand_force_n` on the scale: do they hold?
  - meander and pin: is the relief sharp? Do the halves press together, level and tight?

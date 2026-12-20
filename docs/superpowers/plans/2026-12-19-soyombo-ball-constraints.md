# Soyombo Ball Constraints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Define `soyombo_ball` by variables and rules, and work out its ring height.

**Architecture:** Four main parts: sun, ring, moon, flame. Moon and flame are flat art made solid by
one engine step, `ridge`. Art, parts and the connectors between them are separate modules. Geometry moves to functions of explicit numbers; `design.py` holds
the numbers and rules; `model.py` builds from `solved.lock`. The refactor keeps every
shape (height held at 11); the last task puts the formulas in.

**Tech Stack:** Python, manifold3d, numpy, scipy, `ulzy3d.design`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-soyombo-ball-constraints-design.md`

## Global Constraints

- Follow `figures/naslakh_ball_twist/design.py` in layout, section comments and tone.
- Figures import the engine, never each other; the engine imports no figure.
- Every `Var` has a source other than `fixed` and a `why`; every rule a `basis` and a `why`.
- Move the reasons now in `model.py`'s comments into `why=`; do not lose any.
- Nothing is searched: no `free`, no `pinned`. `ulzy3d.design` gains only Task 5's additions.
- Variable names, meanings and sections exactly as in the spec's Variables; `design.py` follows its order,
  with the limits first: the engine refuses a variable derived from one listed after it.
- Shapes hold to `rel=1e-5` (spec, Safety net) through Task 5, but for two
  re-recordings: the body in Task 2, body and cap in Task 4.
- No bare number in a formula, but for geometry's own (halves, the three layers of the lock). What is picked is a
  variable under `Settled` or `Assumed`, where `make solve` shows it.
- Art carries no millimetres; each SVG holds the `ring` it is drawn against, and nothing else says its unit; the steps that make it solid know no art by name.

## Review Focus

- Heights where the mouth does not hold the ball at all: `play` is infinite, not a NaN or an error (Task 1).
- Extreme settings (no margin, a 6 mm sun, a 2 mm ring wall): a named rule fails, nothing raises (Task 6).
- The joint's defaults changed later: the lock is refused as stale (Task 5).
- A smaller or larger `ball_r`: ring, moon and flame follow it, with no leftover 15 or 19.3 (Task 4).
- `meander_repeats` arrives as a float from the env: used as an int where it counts (Task 4).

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

### Task 3: The Art record

**Files:**
- Create: `src/ulzy3d/art.py`, `src/ulzy3d/drawings/flame.svg`, `src/ulzy3d/drawings/moon.svg`,
  `tests/test_art.py`
- Modify: `src/ulzy3d/emblem.py` (`FLAME`, `MOON`), `src/ulzy3d/ornaments.py` (`MEANDER`),
  `src/ulzy3d/relief.py` (`raised`), `tests/test_relief.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class Art:
    name: str
    draw: Callable[[], CrossSection]
    pieces: int | None = 1                      # None: any number
    holes: int = 0
    convex: bool = False                        # each piece
    tile: tuple[float, float] | None = None     # repeats along x; drawn within (0, 0)..tile
    anchors: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    radii: Mapping[str, float] = field(default_factory=dict)      # of the same circles
    outline: CrossSection                       # cached property
    def check(self) -> list[str]                # each error starts with the name
    def place(self, scale, at=(0, 0), turn=0.0, round_r=0.0) -> CrossSection    # mm; scaled, turned, moved, points rounded
    def anchor(self, name, scale, at=(0, 0), turn=0.0) -> np.ndarray            # as place moves it
    def on_ring(self, radius, size=1.0, about="ring") -> tuple[float, tuple[float, float]]
        # (scale, at) for `place`: k = radius / radii["ring"]; scale = k * size; at = k * (a - ring) - scale * a, with
        # a the anchor `about`, which so stays where it is drawn at any size. ValueError without a ring
    def ground(self) -> CrossSection            # tile less outline; ValueError without a tile
    def digest(self) -> str                     # 12 hex of sha256: sorted contours to 1e-4, frame, anchors, radii

def svg_art(path: Path, **frame) -> Art
    # name = the file's stem; outline from id="outline", anchors and radii from circles' ids; y turned up
    # path commands M L C A Z, absolute and relative; cubics in 16 steps, arcs 160 sides to a circle
    # (A with rx != ry refused). Even-odd by hand, CrossSection only fills positive: each contour
    # turned counterclockwise, then out = (out - c) + (c - out)
def grid_art(name, rows: Sequence[str], **frame) -> Art      # 1 = a cell; '#' drawn; first row on top
raised(section: CrossSection, height, bevel) -> Manifold     # relief.py; each piece convex, else ValueError
```

  `FLAME = svg_art(DRAWINGS / "flame.svg")`, `MOON` likewise. Each with its `ring`, r 112: the moon's at (0, 0), with
  `cradle` at (0, -112 * 7/6); the flame's at (0, -(62 + 112 * 7/6)), the bulb's centre being (0, 0). Six decimals.
  Draw both files once from today's code: `spline`'s segments are cubics, so each is one `C`; the
  moon is two `A`. Check the built wheel holds the SVGs (`uv build`, then list it).
  `MEANDER = grid_art("meander", ORNAMENT1[1:-1], pieces=3)`. `raised` is, for each piece, the hull of the outline
  at 0 and at `height - bevel`, and of it offset inward by `bevel` (miter) at `height`.

- [ ] **Step 1: Write the failing tests**

```python
def test_shared_art_keeps_to_its_frame():
    for a in (emblem.FLAME, emblem.MOON, ornaments.MEANDER):
        assert not a.check(), a.name

@pytest.mark.parametrize("change, says", [
    (dict(draw=lambda: FLAME.outline - CrossSection.circle(5)), "hole"),
    (dict(draw=lambda: FLAME.outline + CrossSection.circle(5).translate((300, 0))), "2 outlines"),
    (dict(convex=True), "convex"),
    (dict(tile=(10.0, 10.0)), "tile"),
])
def test_art_out_of_its_frame_is_named(change, says):
    errs = replace(FLAME, **change).check()
    assert errs and errs[0].startswith("flame") and says in errs[0]

def test_drawings_are_todays_shapes():
    def off(a, b): return (a - b).area() + (b - a).area()
    (yo, ro), (yi, ri) = moon_circles(112.0)
    assert off(FLAME.outline, flame_section(1.0, 0.0)) < 1e-3 * FLAME.outline.area()
    assert off(MOON.outline, disc(yo, ro) - disc(yi, ri)) < 1e-3 * MOON.outline.area()
    assert FLAME.anchors["foot"] == (0, -62) and FLAME.anchors["cord"] == (3.5, 60)

def test_drawn_against_the_ring_is_todays_place_at_any_size():
    for a, about, way in ((FLAME, "foot", 1), (MOON, "cradle", -1)):
        for size in (1.0, 0.9, 1.2):
            at = a.anchor(about, *a.on_ring(19.3, size, about))
            assert at == pytest.approx((0, way * 19.3 * 7 / 6), abs=1e-4)
    assert FLAME.anchor("cord", *FLAME.on_ring(19.3)) == pytest.approx((0.603125, 43.539881), abs=1e-4)

SQUARE = '<path id="outline" d="M0,0 L4,0 L4,4 L0,4 Z"/>'

@pytest.mark.parametrize("body, says", [
    ('<g transform="scale(2)">' + SQUARE + "</g>", "transform"),
    (SQUARE.replace("<path", '<path transform="scale(2)"'), "transform"),
    ('<path id="outline" d="M0,0 Q1,1 2,0 Z"/>', "Q"),
    ('<path id="outline" d="M0,0 A2,1 0 0 1 4,0 Z"/>', "ellipse"),
    ('<path id="outline" d="M0,0 L4,0 L4,4"/>', "not closed"),
    ('<circle id="cord" cx="0" cy="0" r="1"/>', "no outline"),
    (SQUARE + "<text>x</text>", "<text>"),
])
def test_svg_that_would_be_half_read_is_refused(tmp_path, body, says): ...   # ValueError with file and `says`

def test_inkscapes_layers_and_notes_are_read_through(tmp_path): ...
    # SQUARE inside <g inkscape:label="Layer 1">, beside <sodipodi:namedview/> and empty <defs/>: area 16

def test_svg_direction_and_relative_commands_do_not_matter(tmp_path): ...
    # SQUARE, the same backwards, and "m0,0 l4,0 l0,4 l-4,0 z": area 16 each, y from -4 to 0; with an inner
    # square 1 to 2 in the same path, either direction: area 15

def test_grid_rows_must_be_equally_long():
    with pytest.raises(ValueError, match="rows"): grid_art("bad", ("#..", "#."))

def test_place_scales_turns_then_moves():
    a = Art("dot", lambda: CrossSection.square((1, 1)), anchors={"corner": (1, 0)})
    assert a.place(2, at=(5, 0), turn=90).bounds() == pytest.approx((3, 0, 5, 2))
    assert a.anchor("corner", 2, at=(5, 0), turn=90) == pytest.approx((5, 2))

def test_digest_tells_a_redrawing():
    moved = replace(FLAME, anchors={**FLAME.anchors, "cord": (4, 60)})
    redrawn = replace(FLAME, draw=lambda: FLAME.outline.scale((1.01, 1)))
    assert replace(FLAME).digest() == FLAME.digest()
    assert len({FLAME.digest(), moved.digest(), redrawn.digest()}) == 3

def test_raised_is_flat_on_top_with_a_bevelled_edge():
    m = raised(CrossSection.square((10, 10)), height=3, bevel=0.5)
    assert m.volume() == pytest.approx(10 * 10 * 2.5 + (100 + 81 + 90) / 3 * 0.5, rel=1e-4)
    with pytest.raises(ValueError, match="convex"): raised(MOON.outline, 3, 0.5)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_art.py tests/test_relief.py` — FAIL, no `ulzy3d.art`.
- [ ] **Step 3: Implement**, with the standard library's `xml.etree`, no new dependency. Leave `flame_section`, `moon_circles` and `ORNAMENT1` as they are:
  spinner, gear, twist and the naslakh ball use them.
- [ ] **Step 4: Run** the same — PASS; `uv run pytest tests/test_figures.py` — PASS (the engine
  imports no figure).
- [ ] **Step 5: Commit** "Art: flat drawings with the ring they are drawn against, a frame and anchors; shared ones named".

### Task 4: Art, parts, connectors

**Files:**
- Create, in `figures/soyombo_ball/`: `art.py`, `parts.py`, `connectors.py`, `figure.py`,
  `drawings/rays.svg`
- Modify: `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`

**Interfaces** (lengths mm; bodies are today's, with globals made arguments):

```python
# art.py: the list of all art on this figure
from ulzy3d.emblem import FLAME, MOON
from ulzy3d.ornaments import MEANDER
RAYS: Art                  # svg_art, pieces=None, convex. Today's 24, every 15 deg, long first at the top.
                           # Each two arcs and their two common tangents, about (0, R - 0.6) r 2.1
                           # and (0, R + out - 0.6) r 0.6, for R = 19.3; out 5 and 2.8 by turns.
                           # All times 112 / 19.3, with `ring` r 112 and `halo` r 17.6 * 112 / 19.3, both at (0, 0)
ART = (FLAME, MOON, MEANDER, RAYS)

# parts.py
@dataclass(frozen=True)
class Sun:   dome: Manifold; pin: Manifold     # two of the domes
@dataclass(frozen=True)
class Ring:  hoop: Manifold; cap: Manifold
def sun(ball_r, foot, pin_r, pin_l, pin_deep, pin_play, band: Art, band_n, band_cut, band_wall) -> Sun
def ring(socket, rays: CrossSection, halo_r, halo_d) -> Ring    # placed, in mm
def hang_hole(at, r, bevel, outline: np.ndarray, edge, slope, height) -> Manifold
def band_cell(ball_r, band: Art, n: int) -> float   # narrowest: c = 2*pi/(n*cols); ball_r*c/cosh(rows/2*c)

# connectors.py: knows sizes and places, imports neither art nor parts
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
    # bisected; ends: y of the bridge's two ends, each asked. Cached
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

def test_least_width_just_holds():
    tip = np.array([[0.0, 37.2]])
    w = connectors.least_width(3.8, tip, (0.0, 3.2), 25, 25)
    assert connectors.bridge_stress(w, 3.8, tip, 25) == pytest.approx(25, rel=1e-4)

def test_art_is_listed_and_in_its_frame():
    assert [a.name for a in art.ART] == ["flame", "moon", "meander", "rays"]
    assert not [e for a in art.ART for e in a.check()]

def test_band_cells():
    assert parts.band_cell(15.0, art.MEANDER, 6) == pytest.approx(1.278, abs=1e-3)
    assert parts.band_cell(15.0, art.MEANDER, 8) == pytest.approx(0.969, abs=1e-3)

def test_pieces_are_made_only_when_asked_for():
    def make(): raise AssertionError("built")
    p = figure.BallSoyombo(f.SOCKET, make, pin_l=16.0, moon_d=51.5, flame_outline=None,
                           hang_at=(0, 0), bridges=None)
    assert p.part_names() and p.summary()
```

- [ ] **Step 2: Run them** — FAIL, no module `art`.
- [ ] **Step 3: Write `art.py`**, then `parts.py`, `connectors.py` and `figure.py`. `model.py` keeps
  its constants for now and passes them in. Adapt the existing tests to the new calls, keeping what
  each asserts.
- [ ] **Step 4: Look for leftovers.** `grep -nE "\b(15|19\.3|112)\b" figures/soyombo_ball/{parts,connectors,figure}.py`
  finds no size that should have been an argument.
- [ ] **Step 5: Run** `make test FIG=soyombo_ball` — PASS but for body and cap, whose arcs are
  finer. Check that old and new differ by under 4 mm^3 in all for the cap and 3 for the body, then
  re-record both. Domes and pin unchanged.
- [ ] **Step 6: Commit** "soyombo_ball: art, parts and connectors apart".

### Task 5: The design, height held at 11

**Files:**
- Create: `figures/soyombo_ball/design.py`, `figures/soyombo_ball/solved.lock` (by `make solve`)
- Modify: `figures/soyombo_ball/model.py`, `figures/soyombo_ball/test_soyombo_ball.py`,
  `src/ulzy3d/limits.py`, `src/ulzy3d/design/`, `tests/test_design.py`,
  `figures/naslakh_ball_twist/solved.lock` (solved again, for the new limits)

**Interfaces:**
- Consumes: Task 1's `play`, Task 4's `art`, `parts`, `connectors`, `figure`.
- Produces, in `ulzy3d.design`: `calc(fn: Callable[..., float], *args: Expr | float) -> Expr`, for roots and
  rounding, with a `__str__` naming `fn` and its arguments, as a lock writes rules down; `Design(..., sections:
  Mapping[str, tuple[str, ...]] = {})`: every variable in exactly one section when given, else
  ValueError; `explain` then prints the variables by section, in order, each with its source in
  brackets as now, and the rules by basis after; `explain(room=False, all=False)`, `room` as it is: without `all`, sections whose name
  starts with `Worked out` or `Limits` are left out, with a line saying how many variables, and so are numbers
  outside a `Yours` section from the room's. Without sections, as today. Tests in `tests/test_design.py`.
- Produces: `design(*, choices: Mapping[str, float] = {}, **art: Art) -> Design`, `DESIGN`; lock variant `"base"`.
  `choices` puts other values in place of choices, by name (another name: ValueError), for tests and
  trials. `art` swaps drawings by
  keyword (`flame`, `moon`, `meander`, `rays`); `drawn` holds each one's `digest()`.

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
`front_mm` 2.8 (the hoop's wall, 1.35, and the floor, 4.0, are what is left). Task 6 puts in the formulas. The rule
"moon and flame hold" waits for Task 6: today's bridges do not pass it (the moon's meets 32 MPa, the flame's 79, for 25). `_build` passes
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
    ({"rays": LONG_RAYS}, "rays clear"),            # scaled by 1.25: tips 30 mm out, not 24
    ({"rays": LONG_RAYS}, "socket works"),          # the cap jams
    ({"flame": LEANING}, "hangs upright"),          # `cord` at (10, 60): 2.27 deg
    ({"flame": HOLED}, "art fits its frame"),
    ({"flame": FAR_OFF}, "bridges join"),           # its outline 60 units further from the ring
]

@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED)
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule): ...
    # design(choices=..., **art) with the change; its env at "mesh": `rule` is among those that fail

def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule in SPOILED} == {c.name for c in DESIGN.constraints}

def test_names_say_their_units():
    ends = {"mm": "_mm", "deg": "_deg", "N": "_n", "MPa": "_mpa"}
    for k, v in DESIGN.vars.items():
        if v.source != "limit":
            assert k.endswith(ends.get(v.unit, "")) and (v.unit or not k.endswith(tuple(ends.values()))), k

def test_lock_is_stale_when_the_joints_defaults_change():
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
  tests a rule now covers: overlap, pin fit, hanging tilt and hole wall, bridges, ray clearance. Keep
  the cord passing through, rays' height, and all the others.
- [ ] **Step 6: Run** `make test FIG="soyombo_ball naslakh_ball_twist"` and `uv run pytest tests/test_figures.py
  tests/test_design.py` — PASS, shapes unchanged.
- [ ] **Step 7: Commit** "soyombo_ball: defined by its constraints, height held at 11, locked".

### Task 6: The height and the rest worked out

**Files:**
- Modify: `design.py`, `solved.lock`, `test_soyombo_ball.py` in `figures/soyombo_ball/`; the spec

- [ ] **Step 1: Change the test:** `DESIGN.lock().env["ring_height_mm"] == pytest.approx(10.6)`. Add:

```python
def test_the_lock_has_no_weak_layer():
    s = f.PIECE.socket
    ledge = s.rim - (s._cone - s.collar_r - s.fit)
    assert (s.height - s.rim, ledge, s.floor) == pytest.approx((2.8, 2.6, 2.8))
    assert (s.collar, s.outer_r - s.channel_r) == pytest.approx((1.45, 1.45))
```

And the figure follows its sun:

```python
def test_only_ten_are_for_the_user_to_choose():
    picked = {k for k, v in DESIGN.vars.items() if v.source in ("choice", "override")}
    yours = {k for title, names in DESIGN.sections.items() if title.startswith("Yours") for k in names}
    other = set(DESIGN.sections["Settled"]) | set(DESIGN.sections["Assumed"])
    assert len(yours) == 10 and len(other) == 7 and picked == yours | other      # none hidden

# and SPOILED gains ({"relief_edge_height_mm": 2.5}, "moon and flame hold"): 39.5 MPa (2), 25 mm out, at the cord hole

@pytest.mark.parametrize("choices", [{"fall_out_margin_mm": 0.0}, {"sun_radius_mm": 6.0}, {"ring_wall_mm": 2.0}])
def test_extreme_settings_are_refused_or_fine_but_never_an_error(choices): ...
    # design(choices=choices): feasible(env, "mesh") returns a list, each entry beginning with a rule's name

@pytest.mark.slow
def test_more_margin_is_a_higher_ring_and_less_play(): ...
    # `fall_out_margin_mm` 0.6, solved "mesh": 11.2, and sun_in_out_play_mm 0.94 (0.005)

@pytest.mark.slow
@pytest.mark.parametrize("gap, height", [(0.35, 11.0), (0.40, 11.2)])
def test_a_wider_gap_is_one_change(gap, height): ...
    # the case this design is for: `sun_gap_mm` alone changed, solved "mesh": `ring_height_mm` == height,
    # ring_radius_mm == 19 + gap, and every other choice as it was

@pytest.mark.slow
@pytest.mark.parametrize("radius, repeats, fails", [(12.0, 4, ["wall round the cord", "moon and flame hold"]), (18.0, 6, [])])
def test_other_suns_work_out_by_themselves(radius, repeats, fails): ...
    # those two choices changed, solved "section"; then every rule but `fails` holds at "mesh"
```

  Run — FAIL: 11, and (2.8, 1.75, 4.0).
- [ ] **Step 2: `ring_height_mm` becomes a `calc`:** `height_to_hold`, up to a whole layer, less 1e-6 of
  one for rounding. Then `make solve FIG=soyombo_ball`. Expected: 10.6, play 1.01.
  In the same step Task 5's ten stand-ins give way to the spec's formulas, and the rule
  "moon and flame hold" goes in, with the spec's two asserts in `_build`: `socket.hold >= margin` and each
  `bridge_stress <= safe_stress`, both to 1e-6. Expected: 13.3 and 15.2 mm wide, 3.8 thick (to 0.1).
- [ ] **Step 3: Re-record `SHAPES`** once, with a comment saying why. All parts
  change: body and cap by height, lock and bridges; the domes by the meander's depth (0.7 to 0.65)
  and the pin's hole; the pin by its length (16 to 15).
- [ ] **Step 4: Run** `make test FIG=soyombo_ball`, then `make test-slicer FIG=soyombo_ball` — PASS.
- [ ] **Step 5: Set the spec's status** to done, with the numbers as solved.
- [ ] **Step 6: Commit** "soyombo_ball: ring height worked out, 10.6, the least that holds the ball with room to spare; all but ten numbers worked out".
- [ ] **Step 7: `make figure FIG=soyombo_ball`**, for a test print: does the sun roll, and stay in (if it sticks, raise `sun_gap_mm` and solve again)? Does the cap turn, click and hold?
  Bend the flame's tip front to back, then a horn of the moon: do the bridges hold?

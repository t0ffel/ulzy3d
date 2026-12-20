# Art as Drawings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Flame, moon and rays as SVG drawings, made solid by two general engine steps; `soyombo_ball`'s `Drawings` are filled from them, and it looks the same.

**Architecture:** `Art` records a flat drawing, the ring it is drawn against and its frame; `svg_art` and `grid_art`
load it. `relief.ridge` and `relief.raised` give depth to any outline. All art is the engine's; the figure's `drawings.py` lists what it uses, sizes it and hands it to the design.

**Tech Stack:** Python, manifold3d, numpy, scipy, `xml.etree`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-art-drawings-design.md`

## Global Constraints

- Second: starts when the constraints plan is done and its figure printed. Before Task 1, bring this branch up to that work.
- Figures import the engine, never each other; the engine imports no figure. No new dependency.
- All art is in the engine, `src/ulzy3d/drawings/` and `ornaments.py`; no figure holds a drawing.
- Art carries no millimetres; each SVG holds the `ring` it is drawn against, and nothing else says its unit; the steps that make it solid know no art by name.
- Shapes hold to `rel=1e-5` (spec, Safety net), but for two re-recordings: the body in Task 1, body and cap in Task 3.

## Review Focus

- An SVG saved by Inkscape: layers and its own notes read through, a transform refused by name (Task 2).
- A drawing with no `ring`: `on_ring` raises, naming the file (Task 2).
- An outline drawn backwards, or with a hole: same shape either way; `ridge` refuses the hole (Tasks 1, 2).
- Another ring radius or size: flame, moon, rays and halo all follow, at the drawn distance (Task 3).
- The installed package holds the SVG files (Task 2).

---

### Task 1: One ridge for flame and moon

**Files:**
- Modify: `src/ulzy3d/relief.py`, `figures/soyombo_ball/parts.py`, `figures/soyombo_ball/test_soyombo_ball.py`
- Test: `tests/test_relief.py`

**Interfaces:**
- Consumes, of the constraints work: `parts.ridged_flame`, `parts.ridged_moon`, the test `SHAPES`.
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
- [ ] **Step 4: The ball's flame uses it.** `parts.ridged_flame` goes. Run the figure's tests — PASS, shapes unchanged. Commit
  "relief: ridge, the soyombo ball's flame made general".
- [ ] **Step 5: The ball's moon uses it** (`rounded(disc - disc)`), `parts.ridged_moon` and its two cones go. Check that old
  and new moon differ by under 1 mm^3 in all, then re-record `SHAPES["body"]`.
- [ ] **Step 6: Run** `make test FIG=soyombo_ball` — PASS. Commit "soyombo_ball: the moon ridged as
  the flame is".

### Task 2: The Art record

**Files:**
- Create: `src/ulzy3d/art.py`, `src/ulzy3d/drawings/flame.svg`, `src/ulzy3d/drawings/moon.svg`,
  `src/ulzy3d/drawings/rays.svg`, `tests/test_art.py`
- Modify: `src/ulzy3d/emblem.py` (`FLAME`, `MOON`, `RAYS`), `src/ulzy3d/ornaments.py` (`MEANDER`),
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
  `RAYS = svg_art(DRAWINGS / "rays.svg", pieces=None, convex=True)`: today's 24, every 15 deg, long first at the top. Each two arcs
  and their two common tangents, about (0, R - 0.6) r 2.1 and (0, R + out - 0.6) r 0.6, for R = 19.3; out 5 and 2.8 by
  turns. All times 112 / 19.3, with `ring` r 112 and `halo` r 17.6 * 112 / 19.3, both at (0, 0).
  Draw the three files once from today's code: `spline`'s segments are cubics, so each is one `C`; the
  moon is two `A`. Check the built wheel holds the SVGs (`uv build`, then list it).
  `MEANDER = grid_art("meander", ORNAMENT1[1:-1], pieces=3)`. `raised` is, for each piece, the hull of the outline
  at 0 and at `height - bevel`, and of it offset inward by `bevel` (miter) at `height`.

- [ ] **Step 1: Write the failing tests**

```python
def test_art_keeps_to_its_frame():
    for a in (emblem.FLAME, emblem.MOON, emblem.RAYS, ornaments.MEANDER):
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

def test_rays_are_24_and_the_halo_is_drawn_with_them():
    assert len(RAYS.outline.decompose()) == 24
    scale, _ = RAYS.on_ring(19.3)
    assert RAYS.radii["halo"] * scale == pytest.approx(17.6)

def test_grid_rows_must_be_equally_long():
    with pytest.raises(ValueError, match="rows"): grid_art("bad", ("#..", "#."))

def test_place_scales_turns_then_moves():
    a = Art("dot", lambda: CrossSection.square((1, 1)), anchors={"corner": (1, 0)})
    assert a.place(2, at=(5, 0), turn=90).bounds() == pytest.approx((3, 0, 5, 2))
    assert a.anchor("corner", 2, at=(5, 0), turn=90) == pytest.approx((5, 2))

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
- [ ] **Step 5: Commit** "Art: flat drawings with the ring they are drawn against, a frame and anchors; flame, moon, rays and meander named".

### Task 3: The ball uses its drawings

**Files:**
- Modify, in `figures/soyombo_ball/`: `drawings.py`, `parts.py`, `connectors.py`, `design.py`, `solved.lock`, `test_soyombo_ball.py`; the spec

**Interfaces:**

```python
# drawings.py: all art on this figure, listed
from ulzy3d.emblem import FLAME, MOON, RAYS
from ulzy3d.ornaments import MEANDER
ART = (FLAME, MOON, MEANDER, RAYS)
# the fields of `Drawings` stay, but for
moon: Callable[[float, float], CrossSection]       # an outline, as the flame's
cradle: Callable[[float], float]                  # y of its edge under the ring, at any size
art: tuple[Art, ...]                               # what the rule checks
# connectors.py
Bridges.moon_inner -> Bridges.cradle_y: float      # the moon's bridge ends flat, 1.5 mm past it
```

- [ ] **Step 1: Write the failing tests**

```python
def test_art_is_listed_and_in_its_frame():
    assert [a.name for a in drawings.ART] == ["flame", "moon", "meander", "rays"]
    assert drawings.DRAWINGS.art == drawings.ART and not [e for a in drawings.ART for e in a.check()]

def test_halo_is_where_the_drawing_has_it():
    assert drawings.DRAWINGS.halo_r(19.3) == pytest.approx(17.6)

# and SPOILED gains (HOLED, "art fits its frame"): DRAWINGS with a hole in the flame, in `flame` and `art` alike
```

- [ ] **Step 2: Run them** — FAIL, `drawings` has no `ART`.
- [ ] **Step 3: List `ART`** in `drawings.py`.
- [ ] **Step 4: Fill `DRAWINGS` from it,** each by `on_ring(ring_r, size, about)`: flame about `foot`, moon about `cradle`, rays and
  halo about `ring`; rays made by `raised`. Today's splines, circles and hulls leave `drawings.py`. The meander's ground is
  `MEANDER.ground()`. The moon's bridge takes `cradle_y`. Adapt the constraints' test of `moon`'s circles: its outline's
  distance to the ring is a sixth of the ring's radius.
- [ ] **Step 5: Add the rule** "art fits its frame", section tier, basis function, and `make solve FIG=soyombo_ball`: the lock is
  stale, as hashes and rules changed. Every value stays, but that the two bridges' widths may move by a hair with the finer outlines.
- [ ] **Step 6: Run** `make test FIG=soyombo_ball` — PASS but for body and cap, whose arcs are
  finer. Check that old and new differ by under 4 mm^3 in all for the cap and 3 for the body, then
  re-record both. Domes and pin unchanged.
- [ ] **Step 7: Run** `uv run pytest tests/test_art.py tests/test_relief.py tests/test_figures.py` and `make test FIG=soyombo_ball` — PASS. Set the spec's status to done.
- [ ] **Step 8: Commit** "soyombo_ball: flame, moon and rays from their drawings".

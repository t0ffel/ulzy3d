# Art as Drawings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Flame, moon and rays as SVG drawings that can be redrawn without touching code; `soyombo_ball`'s `Drawings` are filled from them, and it looks the same. The spinner shares the flame.

**Architecture:** `Art` records a flat drawing, the ring it is drawn against, its marks and what a redrawing must keep; `svg_art`
loads it. `relief.ridge` gives depth to flame and moon, the existing `emblem.slab` to the rays. All art is the engine's; the figure's
`drawings.py` sizes it and hands it to the design.

**Tech Stack:** Python, manifold3d, numpy, scipy, `xml.etree`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-art-drawings-design.md`

## Global Constraints

- Second: starts when the constraints plan is done and its figure printed. Before Task 1, bring this branch up to that work. Task 1
  needs no SVG and can be a pull request of its own.
- Figures import the engine, never each other; the engine imports no figure. No new dependency.
- All art is in the engine, `src/ulzy3d/drawings/` and `ornaments.py`; no figure holds a drawing.
- Art carries no millimetres; each SVG holds the `ring` it is drawn against, and nothing else says its unit; the steps that make it solid know no art by name.
- No kept test pins how a drawing looks: only what it must keep. That it is today's shape is checked once, in Task 2.
- Shapes hold to `rel=1e-5` (spec, Safety net), but for two re-recordings: the body in Task 1, body and cap in Task 3.

## Review Focus

- A mark left out, or left behind when the outline moved: named by `check`, with the file's name (Task 2).
- An SVG saved by Inkscape: layers and its own notes read through, a transform refused by name (Task 2).
- An outline drawn backwards, or with a hole: same shape either way; `along`, and so `ridge`, refuses the hole (Tasks 1, 2).
- A redrawn flame and moon, the moon not of circles, the flame at another distance: every rule holds, no code changed (Task 3).
- Another ring radius or size: flame, moon, rays and halo all follow, at the drawn distance (Task 3).
- The installed package holds the SVG files (Task 2).

---

### Task 1: One ridge for flame and moon

**Files:**
- Modify: `src/ulzy3d/relief.py`, `figures/soyombo_ball/parts.py`, `figures/soyombo_ball/test_soyombo_ball.py`, and whatever calls the moved functions
- Test: `tests/test_relief.py`

**Interfaces:**
- Consumes, of the constraints work: `parts.along`, `to_edge`, `_within`, `ridged_flame(outline, edge, slope)`, `ridged_moon`, the test `SHAPES`.
- Produces, in `ulzy3d.relief`, the first four moved as they are:

```python
along(section: CrossSection, step: float = 0.2) -> np.ndarray   # (n, 2), evenly spaced, ccw; ValueError unless one outline, no holes
to_edge(p: np.ndarray, edge: np.ndarray) -> np.ndarray          # distances from the closed line
ridge(outline: np.ndarray, edge: float, slope: float) -> Manifold       # `outline` as `along` gives it
```

- [ ] **Step 1: Write the failing tests**

```python
def test_ridge_rises_from_the_edge_to_the_middle():
    disc = ridge(along(CrossSection.circle(10, 160)), edge=3.0, slope=0.5)      # a low cone on a drum
    assert disc.bounding_box()[5] == pytest.approx(3 + 0.5 * 10, abs=0.02)
    assert disc.slice(2.9).area() == pytest.approx(np.pi * 100, rel=2e-3)
    bar = ridge(along(CrossSection.square((20, 6))), edge=2.0, slope=1.0)
    assert bar.bounding_box()[5] == pytest.approx(5.0, abs=0.02)

HOLED = CrossSection.circle(10) - CrossSection.circle(5)
TWO = CrossSection.circle(1) + CrossSection.circle(1).translate((5, 0))

@pytest.mark.parametrize("section", [HOLED, TWO, CrossSection()])
def test_along_takes_one_outline_without_holes(section):
    with pytest.raises(ValueError, match="one outline"):
        along(section)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_relief.py -k "ridge or along"` — FAIL, no `ridge`.
- [ ] **Step 3: Move** `along`, `to_edge`, `_within` and `ridged_flame`, now `ridge`, there; its error no longer says "the flame's".
- [ ] **Step 4: The ball's flame uses it.** Run the figure's tests — PASS, shapes unchanged. Commit
  "relief: ridge, the soyombo ball's flame made general".
- [ ] **Step 5: The ball's moon uses it**: `ridge(along(rounded(disc - disc)), ...)`. `parts.ridged_moon` and its two cones go. Check that old
  and new moon differ by under 1 mm^3 in all, then re-record `SHAPES["body"]`.
- [ ] **Step 6: Run** `make test FIG=soyombo_ball` — PASS. Commit "soyombo_ball: the moon ridged as
  the flame is".

### Task 2: The Art record, and one flame

**Files:**
- Create: `src/ulzy3d/art.py`, `src/ulzy3d/drawings/flame.svg`, `src/ulzy3d/drawings/moon.svg`,
  `src/ulzy3d/drawings/rays.svg`, `src/ulzy3d/drawings/README.md` (the spec's "Redrawing one"), `tests/test_art.py`
- Modify: `src/ulzy3d/emblem.py` (`FLAME`, `MOON`, `RAYS`), `figures/soyombo_spinner/model.py`, its test

**Interfaces:**

```python
Where = Literal["edge", "inside", "circle"]
    # edge: within EDGE_TOL = 0.1 units of the outline, at x = 0; inside: within the outline; circle: about the ring's
    # centre, radius above 0

@dataclass(frozen=True)
class Mark:
    at: tuple[float, float]
    r: float

@dataclass(frozen=True)
class Art:
    name: str
    outline: CrossSection
    marks: Mapping[str, Mark]               # as drawn
    needs: Mapping[str, Where]              # as the code asks; `ring` is always needed, with a radius above 0
    pieces: int | None = 1                  # None: any number, but not 0. Holes never
    def check(self) -> list[str]            # each error starts with the name; a missing mark is one, not a KeyError
    def place(self, scale, at=(0, 0)) -> CrossSection       # mm; scaled, then moved
    def spot(self, mark, scale, at=(0, 0)) -> np.ndarray    # a mark, as place moves it
    def on_ring(self, radius, size=1.0, about="ring") -> tuple[float, tuple[float, float]]
        # (scale, at) for `place`: k = radius / ring.r; scale = k * size; at = k * (a - ring.at) - scale * a, with
        # a the mark `about`, which so stays where it is drawn at any size
    def gap(self, mark, radius) -> float    # mm from a ring of `radius` to the mark: k * |a - ring.at| - radius

def svg_art(path: Path, needs: Mapping[str, Where], pieces: int | None = 1) -> Art
    # name = the file's stem; outline from id="outline", marks from circles' ids; y turned up
    # path commands M L C A Z, absolute and relative; cubics in 16 steps, arcs 160 sides to a circle
    # (A with rx != ry refused). Even-odd by hand, CrossSection only fills positive: each contour
    # turned counterclockwise, then out = (out - c) + (c - out)
    # reads only: a file it can read but that breaks `needs` loads, and `check` names what is wrong
```

```python
# emblem.py
FLAME = svg_art(DRAWINGS / "flame.svg", needs={"foot": "edge", "cord": "inside"})
MOON = svg_art(DRAWINGS / "moon.svg", needs={"cradle": "edge"})
RAYS = svg_art(DRAWINGS / "rays.svg", needs={"halo": "circle"}, pieces=None)
```

  The files, six decimals. Each with its `ring`, r 112: the moon's at (0, 0), with
  `cradle` at (0, -112 * 7/6); the flame's at (0, -(62 + 112 * 7/6)), the bulb's centre being (0, 0), with `foot` at (0, -62) and `cord` at (3.5, 60).
  Rays: today's 24, every 15 deg, long first at the top. Each two arcs
  and their two common tangents, about (0, R - 0.6) r 2.1 and (0, R + out - 0.6) r 0.6, for R = 19.3; out 5 and 2.8 by
  turns. All times 112 / 19.3, with `ring` r 112 and `halo` r 17.6 * 112 / 19.3, both at (0, 0).
  `desc` in each: where it comes from, and that a mark's radius means nothing, `ring`'s and `halo`'s apart.

- [ ] **Step 1: Write the failing tests**

```python
ALL = (emblem.FLAME, emblem.MOON, emblem.RAYS)

def test_every_drawing_keeps_what_it_must():
    for a in ALL:
        assert a.check() == [], a.name
    files = {p.stem for p in emblem.DRAWINGS.glob("*.svg")}
    assert files == {a.name for a in ALL}                # none lies there unchecked

def without(mark): return {k: v for k, v in FLAME.marks.items() if k != mark}
def moved(mark, at): return {**FLAME.marks, mark: Mark(at, 1.0)}

@pytest.mark.parametrize("change, says", [
    (dict(outline=FLAME.outline - CrossSection.circle(5)), "hole"),
    (dict(outline=FLAME.outline + CrossSection.circle(5).translate((300, 0))), "2 outlines"),
    (dict(outline=CrossSection()), "0 outlines"),
    (dict(marks=without("ring")), "no ring"),
    (dict(marks=without("foot")), "no foot"),
    (dict(marks=without("cord")), "no cord"),
    (dict(marks=moved("foot", (0, -70))), "foot"),       # off the edge: left behind
    (dict(marks=moved("foot", (62, 0))), "foot"),        # on it, off the middle line
    (dict(marks=moved("cord", (50, 60))), "cord"),       # outside
])
def test_what_a_redrawing_lost_is_named(change, says):
    errs = replace(FLAME, **change).check()
    assert errs and errs[0].startswith("flame") and says in errs[0]

def test_a_halo_off_the_rings_centre_is_named(): ...     # RAYS, its halo at (5, 0), then with r 0

def test_at_any_size_it_stays_as_far_from_the_ring():
    for a, mark in ((FLAME, "foot"), (MOON, "cradle")):
        for size in (1.0, 0.9, 1.2):
            at = a.spot(mark, *a.on_ring(20.0, size, mark))
            assert np.hypot(*at) == pytest.approx(20.0 + a.gap(mark, 20.0), abs=1e-6)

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

def test_place_scales_then_moves():
    a = Art("dot", CrossSection.square((1, 1)), {"corner": Mark((1, 0), 1.0)}, needs={})
    assert a.place(2, at=(5, 0)).bounds() == pytest.approx((5, 0, 7, 2))
    assert a.spot("corner", 2, at=(5, 0)) == pytest.approx((7, 0))
```

- [ ] **Step 2: Run** `uv run pytest tests/test_art.py` — FAIL, no `ulzy3d.art`.
- [ ] **Step 3: Implement** the loader and `Art`, with the standard library's `xml.etree`, no new dependency.
- [ ] **Step 4: Draw the files once from today's code**, by a script that is not committed: `spline`'s segments are cubics, so each is
  one `C`; the moon is two `A`.
- [ ] **Step 5: Check them once against today's shapes**, by a script that is not committed, `off(a, b)` being the area of `a - b` plus that of `b - a`:
  flame against `flame_section(1.0, 0.0)`, moon against its `moon_circles(112.0)`, each under 1e-3 of the area. Rays: 24 pieces, on a ring of 19.3
  within 0.5 mm^2 of today's solid's `project()`, whose arcs are coarser, and the halo at 17.6. At 19.3, `foot` and `cradle` 22.516667 from the centre and `cord` at
  (0.603125, 43.539881), to 1e-4. Put the figures found in the commit's message.
- [ ] **Step 6: Run** the tests again — PASS; `uv run pytest tests/test_figures.py` — PASS (the engine
  imports no figure). Check the built wheel holds the SVGs (`uv build`, then list it). Commit "Art: flat drawings with the ring
  they are drawn against and marks that must be there; flame, moon and rays".
- [ ] **Step 7: The spinner's flame from `FLAME`.** Its `flame_section()` is `FLAME.place(FLAME_SCALE, (0, centre))`, with the bulb's
  radius read off `foot`, so that a redrawn flame still stands `FLAME_GAP` off the race. Its tongues' test finds the height of
  the side tips on the outline, for `SIDE_TIP`. Check once that the spinner's body holds its volume to 1e-5.
  Run `make test FIG=soyombo_spinner` — PASS. Commit "soyombo_spinner: its flame from the drawing".
  `emblem.flame_section` still serves the ball; it goes in Task 3. `moon_circles` stays, for spinner and gear; `BULB` for the gear.

### Task 3: The ball uses its drawings

**Files:**
- Modify, in `figures/soyombo_ball/`: `drawings.py`, `parts.py`, `connectors.py`, `design.py`, `model.py`, `solved.lock`, `test_soyombo_ball.py`; `src/ulzy3d/emblem.py`; the spec

**Interfaces:**

```python
# drawings.py: the fields of `Drawings` stay, but for
moon: Callable[[float, float], CrossSection]        # (ring_r, size): an outline, as the flame's
rays: Callable[[float], CrossSection]               # (ring_r): outlines; hashed as the flame's, no longer by a slice
gaps: Callable[[float], tuple[float, float]]        # (ring_r): mm from ring to moon, ring to flame; hashed
art: tuple[Art, ...]                                # what the rule checks; not hashed
def drawings_of(flame: Art = FLAME, moon: Art = MOON, rays: Art = RAYS, band=...) -> Drawings
DRAWINGS = drawings_of()
# connectors.py: Bridges
gap, moon_inner -> moon_gap: float; flame_gap: float        # the moon's bridge ends flat, at ring_r + moon_gap + INTO_MOON
# parts.py: the rays made solid where they are used
slab(rays, height, bevel).translate((0, 0, z))
# design.py
ring_distance_mm -> moon_distance_mm, flame_distance_mm     # each worked out, from `draw.gaps`
```

- [ ] **Step 1: Write the failing tests**

```python
def test_all_art_is_checked():
    assert [a.name for a in drawings.DRAWINGS.art] == ["flame", "moon", "rays"]

# and SPOILED gains (drawings_of(flame=HOLED), "drawings keep what they must")

def wide(a, by=1.08, up=0.0):
    """Redrawn: wider, and `up` units further from the ring, its marks moved along."""
    marks = {k: v if k == "ring" else Mark((v.at[0] * by, v.at[1] + up), v.r) for k, v in a.marks.items()}
    return replace(a, outline=a.outline.scale((by, 1)).translate((0, up)), marks=marks)

# the moon no longer made of circles, the flame a fifth of the ring away and not a sixth
REDRAWN = drawings_of(flame=wide(FLAME, up=112 / 5 - 112 / 6), moon=wide(MOON))

@pytest.mark.slow
def test_a_redrawing_goes_through_without_a_change_of_code():
    d = design(draw=REDRAWN)
    assert d.refused("mesh") == []
    env = d.solve("section").env
    assert env["flame_distance_mm"] == pytest.approx(env["ring_radius_mm"] / 5)
    assert env["moon_distance_mm"] == pytest.approx(env["ring_radius_mm"] / 6)
    with pytest.raises(ValueError, match="stale lock"):
        d.lock()
```

  Adapt `solve("section").env` to what the constraints work gives a solved env by.

- [ ] **Step 2: Run them** — FAIL, `Drawings` has no `art`.
- [ ] **Step 3: Fill `DRAWINGS`,** each by `on_ring(ring_r, size, about)`: flame about `foot`, moon about `cradle`, rays and
  halo about `ring`; `gaps` by `Art.gap`. Today's circles, hulls, `APART`, `CORD` and the rays' numbers leave `drawings.py`, and `flame_section`, its
  splines and `SIDE_TIP` leave `emblem.py` (`grep -rn "APART\|flame_section\|SIDE_TIP\|RAY_LONG"` finds no use of the engine's or the ball's). The
  moon's diameter, for the summary, is its outline's width. Adapt the tests that read the moon's two circles, or the rays' numbers, to read outlines. LONG_RAYS, LEANING and FAR_OFF
  become outlines, FAR_OFF through `gaps` left as it is, so that the bridge falls short.
- [ ] **Step 4: Two distances for one,** in `design.py` and `connectors.py`. `grep -rn "ring_distance"` finds none after, and the constraints' spec's
  table says the same.
- [ ] **Step 5: Add the rule** "drawings keep what they must", section tier, basis function, and `make solve FIG=soyombo_ball`: the lock is
  stale, as hashes, variables and rules changed. Every value stays, but that the two bridges' widths may move by a hair with the finer outlines.
- [ ] **Step 6: Run** `make test FIG=soyombo_ball` — PASS but for body and cap, whose arcs are
  finer and whose rays have a stepped bevel. Check that old and new differ by under 8 mm^3 in all for the cap and 3 for the body, then
  re-record both. Domes and pin unchanged. If a rule refuses `REDRAWN`, see whether it assumes today's drawing, and mend the rule; only if it is right, draw
  `REDRAWN` milder, and write into the spec how far a redrawing may go.
- [ ] **Step 7: Follow `drawings/README.md` once** on a flame whose tongue is edited in an SVG editor, then undo it: do its five steps hold as written?
- [ ] **Step 8: Run** `uv run pytest tests/test_art.py tests/test_relief.py tests/test_figures.py`, `make test FIG=soyombo_ball` and
  `make test FIG=soyombo_spinner` — PASS. Set the spec's status to done.
- [ ] **Step 9: Commit** "soyombo_ball: flame, moon and rays from their drawings".

# Shared parts in the engine, and the naslakh ball brought level: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** What `soyombo_ball` and `naslakh_ball_twist` both need is in the engine once, and the naslakh ball refuses every setting it should.

**Architecture:** Engine first (Tasks 1-3), `ScrewBall` out of the way (4), the shared band (5), then the naslakh ball (6-8). Code is moved under recorded shapes and locks, so a
mistake shows at once. Each task can be merged alone.

**Tech Stack:** Python 3.11+, manifold3d, numpy, scipy, pytest; `uv run`.

**Spec:** `docs/superpowers/specs/2026-12-20-shared-parts-naslakh-design.md`

## Global Constraints

- `figures/soyombo_ball/solved.lock` does not change by a byte in any task: `git diff --exit-code origin/main -- figures/soyombo_ball/solved.lock`.
- The Soyombo ball's `SHAPES` hold to 1e-5 and are never recorded again.
- The naslakh twist solves to 76, stopped by `ground widths`, after every task. If it does not, stop and report.
- The engine imports no figure. `ulzy3d.design`'s own `__init__`, `core` and `solve` import no geometry.
- Constants and comments move with their code. Docstrings and comments in this repository's plain style.
- The bridges' strength code in `connectors.py` is not touched.
- A recorded number changes only where a step says so, in that step's commit, and the comment beside it says why and keeps the old one.
- No two full test runs at once: each takes about 11 GB (README).

## Review Focus

1. **A sign redrawn so that its ring is no circle.** Named by "drawings keep what they must", before anything is built; `design()` itself does not raise. (Tasks 6, 8)
2. **A meander's wall so steep that the cut never reaches its ground** (`wall + lat >= 90`), or so few repeats that `lat` does it. Refused, "cannot be built"; no
   traceback and no shallow cut. (Task 5)
3. **A band whose ground runs on from repeat to repeat, right round the ball.** No skin at any joint, the two halves' included. (Task 5)
4. **An old or a computed name as a setting**: `choices={"wall": 1.4}`, `{"notch_mm": 2}`. An error that lists what can be chosen. (Task 7)
5. **A sign drawn to another scale, or off the origin.** The same ball: the `ring` mark places it. (Task 6)

## Files

| File | After |
|---|---|
| `src/ulzy3d/band.py` | new: the band round a ball, `band_ground`, `band_ground_over`, `band_thin` |
| `src/ulzy3d/design/rules.py` | new: `prints` |
| `src/ulzy3d/design/core.py` | + `choose` |
| `src/ulzy3d/design/solve.py` | `refused` solves first; what cannot be built fails |
| `src/ulzy3d/drawings/__init__.py` | + `fingerprint` |
| `src/ulzy3d/drawings/naslakh.svg` | new |
| `src/ulzy3d/relief.py` | + `rounded` |
| `src/ulzy3d/piece.py` | + `SolidPiece`, `LoosePiece` |
| `src/ulzy3d/naslakh.py` | `NASLAKH`, `rings`, `sign_errors`; the strokes in code go |
| `src/ulzy3d/ball/features.py` | `band_cut`, groove, dimple and grip go |
| `src/ulzy3d/screwball.py`, `tests/test_screwball.py`, `figures/naslakh_ball_twist/sketch.py` | gone |
| `tests/balls.py`, `tests/test_band.py`, `tests/test_lattice.py`, `tests/test_naslakh.py` | new |
| `figures/soyombo_ball/*`, `figures/naslakh_ball_twist/*`, gear, spinner, twist | use the above |

---

### Task 1: Four small helpers into the engine

**Files:**
- Modify: `src/ulzy3d/drawings/__init__.py`, `src/ulzy3d/relief.py`, `src/ulzy3d/design/core.py`, `src/ulzy3d/design/__init__.py`
- Create: `src/ulzy3d/design/rules.py`
- Modify: `figures/soyombo_ball/{drawings,parts,design}.py`, `figures/naslakh_ball_twist/design.py`, `figures/soyombo_twist/model.py:93`
- Test: `tests/test_drawings.py`, `tests/test_relief.py`, `tests/test_design.py`

**Interfaces, produced:**
- `ulzy3d.drawings.fingerprint(*items: CrossSection | ArrayLike) -> str`
- `ulzy3d.relief.rounded(section: CrossSection, r: float, tidy: float = 0.005) -> CrossSection`
- `ulzy3d.design.rules.prints(limits: PrintLimits) -> Callable[[Env, Any], list[str]]`
- `ulzy3d.design.choose(name: str, vars: Mapping[str, Var], choices: Mapping[str, float]) -> None`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_drawings.py
def test_a_fingerprint_tells_shapes_and_numbers_but_not_the_last_bits_or_the_order():
    a, b = CrossSection.square((2, 1)), CrossSection.square((1, 1)).translate((5, 0))
    f = fingerprint(a + b, 0.5, [1, 2])
    assert len(f) == 12 and int(f, 16) >= 0
    assert f == fingerprint(b + a, 0.5 + 1e-9, [1.0, 2.0])
    turned = CrossSection([np.roll(a.to_polygons()[0], 1, axis=0)])     # starts at another corner
    assert fingerprint(turned) == fingerprint(a)
    assert fingerprint([-0.0]) == fingerprint([0.0])
    assert len({f, fingerprint(a, 0.5, [1, 2]), fingerprint(a + b, 0.6, [1, 2])}) == 3

# tests/test_relief.py
def test_rounded_takes_points_off_and_leaves_straight_edges():
    sq = CrossSection.square((10, 10), True)
    got = rounded(sq, 1.0)
    assert sq.area() - got.area() == pytest.approx(4 - np.pi, rel=0.02)
    assert np.allclose(np.ravel(got.bounds()), np.ravel(sq.bounds()), atol=0.01)

# tests/test_design.py
def test_choose_sets_what_was_picked_and_refuses_the_rest_by_name():
    v = {"a": choice(1.0), "b": override(2.0, 1.2), "c": derived(3.0), "l": limit(DEFAULT_LIMITS, "layer")}
    choose("toy", v, {"a": 5.0, "b": 6.0})
    assert [(v[k].lo, v[k].hi, v[k].value) for k in "ab"] == [(5.0,) * 3, (6.0,) * 3]
    for k in ("c", "l", "nope"):
        with pytest.raises(ValueError, match=rf"toy: '{k}' is no choice; those are \['a', 'b'\]"):
            choose("toy", v, {k: 1.0})

def test_prints_names_the_part(monkeypatch):
    monkeypatch.setattr(rules, "check_piece", lambda b, limits: {"lid": ["steep"], "box": []})
    assert rules.prints(DEFAULT_LIMITS)({}, None) == ["lid: steep"]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_drawings.py tests/test_relief.py tests/test_design.py`. Expected: import errors for the four names.
- [ ] **Step 3: Implement.**
  - `fingerprint`: `_contours` and `_rounded` move from `figures/soyombo_ball/drawings.py`. Each item becomes `_contours(item)` for a section, `_rounded(item)` otherwise;
    the digest is `sha256(repr(list_of_those).encode()).hexdigest()[:12]`. Exactly that form gives today's Soyombo hashes.
  - `rounded`: from `parts.py`, body as it is; `tidy=0` skips `simplify`.
  - `choose`: from the loop in the Soyombo's `design()`; takes variables whose `source` is `choice` or `override`.
  - `prints`: from `_prints`. `design/__init__.py` exports `choose`, not `prints`, which brings `printcheck` with it.
- [ ] **Step 4: Use them.** `Drawings.hashes` is one `fingerprint(...)` a key, items in today's order. The Soyombo design: `choose(NAME, v, choices)`, `prints(LIMITS)`, `relief.rounded`.
  The naslakh design: `prints(LIMITS)`; `_overhangs` goes. The twist's line 93: `rounded(sec, FLAME_TIP, tidy=0)`, so that its shape holds.
- [ ] **Step 5: Run** `make test-engine`, then `make test FIG="soyombo_ball naslakh_ball_twist soyombo_twist"`. Expected: PASS, no lock changed (`git status` shows none).
- [ ] **Step 6: Commit** "Engine: fingerprint, rounded, choose and prints, from the soyombo ball".

---

### Task 2: A base for pieces made of solids

**Files:**
- Modify: `src/ulzy3d/piece.py`, `src/ulzy3d/ball/figure.py`, `figures/soyombo_ball/figure.py`, `figures/soyombo_gear/model.py`, `figures/soyombo_spinner/model.py`
- Test: `tests/test_plate.py`

**Interfaces, produced:**
- `class SolidPiece`: needs `solids() -> dict[str, Manifold]`; gives `part_names() -> list[str]`, `parts() -> list[tuple[np.ndarray, np.ndarray]]`
- `class LoosePiece(SolidPiece)`: needs `assembled() -> dict[str, Manifold]` too; gives `loose = True`, `assembled_parts()`

- [ ] **Step 1: Write the failing test**

```python
def test_a_piece_of_solids_hands_on_its_meshes_in_order():
    class Fixed(SolidPiece):
        def solids(self): return {"b": Manifold.cube((1, 1, 1)), "a": Manifold.cube((2, 2, 2))}
    class Kit(LoosePiece):
        def solids(self): return {"b": Manifold.cube((1, 1, 1))}
        def assembled(self): return {"b": Manifold.cube((1, 1, 1)).translate((0, 0, 5))}
    assert Fixed().part_names() == ["b", "a"]
    assert [plate.volume(p) for p in Fixed().parts()] == pytest.approx([1, 8])
    assert not hasattr(Fixed(), "loose") and not hasattr(Fixed(), "assembled_parts")    # cli.py asks for them
    assert Kit.loose and Kit().assembled_parts()[0][0][:, 2].min() == pytest.approx(5)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_plate.py -k solids`. Expected: FAIL, no `SolidPiece`.
- [ ] **Step 3: Implement both in `piece.py`.** `Piece` stays the protocol; its docstring says who need not inherit: chains and twists.
- [ ] **Step 4: Use them.** `BallFigure` and `BallSoyombo` are `LoosePiece`, gear and spinner `SolidPiece`; their own copies of the methods go. `BallSoyombo`, gear and spinner **keep their own `part_names`**: those build nothing,
  and `test_pieces_are_made_only_when_asked_for` holds them to it.
- [ ] **Step 5: Run** `make test-engine`, then `make test FIG="soyombo_ball soyombo_gear soyombo_spinner naslakh_ball_twist"`. Expected: PASS.
- [ ] **Step 6: Commit** "piece: SolidPiece and LoosePiece, for figures made of solids".

---

### Task 3: `refused` solves first

**Files:** Modify `src/ulzy3d/design/solve.py`; Test `tests/test_design.py`

**Interfaces, produced:** `Design.refused(upto: Tier = "mesh", **override: float) -> list[str]`, as now, and where a searched variable has no value, neither its own nor in `override`, it is solved up to
`min(upto, "section")` with the overridden numbers standing, then the rules up to `upto` are asked at that value. `Infeasible.errors: list[str]`, each `"rule: error"`.

- [ ] **Step 1: Write the failing tests**

```python
def searching(build=lambda d, e: e["x"], top=6.0, mesh_top=99.0):
    x, a = free(0, 10, step=1.0), choice(1.0)
    return Design("q", {"x": x, "a": a}, maximize(x), build,
                  [Constraint("narrow", "section", lambda e, b: ["thin"] if b * e["a"] > top else []),
                   Constraint("whole", "mesh", lambda e, b: ["in two"] if b > mesh_top else [])])

def test_refused_solves_what_is_searched_first():
    assert searching().refused() == []                              # 10 fails, 6 holds
    assert searching().refused(a=2.0) == []                         # 3 does
    assert searching(top=-1.0).refused() == ["narrow: thin"]        # none does
    assert searching(mesh_top=5.0).refused() == ["whole: in two"]   # at the 6 the sections give
    assert searching(mesh_top=5.0).refused("section") == []

def test_refused_takes_a_given_value_as_it_is():
    assert searching().refused(x=7.0) == ["narrow: thin"]

def test_a_value_that_cannot_be_built_is_one_that_fails():
    def build(d, e):
        if e["x"] > 4: raise ValueError("no size")
        return e["x"]
    s = searching(build).solve()
    assert s.env["x"] == 4 and s.binding == ["cannot be built"]
    def never(d, e): raise ZeroDivisionError("no size")
    assert searching(never).refused() == ["cannot be built: no size"]
    with pytest.raises(Infeasible, match="cannot be built: no size"):
        searching(never).solve()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_design.py -k "refused or cannot_be_built"`. Expected: FAIL, `KeyError: 'x'`.
- [ ] **Step 3: Implement.** In `solve`, a check that raises `ValueError` or `ArithmeticError` is the one failure `("cannot be built", str(e))`. `refused` and `solve` share one search. A design without a search behaves as today. The docstrings say what "refused" means.
- [ ] **Step 4: Run** `make test-engine`, then `make test FIG="soyombo_ball naslakh_ball_twist"`. Expected: PASS, no lock changed.
- [ ] **Step 5: Commit** "design: refused solves what is searched, and a value that cannot be built is one that fails"

---

### Task 4: `ScrewBall` goes

**Files:**
- Create: `tests/balls.py`, `tests/test_lattice.py`, `tests/test_naslakh.py`
- Delete: `src/ulzy3d/screwball.py`, `tests/test_screwball.py`; `figures/naslakh_ball_straight/sketch.py` moves to `figures/naslakh_ball_twist/sketch.py`, over the first draft there
- Modify: `tests/test_ball.py`, `tests/test_golden.py`, `figures/naslakh_ball_twist/test_naslakh_ball_twist.py`, `src/ulzy3d/ball/features.py`, `figures/naslakh_ball_twist/sketch.py`, `README.md`

**Interfaces, produced** (tests only), in `tests/balls.py`, with the toy signs `cross`, `ringed`, `ringed_cut`:

```python
def toy_ball(sign: CrossSection, *, twist=60.0, foot_r=5.0, inset=0.92, rings=(1.0,), flats=None, notch=0.0,
             lip=1.5, sweep=0.0, bevel=0.0, band: tuple[str, ...] | None = None, band_n=6, band_depth=0.7) -> BallFigure
    """12 mm in radius, gap 0.2, 60 divisions, 96 segments; composed as the naslakh ball is, what is asked for only."""
```

- [ ] **Step 1: Write `toy_ball`, and move the golden toys to it**: "toy", "wide", "flat", "swept" and "banded". Run `uv run pytest tests/test_golden.py -k shapes`. Expected: PASS with `SHAPES` **as recorded**. This is the proof that it builds the same; if one fails, the composition is wrong, not the number.
- [ ] **Step 2: Byte hashes.** Where a toy's differs, since empty cuts left the composition, record it again and say so.
  "handy" and "grooved" go; a new toy "bevelled", `toy_ball(ringed(), foot_r=6.0, inset=0.8, rings=(0.65, 1.0), bevel=0.3)`, is recorded.
- [ ] **Step 3: Move the tests.** Lattice and `narrow` tests to `test_lattice.py`; the sign's two to `test_naslakh.py`; the rest, the band's too, to `test_ball.py`, over `toy_ball`, each asserting what it does now. What `ScrewBall` had is at: `sphere.radius`, `sphere.solid()`, `sphere.low`, `seam.lattice`, `seam.sections`, `screw.rate`,
  `top.chart.seen(r, R)`, `features`. Variants are built by another call, not `replace`. The groove, dimple and grip tests go. Run `uv run pytest tests/test_lattice.py tests/test_naslakh.py tests/test_ball.py tests/test_golden.py`. Expected: PASS.
- [ ] **Step 4: Delete** `ScrewBall`, the first sketch, and from `features.py`: `seam_groove`, `dimple_rim`, `dimple_cut`, `grip_cut`, `GROOVE_STEPS`, `DIMPLE_STEP`.
- [ ] **Step 5: The straight sketch** builds `DESIGN.build(DESIGN, {**DESIGN.lock().env, "twist": 0.0})` from the twisted ball's design, under its own name: `dataclasses.replace(ball, name="naslakh_ball_straight")`. It writes into `build/naslakh_ball_straight/` only. Its docstring says what changed: meander, flat, notch, sweep, bevels, and the black ring out to 18.81 mm, not 19.8. Add to the figure's tests:

```python
@pytest.mark.slow
def test_the_same_design_slides_straight_at_no_twist():
    assert DESIGN.refused(twist=0.0) == []
```

  Run `make sketch FIG=naslakh_ball_twist`, and look at the picture: the sign exact from above and below, the meander round the middle.
- [ ] **Step 6: README.** Layout: `design/rules.py`, `SolidPiece`; `screwball.py` out; `features.py`'s list. The straight sketch is "the same design without twist".
- [ ] **Step 7: Check nothing is left**: `grep -rnE "ScrewBall|screwball|seam_groove|dimple|grip_cut" src tests figures checks README.md`. Expected: nothing.
- [ ] **Step 8: Run** `make test-engine`, then `make test FIG=naslakh_ball_twist`. Expected: PASS; the twisted ball's shapes, hashes and lock as they were.
- [ ] **Step 9: Commit** "ScrewBall goes: the ball's steps and the design do all it did".

---

### Task 5: One band for both balls

**Files:**
- Create: `src/ulzy3d/band.py`, `tests/test_band.py`
- Modify: `figures/soyombo_ball/{parts,design,test_soyombo_ball}.py`, `figures/naslakh_ball_twist/{design.py,solved.lock,test_naslakh_ball_twist.py}`

Also `src/ulzy3d/ball/features.py`, where `band_cut` goes, and `tests/{balls,test_ball,test_golden}.py`, its last users; `README.md`'s layout.

**Interfaces, produced:**

```python
Band = tuple[CrossSection, float]   # ground and height, for a repeat 1 long, about y = 0: Drawing.ground()
def band_reach(band: Band, n: int, depth: float, wall_deg: float) -> float
def band_ground(ball_r: float, band: Band, n: int, depth: float, wall_deg: float, *, segments: int) -> Manifold
def band_ground_over(ball_r: float, band: Band, n: int, depth: float, wall_deg: float, *, segments: int) -> Manifold
def band_thin(ball_r: float, band: Band, n: int, wall: float) -> list[str]
```

`band_ground`: about z, all the way round, a repeat beginning at +x. `band_ground_over`: today's `parts.band_ground`, about y, over the top.

- [ ] **Step 1: Write the failing tests** in `tests/test_band.py`, moving `test_a_band_is_as_thin_as_its_thinnest_line` and `test_a_ground_that_runs_on_leaves_no_skin` there with `wave`:

```python
R, N, BAND = 22.5, 6, MEANDER.ground()

def depth_at(cut, z):
    """mm, the cut's deepest at height z, on a ball of radius R."""
    p = np.vstack(cut.slice(z).to_polygons())
    return R - np.sqrt((p ** 2).sum(1) + z * z).min()

@pytest.mark.parametrize("depth", [0.4, 0.7, 1.2])
@pytest.mark.parametrize("z", [-4.4, -3.5, -2.0, 0.0, 2.0, 3.5])
def test_the_ground_is_as_deep_as_asked_at_every_height(depth, z):
    cut = band_ground(R, BAND, N, depth, 50.0, segments=192)
    assert depth_at(cut, z) == pytest.approx(depth, abs=0.015)

def test_the_band_runs_all_the_way_round_and_repeats():
    cut = band_ground(R, BAND, N, 0.7, 50.0, segments=192)
    assert len(cut.decompose()) == N
    turned = cut.rotate((0, 0, 360 / N))
    assert (cut - turned).volume() + (turned - cut).volume() < 0.01 * cut.volume()

def test_a_ground_that_runs_on_leaves_no_skin_right_round():
    assert len(band_ground(R, wave(0.07).ground(), N, 0.7, 50.0, segments=192).decompose()) == 2    # above and below

@pytest.mark.parametrize("cutter", [band_ground, band_ground_over])
@pytest.mark.parametrize("n, wall", [(6, 78.0), (2, 70.0)])      # the edge is 12.4 deg up at 6 repeats, 35 at 2
def test_walls_too_steep_to_reach_the_ground_are_refused(cutter, n, wall):
    with pytest.raises(ValueError, match="never reaches"):
        cutter(R, BAND, n, 0.7, wall, segments=96)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_band.py`. Expected: FAIL, no `ulzy3d.band`.
- [ ] **Step 3: Implement.** `band_thin`, `_repeated`, `BAND_STEP`, `BAND_OVER` and the wrap move from `parts.py`. One private wrap takes the flat plan and a function
  `(a, lat) -> unit normals (n, 3)`; *up* is +z in both:
  - over: `(cos lat cos a, -sin lat, cos lat sin a)`, the plan as today;
  - round: `(cos lat cos a, cos lat sin a, sin lat)`, two halves, repeats 0 to n/2 and n/2 to n, each run 0.01 of a repeat past both ends, cut on its own (wide wrap ^ slanted wrap), then joined.

  The body goes from `-reach` to `+0.6` along the wall's direction, where

  ```python
  lat = math.atan(math.sinh(height / 2 * 2 * math.pi / n))    # of the band's edge
  steep = math.radians(wall_deg) + lat                        # the slant to the ball's normal, at worst
  # steep >= pi/2: ValueError(f"a wall at {wall_deg:g} deg never reaches the band's ground at its edge")
  reach = depth / math.cos(steep) + 0.5
  ```
- [ ] **Step 4: The Soyombo ball uses it**, with `segments=SEGMENTS`. Run `make test FIG=soyombo_ball`. Expected: PASS, `SHAPES` unchanged. Commit "band: the soyombo ball's meander, for any ball; as deep as asked".
- [ ] **Step 5: The naslakh ball uses it.** In `_build`: `band_ground(R, MEANDER.ground(), int(env["band_n"]), env["band_depth"], env["band_wall"], segments=SEGMENTS)`, turned about z by
  `BAND_TURN * 360 / n` deg. `BAND_TURN = 1 / 24`, of a repeat: half a bar, so that the bars stand where they did against the sign. `BAND` goes. `drawn`: `"band": fingerprint(*MEANDER.ground())`, `"band_turn": BAND_TURN`.
- [ ] **Step 6: Add the figure's test**

```python
def test_the_meanders_ground_is_as_deep_low_down_as_in_the_middle():
    """It was 0.60 at the bottom of the band, for 0.70 asked."""
    for z in (-4.4, -3.5, 0.0, 3.5):
        p = np.vstack(P.features["band"].slice(z).to_polygons())
        assert R - np.sqrt((p ** 2).sum(1) + z * z).min() == pytest.approx(0.7, abs=0.015), z
```

- [ ] **Step 7: Solve and record.** `make solve FIG=naslakh_ball_twist`: 76, `ground widths`. Expected of the shapes: `ink` unchanged to 1e-5; `ground` about 13 mm^3 less than 23808.15. Anything else: stop.
  Record `ground`'s shape and hash again. `test_soyombo_meander_round_the_middle...` asserts the cut's 6 pieces and its place as before, without `BAND`.
- [ ] **Step 8: `band_cut` goes.** `toy_ball` takes `band: Band | None`; the toys' grid becomes a tile 1 x 3/4 about y = 0 less a square 1/2 x 1/4 about its middle. Record "banded" again. The band's two tests in `test_ball.py` move to `test_band.py` and assert what they did.
- [ ] **Step 9: Run** `make test-engine`, then `make test FIG=naslakh_ball_twist`. Expected: PASS.
- [ ] **Step 10: Commit** "Naslakh ball: the meander's ground 0.7 deep all over, by the shared band".

---

### Task 6: The naslakh sign as a drawing

**Files:**
- Create: `src/ulzy3d/drawings/naslakh.svg`
- Modify: `src/ulzy3d/naslakh.py`, `src/ulzy3d/drawings/README.md`, `README.md` (layout), `tests/test_drawings.py`, `tests/test_naslakh.py`,
  `figures/naslakh_ball_twist/{design.py,model.py,solved.lock,test_naslakh_ball_twist.py}`

**Interfaces, produced:**
- `ulzy3d.naslakh.NASLAKH: Drawing`, `svg_drawing(FOLDER / "naslakh.svg", holes=True)`; its only mark is `ring`
- `rings(sign: Drawing) -> tuple[float, float]`: the black ring's inner and outer radius as shares of `ring`, measured on the outline; `ValueError` where there are not two
- `sign_errors(sign: Drawing) -> list[str]`: `sign.check()` and, if that is empty, what `rings` raises; each starts with the drawing's name
- in the figure's `design.py`: `@dataclass(frozen=True) class Drawings: sign: Drawing = NASLAKH; band: Drawing = MEANDER`, with `hashes() -> dict[str, str]`;
  `design(search="twist", *, draw: Drawings = Drawings())`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_drawings.py: ALL gains NASLAKH
# tests/test_naslakh.py, in place of the two there
UNIT = NASLAKH.marks["ring"].r
def redrawn(change): return replace(NASLAKH, outline=change(NASLAKH.outline))       # its ring is about the origin

def test_the_rings_radii_are_measured_on_the_outline():
    assert sign_errors(NASLAKH) == [] and rings(NASLAKH) == pytest.approx((0.85, 0.95), abs=2e-4)
    assert rings(redrawn(lambda o: o.scale((0.9, 0.9)))) == pytest.approx((0.765, 0.855), abs=2e-4)
    heavier = redrawn(lambda o: o.offset(0.005 * UNIT))
    assert rings(heavier) == pytest.approx((0.845, 0.955), abs=2e-4)
    annulus = CrossSection.circle(0.95 * UNIT, 160) - CrossSection.circle(0.85 * UNIT, 160)
    assert rings(redrawn(lambda o: o + annulus)) == pytest.approx((0.85, 0.95), abs=2e-4)

def test_a_sign_without_a_round_ring_is_refused_by_name():
    for lost in (redrawn(lambda o: o.scale((1.05, 1))), redrawn(lambda o: o ^ CrossSection.square((UNIT, UNIT), True))):
        assert sign_errors(lost)[0].startswith("naslakh")
        with pytest.raises(ValueError, match="round"):
            rings(lost)
    assert "round" in sign_errors(redrawn(lambda o: o.scale((1.05, 1))))[0]     # the other is in pieces, said first
    assert "no ring" in sign_errors(replace(NASLAKH, marks={}))[0]

def test_the_naslakh_is_symmetric_and_about_half_ink():
    s = NASLAKH.place(*NASLAKH.on_ring(1.0))
    assert (s ^ s.mirror((1, 0))).area() == pytest.approx(s.area(), rel=1e-4)
    assert 0.35 < s.area() / np.pi < 0.6

# the figure's tests
def test_a_sign_drawn_to_another_scale_and_place_is_the_same_ball():
    m = NASLAKH.marks["ring"]
    moved = replace(NASLAKH, outline=NASLAKH.outline.scale((2, 2)).translate((7, -3)),
                    marks={"ring": Mark((2 * m.at[0] + 7, 2 * m.at[1] - 3), 2 * m.r)})
    d = design(draw=Drawings(sign=moved))
    a = d.build(d, DESIGN.lock().env).seam.sections["ink"]
    b = P.seam.sections["ink"]
    assert (a - b).area() + (b - a).area() < 1e-3

@pytest.mark.parametrize("draw", [Drawings(sign=replace(NASLAKH, outline=NASLAKH.outline.offset(0.5))),
                                  Drawings(band=replace(MEANDER, outline=MEANDER.outline.offset(0.05)))])
def test_lock_is_stale_when_redrawn(draw):
    with pytest.raises(ValueError, match="stale lock"):
        design(draw=draw).lock()
```

- [ ] **Step 2: Run them.** Expected: FAIL, no `NASLAKH`.
- [ ] **Step 3: Draw the file once from today's code**, by a script that is not committed: `naslakh(joined=True, ring_out=0.95)`, scaled so that `ring` has radius 100 about the origin, y turned down. A run of neighbouring points on radius 85 or 95, whose edges'
  middles are within 0.02 of it too, becomes one `A r,r 0 0 sweep x,y` (10 arcs in all), its ends put on that circle exactly; the rest are `L`. `sweep` is 1 where the run goes round with a positive cross product in the file's own axes (y down). `<desc>`: what the sign is, that it is redrawn after a picture of the round sign, and that its black ring's two edges must stay circles about `ring`'s centre.
- [ ] **Step 4: Check it once**, not committed: the area of the two signs' difference, on a disc of radius 1, is under 0.001.
- [ ] **Step 5: Implement `naslakh.py`.** `rings`: an outline edge counts when it runs round the ring's centre: its ends differ in radius by at most about a tenth of the way it goes round, and it spans at most 1/48 of a turn, which keeps out
  straight strokes from ring to ring. A circle is a band of radii `drawings.TOL` wide whose edges add up to at least half a turn, the fullest band first, each edge used once; there must be two. A radius is the band's mean, weighted by angle. Measured today: 0.67 and 0.87 of a turn. `naslakh()`, the stroke constants, `rect`, `stroke`, `disc` and `RINGS` go.
- [ ] **Step 6: The figure uses it.** The sign is `draw.sign.place(*draw.sign.on_ring(1.0))`; the seams' radii come from `rings(draw.sign)`, in `_build` and in every rule and measure that read `env["ring_out"]` or `RING_IN`, and are worked out once for a design, when first asked for: `design()` must not raise
  for a spoiled sign, as a rule will name it (Task 8). The variable `ring_out`, `RING_OUT` and their re-export in `model.py` go. `Drawings.hashes()`: `"sign": fingerprint(the sign placed on a ring of radius 100)`, `"band": fingerprint(*band.ground())`; both replace `band` and `ring_in` in `drawn`.
- [ ] **Step 7: Other users.** In the figure's test of the view from above, `drawn` is the drawing placed at `P.top.scale`; the ring's width, 0.10, is asserted of `rings(NASLAKH)`.
- [ ] **Step 8: Solve and record.** 76, `ground widths`. Volumes move by less than 1e-4 of themselves: record shapes and hashes again, "the sign's arcs read at 160 sides".
- [ ] **Step 9: Run** `make test-engine`, then `make test FIG=naslakh_ball_twist`, and `make sketch FIG=naslakh_ball_twist`. Expected: PASS, and the sketch writes its files. `drawings/README.md`'s table gains the file, and loses the naslakh ball
  from those who read the text grid.
- [ ] **Step 10: Commit** "Naslakh ball: its sign and meander from their drawings, hashed into the lock"

---

### Task 7: Names, sections and settings

A rename and no more: every value and shape stays. No rule is added here.

**Files:** `figures/naslakh_ball_twist/{design.py,solved.lock,test_naslakh_ball_twist.py}`, `figures/naslakh_ball_twist/sketch.py` (`twist_deg`)

**Interfaces, produced:** `design(search: str = "twist_deg", *, choices: Mapping[str, float] = {}, draw: Drawings = Drawings()) -> Design`; `search` is `"twist_deg"` or `"ball_radius_mm"`.

Names, old to new:

| | | | |
|---|---|---|---|
| `twist` | `twist_deg` | `wall` | `strip_width_mm` |
| `R` | `ball_radius_mm` | `ring_end` | `ring_ledge_mm` |
| `inset` | `sign_in_balls` | `hoop_end` (limit) | `hoop_ledge_mm`, `derived(min_xy_wall)` |
| `foot_r` | `foot_radius_mm` | `notch` (limit) | `notch_mm`, `derived(finger_catch)` |
| `lip` | `lip_mm` | `bevel` (limit) | `foot_bevel_mm`, `derived(elephant_foot)` |
| `band_n` | `meander_repeats`, `step=1` | `gap` (limit) | `min_gap`, the limit itself |
| `band_depth` | `meander_depth_mm` | `sweep` | `sweep_mm` |
| `band_wall` | `meander_wall_deg` | | |

Limits, each under its own name: `layer`, `bead`, `min_gap`, `min_xy_wall`, `load_z_wall`, `finger_catch`, `elephant_foot`.

Sections: `Solved` (the searched one), `Yours: size and looks` (ball radius, sign_in_balls, meander repeats and depth), `Yours: feel` (lip), `Settled` (strip width, ring ledge, meander wall, foot radius),
`Worked out` (the derived; the twist too where the radius is searched), `Limits`.

- [ ] **Step 1: Write the failing tests**

```python
def test_names_say_their_units():       # as soyombo_ball's, for both searches
def test_only_a_choice_can_be_chosen():
    assert design(choices={"lip_mm": 1.2}).vars["lip_mm"].value == 1.2
    assert design(choices={"strip_width_mm": 1.5}).vars["strip_width_mm"].value == 1.5     # an override is picked too
    for name in ("wall", "notch_mm", "min_gap", "twist_deg"):
        with pytest.raises(ValueError, match="is no choice; those are"):
            design(choices={name: 1.0})
    with pytest.raises(ValueError, match="is no choice"):           # searched there
        design("ball_radius_mm", choices={"ball_radius_mm": 22.0})

def test_a_changed_choice_is_not_built_from_the_old_lock():
    with pytest.raises(ValueError, match="stale lock.*strip_width_mm"):
        design(choices={"strip_width_mm": 1.5}).lock()

def test_explain_prints_by_sections():
    out = DESIGN.lock().explain()
    heads = [out.index(f"\n{h}") for h in ("Solved", "Yours: size and looks", "Yours: feel", "Settled")]
    assert heads == sorted(heads) and "more variables, worked out or limits" in out

def test_the_radius_is_searched_at_the_twist_of_the_same_choices():
    assert design("ball_radius_mm").vars["twist_deg"].expr.eval({}) == 76.0
    other = design("ball_radius_mm", choices={"strip_width_mm": 1.7})       # solved anew, not today's 76
    assert other.vars["twist_deg"].expr.eval({}) == 56.0
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Rename throughout, rules' reasons included; build `sections` and `v` as the Soyombo's `design()` does, limits first; `choose(NAME, v, choices)`. With the radius searched, the twist is the one solved for the same `choices` and `draw`: `design().lock()` where neither is given, else
  `design(choices=choices, draw=draw).solve("section")`, about 10 s.
  Adapt the tests that name variables. `test_what_was_chosen_is_not_listed_as_a_physical_limit` now reads the sections and, for rules, the headings `RULES, DESIGN CHOICES` and `RULES, PHYSICAL LIMITS`; `test_a_changed_number_is_not_built_from_the_old_lock` is replaced by the one above.
- [ ] **Step 4: Solve.** 76, `ground widths`. Shapes and hashes are **not** recorded again: nothing may move, and every value in the lock is as it was under its old name.
- [ ] **Step 5: Run** `make test FIG=naslakh_ball_twist`. Expected: PASS.
- [ ] **Step 6: Commit** "Naslakh design: units in the names, its own sections, choices by name".

---

### Task 8: The rules that were missing

**Files:** `figures/naslakh_ball_twist/{design.py,solved.lock,test_naslakh_ball_twist.py}`

**Interfaces, consumed:** `band_thin` (Task 5), `sign_errors`, `Drawings` (6), `design(choices=, draw=)` (7), `refused` (3).

- [ ] **Step 1: Write the failing tests**

```python
TWIST = DESIGN.lock().env["twist_deg"]
SIGN, UNIT = NASLAKH, NASLAKH.marks["ring"].r
(CX, CY) = SIGN.marks["ring"].at
def on_sign(s): return s.scale((UNIT, UNIT)).translate((CX, CY))

STUBLESS = Drawings(sign=replace(SIGN, outline=SIGN.outline - on_sign(
    CrossSection.square((0.3, 0.06), True).translate((0, -0.115)))))        # the lower band falls off
CLOSED = Drawings(sign=replace(SIGN, outline=SIGN.outline + on_sign(
    CrossSection.circle(0.95, 160) - CrossSection.circle(0.85, 160))))      # no way out for the ground
OVAL = Drawings(sign=replace(SIGN, outline=SIGN.outline.scale((1.05, 1))))

SPOILED = [     # what a user can do: set a choice, or redraw
    ({"sign_in_balls": 1.0}, "ground widths"),
    ({"strip_width_mm": 2.2}, "ink widths"),                # the ring is 1.98 wide
    ({"ring_ledge_mm": 1.2}, "ring behind notch"),
    ({"foot_radius_mm": 3.0}, "stands without a brim"),
    ({"ring_ledge_mm": 0.1}, "ring ledges"),
    ({"lip_mm": 0.2}, "lip holds a pull"),
    ({"lip_mm": 15.0}, "notch clear of the hoop"),
    ({"lip_mm": 3.0}, "notch clear of the hoop"),              # 4.0 of the 3.86 there is
    ({"strip_width_mm": 1.0}, "joint invariants"),
    ({"meander_repeats": 12}, "meander lines"),             # cells 0.98
    ({"meander_repeats": 6.5}, "meander meets"),
    ({"meander_repeats": 0}, "meander meets"),
    ({"meander_wall_deg": 10.0}, "prints without supports above the middle"),
    ({"sign_in_balls": 1.0}, "hoop"),
    ({"meander_depth_mm": 2.2}, "behind meander"),
    ({"foot_radius_mm": 20.0}, "flat above the bed"),
    (STUBLESS, "ink one piece"),
    (CLOSED, "ground one piece"),
    (OVAL, "drawings keep what they must"),
]
BROKEN_IN_CODE = {"hoop ledge": {"hoop_ledge_mm": 0.2}, "finger catch": {"notch_mm": 0.3}, "foot edges": {"foot_bevel_mm": 0.0}}
# "moves": another chart, test_another_chart_is_built_and_judged_by_the_rules...

@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED)
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule):
    d = design(choices=change) if isinstance(change, dict) else design(draw=change)
    tier = next(c.tier for c in d.constraints if c.name == rule)
    assert rule in {e.split(":")[0] for e in d.feasible(d._env(twist_deg=TWIST), tier)}

# test_a_number_changed_breaks_the_rule_behind_it stays, over BROKEN_IN_CODE, the number overridden in the env

def test_no_rule_is_there_that_nothing_can_break():
    assert {r for _, r in SPOILED} | set(BROKEN_IN_CODE) | {"moves"} == {c.name for c in DESIGN.constraints}

def test_a_sign_without_a_round_ring_is_named_before_anything_is_built():
    d = replace(design(draw=OVAL), build=lambda *a: pytest.fail("built"))
    errs = d.refused(twist_deg=TWIST)
    assert errs and all(e.startswith("drawings keep what they must: naslakh") for e in errs)

@pytest.mark.parametrize("choices", [{"ball_radius_mm": 10.0}, {"foot_radius_mm": 23.0}, {"meander_wall_deg": 80.0},
                                     {"meander_repeats": 1}, {"meander_repeats": 0}, {"strip_width_mm": 0.0}])
def test_extreme_settings_are_refused_by_name_never_an_error(choices):
    d = design(choices=choices)
    errs, rules = d.refused(twist_deg=TWIST), {c.name for c in d.constraints} | {"cannot be built"}
    assert errs and all(e.split(":")[0] in rules for e in errs)

@pytest.mark.slow
def test_refused_is_by_the_twist_solved_for():
    """1.7 mm strips fail at 76 deg and hold at 56; a foot wider than the ball, at none."""
    d = design(choices={"strip_width_mm": 1.7})
    assert d.refused("section", twist_deg=76.0) and not d.refused("section")
    assert "cannot be built" in design(choices={"foot_radius_mm": 23.0}).refused("section")[0]

@pytest.mark.slow
def test_a_redrawn_sign_goes_through_without_a_change_of_code():
    """Its middle band an eighth thicker: every rule asked, at a twist with room to spare."""
    thicker = SIGN.outline + on_sign(CrossSection.square((1.6, 0.112), True))
    assert thicker.area() > 1.005 * SIGN.outline.area()
    d = design(draw=Drawings(sign=replace(SIGN, outline=thicker)))
    assert d.refused(twist_deg=70.0) == []
```

- [ ] **Step 2: Run them.** Expected: FAIL for the four rules that are not there.
- [ ] **Step 3: Add the rules**, names as above:

| Rule | Tier, basis | Check |
|---|---|---|
| `drawings keep what they must` | algebra, function | `sign_errors(draw.sign) + draw.band.check()` |
| `meander meets` | algebra, function | repeats whole and at least 1; message `f"{n:g} repeats do not go round"` |
| `meander lines` | section, physical | `band_thin(R, band, int(n), LIMITS.min_xy_wall)` |
| `notch clear of the hoop` | section, function | a `Measure`, `>= 0`: `flat_depth(sphere, seam, ring_in seam, ring_ledge_mm) - flat_depth(sphere, seam, ring_out seam, hoop_ledge_mm) - lip_mm - notch_mm`. Today 1.36. Its reason: geometry only, higher and the hoop stands before the notch; it does not show that a finger gets in |

  `meander_depth_mm`'s text gains: `0.7 is printed; much deeper is untested: 1.55 still passes, with 1.40 behind it, and a hoop with 1.36 peeled`.

- [ ] **Step 4: Solve.** 76, `ground widths`; nothing recorded again.
- [ ] **Step 5: Run** `make test-all`. Expected: PASS. Then `git diff --exit-code origin/main -- figures/soyombo_ball/solved.lock`: no difference.
- [ ] **Step 6: Commit** "Naslakh design: rules for the meander's lines, the notch's place and the drawings".

# The Soyombo spinner as constraints and drawings: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `soyombo_spinner` is a locked design with named rules, balanced by calculation, its scroll and clouds SVG files.

**Architecture:** Shapes are recorded first, then the figure is split as `figures/soyombo_ball/` is, with nothing moving. Numbers that move, drawings and licks follow, each in a commit that records its shapes again.

**Tech Stack:** Python 3.11+, manifold3d, numpy, pytest; `uv run`.

**Spec:** `docs/superpowers/specs/2026-12-21-soyombo-spinner-constraints-design.md`

## Global Constraints

- Variable names, values and sections are the spec's tables, exactly.
- `SHAPES` hold to 1e-5. They are recorded again only where a step says so; the comment beside them says why and keeps the old ones.
- `figures/soyombo_ball/solved.lock`, `figures/naslakh_ball_twist/solved.lock` and `figures/soyombo_gear/` do not change.
- The engine imports no figure, and no figure another.
- The limits in the existing tests (rim, sliver 0.15 mm^2, balance 0.3 mm, webs 5 walls) are not loosened.
- Docstrings and comments in this repository's plain style; comments on failed prints move with their numbers.
- One full test run at a time: each takes about 11 GB (README).

## Review Focus

1. **Rollers changed so far that the race has no wall left** (`roller_radius_mm=3.3`). Refused by "bearing invariants", no traceback. (Task 2)
2. **A flame that cannot balance**: one absurdly far off, so that its scale leaves 0.02-1.0. "cannot be built", in bounded time. (Task 3)
3. **A scroll redrawn over the strip's edge, or with hairline grooves at the horns.** Named by the file, or by "grooves wide enough". (Tasks 4, 6)
4. **A cloud redrawn too short, or a much wider `flame_distance_mm`.** "webs join" names it; no body in two pieces is printed. (Task 5)
5. **A flame redrawn with two tongues, or moved off the drawing's origin.** The first is refused by name; the second gives the same spinner. (Task 7)

## Files

| File | After |
|---|---|
| `figures/soyombo_spinner/design.py` | variables, rules, `design(*, choices, draw)`, `DESIGN` |
| `figures/soyombo_spinner/drawings.py` | `Drawings`, `drawings_of`, `DRAWINGS`, `hashes()` |
| `figures/soyombo_spinner/parts.py` | moon, flame, eyelet, engraving, licks |
| `figures/soyombo_spinner/connectors.py` | the webs |
| `figures/soyombo_spinner/figure.py` | `SoyomboSpinner` |
| `figures/soyombo_spinner/model.py` | docstring, `PIECE = DESIGN.lock().piece()` |
| `figures/soyombo_spinner/solved.lock` | new, by `make solve` |
| `src/ulzy3d/drawings/__init__.py` | + `engraving`, `against="strip"` |
| `src/ulzy3d/drawings/{moon_scroll,moon_cloud,flame_cloud}.svg` | new |
| `src/ulzy3d/emblem.py` | + `MOON_SCROLL`, `MOON_CLOUD`, `FLAME_CLOUD` |

---

### Task 1: The lean check, and today's shapes

**Files:** Modify `src/ulzy3d/joints/roller.py`, `figures/soyombo_spinner/model.py` (by the cherry-pick); Test `figures/soyombo_spinner/test_soyombo_spinner.py`

- [ ] **Step 1:** `git cherry-pick f7eeb2d`. Expected: applies cleanly.
- [ ] **Step 2: Record the shapes**

```python
# part: volume, surface area
SHAPES = {"body": (10556.197933, 8237.621932), "inner": (1880.824144, 1942.670574),
          "roller0": (142.112464, 202.910164)}

def test_shapes_are_todays():
    solids = f.PIECE.solids()
    for part, want in SHAPES.items():
        assert (solids[part].volume(), solids[part].surface_area()) == pytest.approx(want, rel=1e-5), part
```

- [ ] **Step 3: Run** `make test-engine`, then `make test FIG="soyombo_spinner soyombo_gear"`. Expected: PASS.
- [ ] **Step 4: Commit** "soyombo_spinner: its shapes recorded".

---

### Task 2: Split, and made a design; nothing moves

**Files:** Create `design.py`, `drawings.py`, `parts.py`, `connectors.py`, `figure.py`, `solved.lock` in `figures/soyombo_spinner/`; Modify `model.py` and the test there

**Interfaces, produced:**
- `design(*, choices: Mapping[str, float] = {}, draw: Drawings = DRAWINGS) -> Design`; `DESIGN`
- `parts.moon_section(sun_r) -> CrossSection`, `parts.moon_chart(uv, sun_r) -> tuple[ndarray, ndarray]`, `parts.eyelet(y, radius, bevel, thickness) -> Manifold`, `parts.engrave(solid, ornament, top, depth) -> Manifold`
- `Drawings`, frozen, of callables in mm:
  `flame(sun_r, distance, scale) -> CrossSection`; `scroll(sun_r) -> CrossSection`; `clouds(sun_r, distance, scale) -> tuple[Cloud, Cloud]`, flame's and moon's;
  and `sources: tuple[Drawing, ...]`; `hashes() -> dict[str, str]` by `fingerprint`, each at two sizes as `soyombo_ball` does
- `connectors.Cloud(web: CrossSection, curls: CrossSection)`; `connectors.webs(clouds, sun_r, height, depth) -> Manifold`
- `SoyomboSpinner(bearing: RollerBearing, make: Callable[[], dict[str, Manifold]], *, flame, moon, flame_ornament, scroll, webs, eye)`: outlines as `CrossSection`, for the sections' rules, given apart from the solids. `name`, `solids`, `part_names`, `joints`, `summary` as today

- [ ] **Step 1: Write the failing tests**

```python
def test_the_lock_is_of_this_design():
    assert DESIGN.lock().env["sun_radius_mm"] == f.PIECE.bearing.outer_r

BREAKS = [   # a setting, the rule it breaks, the tier to ask up to
    (dict(roller_radius_mm=3.3), "bearing invariants", "section"),
    (dict(roller_step_mm=1.7), "bearing invariants", "section"),
    (dict(roller_step_mm=0.5), "bearing invariants", "section"),
    (dict(roller_count=17.5), "whole numbers", "algebra"),
    (dict(engraving_layers=13), "webs bear", "section"),
    (dict(cord_height_in_flame=85), "wall round the cord", "section"),
    (dict(edge_bevel_mm=1.6), "engraving leaves a rim", "section"),
]

@pytest.mark.parametrize("choices, rule, upto", BREAKS)
def test_a_bad_setting_is_refused_by_name(choices, rule, upto):
    errs = design(choices=choices).refused(upto)
    assert any(e.startswith(rule) for e in errs), errs

def test_only_a_choice_can_be_chosen():
    for name in ("race_wall_mm", "min_gap", "R"):
        with pytest.raises(ValueError, match="is no choice"):
            design(choices={name: 1.0})
```

- [ ] **Step 2: Run** `make test FIG=soyombo_spinner`. Expected: FAIL, no `design`.
- [ ] **Step 3: Move the code** into the files of the table, module constants becoming arguments. Constants of scroll, clouds and licks that Tasks 5-7 delete stay constants beside their shape, not variables.
- [ ] **Step 4: Write the design**: the spec's variables and rules, with `Design(sections=...)`, `prints(LIMITS)` and `choose`. For this task only, so that nothing moves:
  `sun_radius_mm` is today's `BEARING.outer_r` to 9 decimals, `flame_scale` a `choice` of 0.2035, and the hole's radius 1.25 an `override` of `cord_hole / 2`.
  Leave out "flame has three tongues" (Task 7) and "grooves at least 0.6 mm wide" (Task 6). Objective: `minimize(race_wall_mm)`; nothing is searched.
  "no roller-wide hole" cannot be broken without breaking another rule first if the bearing's own checks catch it; if so, say it in the test's comment rather than dropping the rule.
- [ ] **Step 5:** `make solve FIG=soyombo_spinner`. Expected: every rule met, `solved.lock` written.
- [ ] **Step 6: Tests over to the lock.** Those that only repeat a rule go; those that measure the shape another way (moon chart, scroll even, tongues, sun is a hole) stay, reading `DESIGN.lock().env`.
- [ ] **Step 7: Run** `make test FIG=soyombo_spinner`. Expected: PASS, `SHAPES` untouched.
- [ ] **Step 8: Commit** "soyombo_spinner: defined by its constraints, locked".

---

### Task 3: Balance worked out; the sun 23.3; the cord's hole 3.0

**Files:** Modify `figures/soyombo_spinner/{design,parts}.py`, `solved.lock`, the test

**Interfaces, produced:** `parts.balanced_scale(offset: Callable[[float], float], start: tuple[float, float]) -> float`: the scale at which `offset`, the centre of mass' y in mm, is within 1e-5 of 0. At most 12 calls, then `ValueError("no flame balances the moon")`.

- [ ] **Step 1: Write the failing tests**

```python
def test_balanced_scale_finds_the_zero_and_gives_up():
    assert balanced_scale(lambda s: 128 * (s - 0.2), (0.19, 0.22)) == pytest.approx(0.2, abs=1e-7)
    with pytest.raises(ValueError, match="no flame balances"):
        balanced_scale(lambda s: 1 + s * s, (0.19, 0.22))

@pytest.mark.parametrize("choices", [{}, {"sun_radius_mm": 25.0}, {"flat_thickness_mm": 5.0}, {"flame_distance_mm": 2.0}])
def test_any_spinner_is_balanced(choices):
    d = design(choices=choices)
    env = d._env()
    body = plate.from_manifold(d.build(d, env).solids()["body"])
    assert abs(plate.centre_of_mass(body)[1]) < 1e-3

def test_a_flame_that_cannot_balance_is_refused():
    errs = design(choices={"flame_distance_mm": 1e4}).refused("algebra")
    assert errs and errs[0].startswith("cannot be built")
```

- [ ] **Step 2: Run** them. Expected: FAIL, no `balanced_scale`.
- [ ] **Step 3: Implement** by secant; also raise where a step leaves 0.02-1.0. `flame_scale = derived(calc(...))` of every number the body's mass depends on, the engraving included, through a function with
  `functools.lru_cache`. Race, moon and moon's web are built once per call; the flame, its ornament and web for each scale. `sun_radius_mm` becomes 23.3.
- [ ] **Step 4: Time it:** `uv run python -X importtime -c "from figures.soyombo_spinner.design import DESIGN; import time; t = time.time(); DESIGN._env(); print(time.time() - t)" 2>/dev/null`. Expected: under 1 s. If not, stop and report the number.
- [ ] **Step 5:** `make solve FIG=soyombo_spinner`; record `SHAPES` again, saying: balance worked out, 0.20362 for 0.2035, and the sun 23.3. `make test FIG=soyombo_spinner`: PASS. Commit "soyombo_spinner: the flame balances the moon by calculation".
- [ ] **Step 6: The hole** becomes `cord_hole` itself, the override gone. Test: `design(choices={"cord_height_in_flame": 85})` is still refused, and the slack of "wall round the cord" is above 0.
  Solve, record `SHAPES` again, test. Commit "soyombo_spinner: its cord hole 3 mm across, as every figure's".

---

### Task 4: The loader reads an engraving and a strip

**Files:** Modify `src/ulzy3d/drawings/__init__.py`; Test `tests/test_drawings.py`

**Interfaces, produced:**
- `Drawing.engraving: CrossSection | None = None`; `Drawing.engraved: bool = False`, asked for or not; `Drawing.place_engraving(scale, at=(0, 0)) -> CrossSection`
- `Drawing.strip: tuple[float, float, float, float] | None`, as `tile`; `against: Literal["ring", "tile", "strip"]`
- `Drawing.on_strip() -> CrossSection`: the outline with the strip's left edge at x = 0, its middle at y = 0, its height 1
- `svg_drawing(..., engraved: bool = False)`

- [ ] **Step 1: Write the failing tests**

```python
SQ = CrossSection.square

def cloud(**change):
    return replace(Drawing("cloud", SQ((10, 10)), {"ring": Mark((5, -20), 20.0)},
                           engraving=SQ((2, 2)).translate((4, 4)), engraved=True), **change)

def test_an_engraving_keeps_inside_its_outline_and_is_there_when_asked_for():
    assert cloud().check() == []
    assert "engraving" in cloud(engraving=SQ((2, 2)).translate((9, 4))).check()[0]
    assert "no engraving" in cloud(engraving=None).check()[0]
    assert "engraving" in cloud(engraved=False).check()[0]
    assert cloud().place_engraving(2.0, (1, 0)).bounds() == pytest.approx((9, 8, 13, 12))

def test_a_strip_may_be_crossed_only_at_the_middle():
    s = Drawing("scroll", SQ((20, 4)).translate((-1, 3)), against="strip", strip=(0, 0, 30, 10))
    assert s.check() == []
    assert s.on_strip().bounds() == pytest.approx((-0.1, -0.2, 1.9, 0.2))
    for by in ((0, 5), (0, -4), (12, 0)):
        assert "beyond its strip" in replace(s, outline=s.outline.translate(by)).check()[0]
    assert "no strip" in replace(s, strip=None).check()[0]

def test_the_file_gives_both_paths_and_the_strip(tmp_path):
    p = tmp_path / "x.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg"><rect id="strip" x="0" y="-10" width="30" height="10"/>'
                 '<path id="outline" d="M1,-1 L9,-1 L9,-9 L1,-9 Z"/><path id="engraving" d="M3,-3 L5,-3 L5,-5 L3,-5 Z"/></svg>')
    d = svg_drawing(p, against="strip", engraved=True)
    assert d.check() == [] and d.strip == (0, 0, 30, 10)
    assert d.engraving.area() == pytest.approx(4)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_drawings.py`. Expected: FAIL, no `engraving`.
- [ ] **Step 3: Implement.** "Within the outline" and "beyond" allow `TOL`, as the other checks do. Any path but the two still raises.
- [ ] **Step 4: Run** `make test-engine`. Expected: PASS. **Commit** "drawings: an engraving beside the outline, and a strip to draw on".

---

### Task 5: The clouds are drawings

**Files:** Create `src/ulzy3d/drawings/{moon_cloud,flame_cloud}.svg`; Modify `src/ulzy3d/emblem.py`, `src/ulzy3d/drawings/README.md`, `figures/soyombo_spinner/{drawings,connectors,design}.py`, `tests/test_drawings.py` (`ALL`), the figure's test

**Interfaces, produced:** `emblem.MOON_CLOUD`, `emblem.FLAME_CLOUD`: `svg_drawing(..., engraved=True)`, ring radius 100, each where it stands, moon's below. `drawings_of(flame, scroll, moon_cloud, flame_cloud) -> Drawings`; `Drawings.clouds(sun_r) -> tuple[Cloud, Cloud]`

- [ ] **Step 1: Write the failing tests**

```python
def shorter(cloud):
    """Cut off 0.5 mm from the race."""
    k = cloud.marks["ring"].r
    return replace(cloud, outline=cloud.outline ^ CrossSection.circle(k * (1 + 0.5 / 23.3), 160))

@pytest.mark.parametrize("change", [dict(flame_cloud=shorter(FLAME_CLOUD)), dict(moon_cloud=shorter(MOON_CLOUD))])
def test_a_cloud_too_short_is_refused(change):
    assert any(e.startswith("webs join") for e in design(draw=drawings_of(**change)).refused())

def test_a_flame_too_far_for_its_cloud_is_refused():
    assert any(e.startswith("webs join") for e in design(choices={"flame_distance_mm": 6.0}).refused())
```

- [ ] **Step 2: Run** them. Expected: FAIL, no `FLAME_CLOUD`.
- [ ] **Step 3: Export** with a throwaway script, not committed: `_cloud`'s web and curls as they are at the sun of 23.3, scaled by 100/23.3, 6 decimals, y down. First lengthen the middle to reach 1.5 mm into flame and moon in place of 0.5; it stays inside them, where they are over the web's height.
  In `connectors.webs`, trim by the circle `sun_r - 0.5` as today. `<desc>` in each file as in `rays.svg`: what it is, what `ring` and `engraving` mean, draw it longer than the gap.
- [ ] **Step 4: Delete** `_cloud`, `MOON_CLOUD`, `FLAME_CLOUD`, `PUFF`, `LOBE_CURL`, `LOBE_W` from the figure. Rows for both files in the README's table.
- [ ] **Step 5:** `make solve FIG=soyombo_spinner`, `make test FIG=soyombo_spinner`, `make test-engine`. Expected: PASS, `SHAPES` untouched. If the body moves by more than 1e-5, stop and find why.
- [ ] **Step 6: Commit** "soyombo_spinner: its clouds from their drawings".

---

### Task 6: The scroll is a drawing

**Files:** Create `src/ulzy3d/drawings/moon_scroll.svg`; Modify `src/ulzy3d/emblem.py`, the drawings' README, `figures/soyombo_spinner/{drawings,parts,design}.py`, `tests/test_drawings.py` (`ALL`), the figure's test

**Interfaces, produced:** `emblem.MOON_SCROLL`: `svg_drawing(..., against="strip", pieces=None, holes=True)`, strip height 100, length 420. `parts.bent(strip: CrossSection, sun_r) -> CrossSection`: bent by `moon_chart` and mirrored

- [ ] **Step 1: Write the failing tests**

```python
def test_bent_follows_the_moon_and_is_even():
    bar = CrossSection.square((3, 1)).translate((0, -0.5))          # the strip's full height
    got, moon = bent(bar, 23.3), moon_section(23.3)
    assert (got - moon.offset(0.02)).area() < 0.05
    assert (got - got.mirror((1, 0))).area() < 1e-3

def test_hairline_grooves_are_refused():
    thin = replace(MOON_SCROLL, outline=MOON_SCROLL.outline.offset(-3))
    errs = design(draw=drawings_of(scroll=thin)).refused("section")
    assert any(e.startswith("grooves wide enough") for e in errs)
```

- [ ] **Step 2: Run** them. Expected: FAIL, no `bent`.
- [ ] **Step 3: Implement `bent`**: each contour's sides cut to at most 0.02, the points through `moon_chart`, holes kept, then the union with the mirror image.
- [ ] **Step 4: Export** the half scroll and half pearl on the strip, each disc's radius `max(0.115 * thick, 0.7) / 2 / thick`, simplified by 0.001 of the height (557 points when tried), scaled by 100. Delete the `SCROLL_*` constants, `PEARL` and `moon_scroll`.
- [ ] **Step 5: Rule "grooves wide enough"**, section, physical: opening scroll and curls by 0.3 mm (`offset(-0.3)`, then `offset(0.31, Round)`) leaves nothing over 0.15 mm^2 uncovered. Flame ornament not included: its small flame has points on purpose.
- [ ] **Step 6:** `make solve FIG=soyombo_spinner`. Record `SHAPES` again: groove edges, about 2.7 mm^2 of 155 at 0.8 deep. `make render FIG=soyombo_spinner` and look at the scroll. `make test FIG=soyombo_spinner`, `make test-engine`: PASS.
- [ ] **Step 7: Commit** "soyombo_spinner: its scroll from a drawing, bent round the moon".

---

### Task 7: The licks follow the flame

**Files:** Modify `figures/soyombo_spinner/{parts,drawings,design}.py`, `src/ulzy3d/drawings/README.md`, `README.md`, the test

**Interfaces, produced:** `parts.licks(flame: Drawing, *, scale, cord_top, wall, bevel, bead, width, end) -> list[ndarray]`: three centre lines in flame units about the bulb's centre, left, right, middle, lower end first. `parts.tongues(flame: Drawing) -> int`

- [ ] **Step 1: Write the failing tests**

```python
def test_licks_run_where_they_were_drawn_by_hand():
    left, right, middle = LICKS                 # of today's design
    for line, points in ((left, [(-46, -6), (-46, 16), (-38, 35), (-41, 48)]), (middle, [(4, 80), (3, 90), (-2, 100)])):
        for p in points:
            assert np.hypot(*(line - p).T).min() < 2.5, p
    assert right == pytest.approx(left * (-1, 1), abs=1.0)

def test_a_flame_drawn_elsewhere_is_the_same_spinner():
    by = (30, -20)
    moved = replace(FLAME, outline=FLAME.outline.translate(by),
                    marks={k: Mark(tuple(np.add(m.at, by)), m.r) for k, m in FLAME.marks.items()})
    a, b = (design(draw=drawings_of(flame=x)) for x in (FLAME, moved))
    assert a._env()["flame_scale"] == pytest.approx(b._env()["flame_scale"], rel=1e-5)

def test_a_flame_of_two_tongues_is_refused():
    x0, y0, x1, y1 = FLAME.outline.bounds()
    cut = FLAME.outline - CrossSection.square((40, 200)).translate((-68, 10))      # its left tongue
    assert design(draw=drawings_of(flame=replace(FLAME, outline=cut))).refused("algebra") == ["flame has three tongues: 2"]
```

- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**, as the spec's "The licks" says: cuts 2 units apart; the side line's tail 30 deg round the bulb's centre, at the radius of the lowest midpoint; the line smoothed over 9 of 80 even points; widths as today's `lick()`.
  Flame, small flame and cord's hole are placed from `foot`, not the origin. `tongues` counts the pieces in a cut 0.4 of the bulb's radius over its centre. The rule comes before `flame_scale` can raise: with other than three tongues, the balance is worked out without licks.
- [ ] **Step 4: The ends.** With today's tests unchanged, "engraving leaves a rim" and "no slivers" must pass: end the licks sooner, by asking the tongue to be wider by up to a bead. No new variable.
- [ ] **Step 5:** delete `LICK_SIDE`, `LICK_MID`. `make solve FIG=soyombo_spinner`, record `SHAPES` again, `make render FIG=soyombo_spinner`, and compare with the render of Task 6.
- [ ] **Step 6: Docs.** Drawings' README: step 5 of "Redrawing one" now says to solve the spinner again, as its ornament follows; the scroll's grooves are drawn wider towards the horns. README: the spinner among the figures with a design. The spec's status: built.
- [ ] **Step 7: Run** `make test-all`. Expected: PASS. **Commit** "soyombo_spinner: the licks follow the flame's outline".

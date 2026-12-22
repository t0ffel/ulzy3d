# soyombo_mantra Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a pocket prayer wheel whose sun, turned once, brings the next of six syllables to a window.

**Architecture:** a new `Mechanism`, `GenevaRing`, builds four plain parts and checks their motions.
The figure decorates them (syllables, moon, rays, flame) and is a `LoosePiece`. Its numbers live in a
`design.py` with a lock, as every newer figure's do.

**Tech Stack:** Python, manifold3d, numpy, pytest. fontTools and uharfbuzz only to draw the letters
once, never as dependencies.

**Spec:** `docs/superpowers/specs/2026-12-21-soyombo-mantra-design.md`

## Global Constraints

- Sizes and heights are the spec's tables, verbatim. Limits come from `ulzy3d.limits`, not copied.
- No supports, no glue, nothing bought. The engine imports no figure.
- No bare constants in the figure: each number is a `choice`, `derived` or `limit` with its reason.
- Seen from the front, x right and y up, clockwise is a negative turn. Dial's centre at (0, -15).

## Review Focus

- Turned backwards, or by many turns, it steps back and never jams (task 1).
- A wheel a full step off, or a dial put in at another angle, is the same mechanism (task 1).
- The syllables come in reading order when the dial turns clockwise, not backwards (task 3).
- A redrawn syllable too wide for the window, or too thin to print, is refused by name (tasks 2, 3).
- With the lid lifted as far as its play, the pin still reaches through the wheel (task 1).

### Task 1: `GenevaRing`

**Files:** create `src/ulzy3d/joints/geneva.py`; export in `src/ulzy3d/joints/__init__.py` (list and
docstring); test `tests/test_geneva.py`.

**Interfaces, produces:**
- `GenevaRing(Mechanism)`, a frozen dataclass: `n_slots=6, centre=15.0, pin_r=1.5, slot_gap=0.15,
  gap=0.25, wall=1.2, wheel_r=36.0, case_r=42.0, rivet_r=1.5, push=0.06, knob_r=10.0, flange=1.2,
  floor=1.2, plate=2.4, dots=0.8, lid_gap=0.4, lid=2.8, rebate=1.6, flange_h=1.2, dial_gap=0.6,
  raise_=1.0, chamfer=0.4, max_play=0.6, max_twist=3.0, segments=160`
- properties `crank`, `lock_r`, `mouth_r` (= centre cos(pi/n)), `lid_z`, `height`
- `wheel_turn(q: float) -> float`: deg the wheel has turned clockwise for a dial turned `q` deg
  clockwise from mid-rest
- `build() -> dict[str, Manifold]`, assembled, by `part_names() == ("case", "wheel", "dial", "lid")`

The rule for `wheel_turn`, as signature and tests do not fix it (n = 6; half = 180/n):

```python
p = np.clip(q % 360 - 180, -(90 + half), 90 + half)         # 0: pin deepest in its slot
s = np.sin(np.radians(half))
return 2 * half * (q // 360) + half + np.degrees(np.arctan2(s * sin(p), 1 + s * cos(p)))
```

The lock: `disc(lock_r)` less, for each 1 deg of the moving part of a turn, the wheel's outline grown
by `gap`, turned by `wheel_turn` and brought into the dial's frame; keep the largest piece.

- [ ] **Step 1: failing tests** in `tests/test_geneva.py`, `BASE = GenevaRing()`:

```python
def test_a_turn_is_a_step_and_it_rests_a_third_of_it():
    assert BASE.wheel_turn(0) == pytest.approx(0)
    assert BASE.wheel_turn(360) == pytest.approx(60) and BASE.wheel_turn(-360) == pytest.approx(-60)
    assert BASE.wheel_turn(180) == pytest.approx(30)
    assert all(BASE.wheel_turn(q) == pytest.approx(0) for q in (-59, -30, 30, 59))
    steps = np.diff([BASE.wheel_turn(q) for q in np.arange(-400, 400, 1.0)])
    assert steps.min() >= -1e-9 and steps.max() < 1

def test_it_is_sound():
    BASE.verify(BASE.build())

def test_the_lock_is_no_sliver():
    assert BASE.lock().area() > 10 and not BASE.lock().offset(-0.6).is_empty()

def test_pin_reaches_through_the_wheel_when_it_is_lifted():
    assert BASE.lid_z - (BASE.floor + BASE.plate + BASE.dots) < BASE.plate / 2
```

  plus, each spoiling one thing and reading the message:
  `gap=0.1` → "gap"; `wall=0.8` → "between lock and slot"; `case_r=40` → "wall round the rivets";
  `flange=2.0` → "flange overhangs"; `centre=20` → "slots reach"; dial without its lock → "wheel is
  not held at rest"; lid without its rebate → "lid_on" collides; no lid over the dial (hole of
  `knob_r + 2`) → "dial comes off up".
- [ ] **Step 2:** `uv run pytest tests/test_geneva.py -q`: fails on the import.
- [ ] **Step 3: implement.** `lock() -> CrossSection` is public. Motions named as in the spec's table.
  `turn` samples -360 to 360 by 3 deg. `hold_*` use twist as the sample, 0.25 to 6 deg, once per dial
  angle -55, 0, 55 (names `hold_on_-55` and so on). Overlap that counts: 1e-3 mm³. Override
  `rest_gaps`: wheel to case and dial to lid at `turn_fit`; the parts are not printed together.
- [ ] **Step 4:** same command passes; `uv run pytest tests/test_joints.py tests/test_motion.py -q`
  still passes.
- [ ] **Step 5:** commit "GenevaRing: a dial that steps a ring, one slot a turn".

### Task 2: the syllables as drawings

**Done with the sketch, but for the test:** `figures/soyombo_mantra/letters.py` and
`figures/soyombo_mantra/letters/{1_om,2_ma,3_ni,4_pa,5_dme,6_hum}.svg`; test
`figures/soyombo_mantra/test_letters.py`.

**Interfaces, produces:** `SYLLABLES: tuple[Drawing, ...]` in `letters.py`, in reading order, read with
`svg_drawing(path, pieces=None, holes=True)`, each drawn against a circle `ring` about the letter's
middle, of half its height; so `s.place(*s.on_ring(5.0))` is 10 mm high at the origin. And `UNDER`, likewise, the Latin capitals
(`1_om_latin.svg` ..), 3.4 mm high in the figure; the same width-of-line test holds for them.

- [ ] **Step 1: failing tests:**

```python
def test_six_in_reading_order():
    assert [s.name for s in SYLLABLES] == ["1_om", "2_ma", "3_ni", "4_pa", "5_dme", "6_hum"]

@pytest.mark.parametrize("s", SYLLABLES, ids=lambda s: s.name)
def test_prints_raised_and_fits_the_window(s):
    g = s.place(*s.on_ring(5.0))
    x0, y0, x1, y1 = g.bounds()
    assert s.check() == [] and y1 - y0 == pytest.approx(10, abs=0.01) and x1 - x0 <= 10.6
    wide = g.offset(-LINE / 2, JoinType.Round, 2, 32).offset(LINE / 2 + 0.01, JoinType.Round, 2, 32)
    assert (g - wide).area() < 0.015 * g.area()
```

- [ ] **Step 2:** `uv run pytest figures/soyombo_mantra/test_letters.py -q` fails on the import.
- [ ] **Step 3:** draw them. `python letters.py FONT.ttf`, under `if __name__ == "__main__"`, shapes
  each syllable with uharfbuzz (conjuncts and vowel signs need it), takes the outlines at wght 900,
  joins overlapping contours and writes the SVGs, y down. Imports of fontTools and uharfbuzz stay
  inside that function. Run it once with `uv run --with fonttools --with uharfbuzz`. Font: Noto Serif
  Tibetan, `github.com/google/fonts`, `ofl/notoseriftibetan`; name it and its licence (OFL) in each
  SVG's `<desc>`. The font itself is not committed.
- [ ] **Step 4:** tests pass. Render the six side by side to a PNG and compare with the text in the
  spec by eye.
- [ ] **Step 5:** commit "soyombo_mantra: the six syllables, drawn".

### Task 3: the figure

**Files:** create `figures/soyombo_mantra/{design,figure,model}.py`, `solved.lock`,
`test_soyombo_mantra.py`; modify `README.md` (figure list; "only ... are one object per part").

**Interfaces, consumes:** `GenevaRing`, `SYLLABLES`, `emblem.{FLAME, moon_circles, slab, disc}`,
`design.rules.{prints, wall_round, hanging_tilt}`, `piece.LoosePiece`.
**Produces:** `SoyomboMantra(LoosePiece)`, `name = "soyombo_mantra"`, `solids()` as printed (dial turned
face down, parts 5 mm apart), `assembled()`, `joints()`, `summary()`; `design()`, `DESIGN`, `PIECE`.

- [ ] **Step 1: failing tests:**

```python
def test_syllables_come_in_reading_order():
    """After k turns of the dial clockwise, syllable k is the one upright in the window."""
    for k, s in enumerate(SYLLABLES):
        seen = f.PIECE.in_window(turns=k)                   # CrossSection, at the window's middle
        want = (s.place(*s.on_ring(5.0)).translate((0, LETTERS_AT))
                + UNDER[k].place(*UNDER[k].on_ring(1.7)).translate((0, LATIN_AT)))
        assert (seen - want).area() + (want - seen).area() < 0.05

def test_nothing_else_shows_at_rest():
    assert f.PIECE.in_window(turns=0).num_contour() == \
        SYLLABLES[0].outline.num_contour() + UNDER[0].outline.num_contour()

def test_one_change_of_filament_colours_all_that_stands_on_the_wheel():
    w = f.PIECE.solids()["wheel"]
    assert w.slice(2.4 - 0.05).num_contour() < w.slice(2.4 + 0.05).num_contour()

def test_size():
    x0, y0, z0, x1, y1, z1 = f.PIECE.assembled()["case"].bounding_box()
    assert x1 - x0 == pytest.approx(84, abs=0.1) and y1 - y0 == pytest.approx(115.7, abs=0.3)
```

  plus `test_every_number_and_rule_says_what_it_rests_on` and `test_lock_meets_every_rule` as in
  `figures/soyombo_click/test_soyombo_click.py`, and spoiled settings: `letter_height_mm=12` →
  "syllables fit the window"; `letter_height_mm=6` → "syllables wide enough"; `flame_overlap_mm=0` →
  "flame joined"; `flame_scale=0.1` → "wall round the cord"; `case_radius_mm=40` → "geneva
  invariants"; free ones: `letter_height_mm=9.5`, `rivet_radius_mm=1.6` with `case_radius_mm=42.3`.
- [ ] **Step 2:** `uv run pytest figures/soyombo_mantra -q` fails on the import.
- [ ] **Step 3: implement.** Syllable k stands at 90 + 60k deg, k = 0 in the window. Dots, radius 1.2,
  at 60k deg from 120, 32.5 from the middle. Flame: `slab` 6 thick, less a cylinder of the lid's radius
  + 0.2 from `lid_z` up. Rays: twelve grooves 0.8 wide, 0.6 deep, from 7 to 9 from the dial's middle;
  pit: a 45 deg cone, radius 3, 5 from the middle. Rules: those named in step 1, "geneva works"
  (mechanics), "moon on the lid" (clear of its edge, the rivets and the window), "prints without
  supports", "hangs upright" (< 1.5 deg), "drawings keep what they must". `make solve
  FIG=soyombo_mantra` writes the lock.
- [ ] **Step 4:** `make test FIG=soyombo_mantra` passes, `checks/` included.
- [ ] **Step 5:** README: what it is, how to put it together, where to change filament (wheel at
  2.4 mm, lid at 2.8 mm), that the lettering awaits a reader's check.
- [ ] **Step 6:** commit "soyombo_mantra: a Soyombo that turns the mantra".

### Task 4: see it, slice it

- [ ] `make render FIG=soyombo_mantra`: look at it. Sun in its moon, window, flame, six rivets; the
  first syllable upright and whole in the window.
- [ ] `uv run pytest checks/test_sliced_figures.py --slicer -k soyombo_mantra`: no fused bodies, no
  supports, no stem dropped. If no slicer is installed, say so; do not call it checked.
- [ ] `make figure FIG=soyombo_mantra`: four objects on one plate.
- [ ] `make test-all`. Set the spec's status to "built, not yet printed". Commit.

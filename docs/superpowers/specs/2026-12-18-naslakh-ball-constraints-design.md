# Naslakh ball as constraints — design

## Intent

Restate `naslakh_ball_twist` as intent instead of tuned numbers: a sphere, the sign projected on
its top, two parts cut along one helical seam, and the print rules. Each value says why it is
what it is, and a solver reports how far the free ones could go. Then compare a variant.

## Goals

- `figures/naslakh_ball_twist/design.py`: the figure as variables, constraints, objective.
- ~~Today's ball does not change: twist pinned at 75.~~ Revised (user decision): twist is solved,
  maximised with no margin: 76°, set by the ground's widths. The printed ball changes 75 → 76.
- Every chosen value carries its reason (`why=`); the model's comment history goes.
- Know whether a stereographic variant is feasible before building anything for it.

## Non-goals

- New geometry kernel: the ball's steps reuse ScrewBall's code.
- Other figures. Generalise after this one works.
- A general optimiser. One searched variable, on its step grid.
- Bisecting a free variable: nothing promises that feasibility is monotone, so a free variable is
  walked from the objective's end of its range instead (below).

## Phases

1. **Constraints against `ScrewBall`.** Variables, constraints, solver, lock; the figure's
   constraints written directly on a built `ScrewBall`. Ships alone.
2. **The ball and its twist as steps** (section below): `ScrewBall` split into composable steps;
   the figure composes them; meshes byte-identical. **Done.** Acceptance met: the golden mesh
   hashes unchanged through the split (naslakh ink `67452386babc9f46`, ground
   `64ba598f56f17a1c`) and `solved.lock` unchanged. Afterwards the naslakh ball dropped its empty
   cuts (same shape, new hashes), and CI checks each part's volume and area, as byte hashes
   differ between machines.

## Model

Three levels: what both parts share, what each part owns, what holds between them.

**Shared**

- `ball`: sphere, R = 22.5, cut flat at the foot (r = 11) for both parts.
- `top`: the sign (`naslakh(joined=True, ring_out=0.95)`) scaled to `inset` = 0.88 of R and
  projected orthographically onto the top. Its ink ends at 0.836 R: 56.7° from the pole.
  Outside that is ground: the hoop. It is not a separate body.
- `screw`: twist 76° over the height (rate 1.689°/mm; solved, was 75). The twist *is* this motion.
- `seam`: the ink's outline carried along the screw through the ball. One helical surface.
- Exact top view, **soft**: `ScrewBall.seen()` undoes the twist up to where the top falls
  `steep` = 1 mm per mm (r = 15.9 mm, 45° on the ball), less beyond. At the ink's edge the top
  view is 1.1°, 0.36 mm, off. It gives way to wall width.

**Ink (black)**: the ball inside the seam, exactly. It takes none of the gap.
- Ledge where it ends outside the ring's inner seam: 0.8 mm (`RING_END`, two beads).

**Ground (white)**: the ball outside the seam's `hole`. The hole is the ink offset by the gap in
a horizontal section (`xy_gap` = 0.2 / cos 30.6° = 0.232), then swept 0.1 mm along the screw
each way (room for layer steps; it widens the gap only where a wall faces round).
- Hoop at the middle: `R − (ring_out · inset · R + xy_gap)` > **2.5 mm**, which peeled
  (3.457 today). Ends in 1.2 mm ledges (`hoop_end`, three beads), 9.8 mm above and
  below the middle.
- Meander: `ORNAMENT1[1:-1]`, 6 periods, its ground cut 0.7 deep, Mercator cells, at ±12.4°
  latitude (derived from 5 rows × 12 columns × 6 periods). Down-facing walls ≥ 50° from flat.
  Hoop behind it: `band_cut.min_gap(ink) − xy_gap` > 1.36 mm, which peeled (3D; 2.35 today).

**Both parts, within the ring's band** (`flats`, ring_in to ring_out):
- Pull flat 13.7 mm below the centre, as deep as the ring's inner ledge on top; ink strokes and
  the ground crossing them both, so the flat is whole.
- Notch: 1.0 into the ring (a finger's catch), 1.5 above the flat, roof at 45°, cut from both.
- Bevel at the foot: 0.3, both parts' edges drawn back from each other.

**Between**: the screw joint (`ScrewLattice.check_invariants`): gap ≥ `min_gap`; helix at the
outermost wall ≤ `PrintLimits.max_slope_deg` (45°; 30.6° today); `wall` ≥ `min_xy_wall`.
Every horizontal section's strips and gaps ≥ `wall` = 1.6 (`narrow`).

Off in this figure: seam groove, dimple, grip notches.

## Moves: the ink screws through the ground

Required: the ink moves inside the ground along the screw, both ways, from closed to apart,
never touching and never tighter than the gap.

- **M1, by construction.** Both bodies are one seam carried by the same screw that moves them.
  Only a constant rate does this: one twist value feeds both the seam and the joint.
- **M2, by construction, enforced by `Part.add`.** Cuts never block the motion. The only addition, the pull
  flat, is built as `below ∩ extruded(own section)`. A test of that would be a tautology;
  enforcing it needs `Part.add()` (phase 2, done: see below).
- **M3, verified on the finished parts** (`ScrewLattice.check_mechanics`, slow test
  `test_joint_mechanics`): closed, overlap ≤ 0.001 mm³ and gap ≥ 0.2 − 0.01; the ground slid by
  dz ∈ (0, 2R + 1], 12 steps, both ways: no overlap, gap kept all the way; at full travel,
  ≥ 1 mm apart.
- **M4, as printed.** The hole is swept 0.1 mm along the screw (`sweep`). Play grows by
  2 · rate · sweep (0.33°), only where walls face round.
- Not required: a click or stop at closed (friction holds it), or limits on rattle.

## Variables

Every number says where it comes from; `explain()` (printed by `make solve`) groups them so,
and a test refuses one that does not say.

| Source | Meaning | Here |
|---|---|---|
| **solved** `free` | the solver's answer | `twist` 76: the most the widths allow |
| **choice** `choice` | looks and size; nothing computes it, constraints may bound it | `R` 22.5, `inset` 0.88, `ring_out` 0.95, `foot_r` 11, `lip` 1.5, the meander's `band_n` 6, `band_depth` 0.7, `band_wall` 50 |
| **override** `override`, `pinned` | set by hand where a limit, or the solver, would stand; keeps what it replaces | `wall` 1.6 (of 1.2), `ring_end` 0.8 (of 1.2) |
| **limit** `limit` | a field of `PrintLimits` (print, material, hand), as it is | `gap` = `min_gap`, `layer`, `hoop_end` = `min_xy_wall`, `notch` = `finger_catch`, `bevel` = `elephant_foot` |
| **derived** `derived` | computed from those listed before it | `sweep` = `layer / 2` |

Constraints are what must hold of the built ball, whoever set the numbers, and each says what it
rests on. What somebody decided is kept apart from what the printer, the material or the hand
dictates, in `design.py` and in what `make solve` prints:

| Section | Numbers | Rules |
|---|---|---|
| **Design choices**: on purpose, free to change | choices, overrides | ink and ground widths ≥ `wall`; ring behind notch ≥ `ring_end`; no brim needed |
| **Physical limits**: not ours to choose | limits | ring ledges (`ring_end` ≥ 2 beads); lip holds a pull (`lip` ≥ `load_z_wall`); joint invariants; hoop ledge; finger catch; foot edges; prints without supports above the middle |
| of these, **a print failed** there, the limit itself unknown | | hoop > 2.5; hoop behind the meander > 1.36 |
| **Function**: else it does not work | | flat above the bed; one piece each; moves |

So the twist is stopped by a choice, not by a limit: `wall` 1.6 gives 76, 1.4 gives 97 and the
print limit's 1.2 gives 118 (section tier only).

A limit or an override changed without reason fails by name:

| Changed | Fails |
|---|---|
| `hoop_end` 1.2 → 0.2 | hoop ledge ≥ `min_xy_wall` |
| `foot_r` 11 → 3 | stands without a brim (passes from 7.5) |
| `foot_r` 11 → 20 | flat above the bed (passes to 17.5) |
| `bevel` 0.3 → 0 | foot edges ≥ `elephant_foot` |
| `notch` 1.0 → 0.3 / 3 | finger catch ≥ `finger_catch` / ring behind notch ≥ `ring_end` |
| `ring_end` 0.8 → 0.1 | ring ledges ≥ 2 · `bead` |
| `lip` 1.5 → 0.2 | lip holds a pull ≥ `load_z_wall` |
| `band_wall` 50 → 10 | prints without supports above the middle |

`ring behind notch` alone asks only for the `ring_end` chosen, so a lower choice lowered its own
bar; the floor under `ring_end` covers it. `sweep` has no rule: it is derived, half a layer, and a
rule that it be so asked nothing.

- **Layer steps.** A layer is level, so its sides are off the screw by up to half a layer along it.
- **Brim.** No published rule for a foot's size was found; this is the slicer's own
  (`configBrimWidthByVolumeGroups`, Bambu Studio and OrcaSlicer, `ulzy3d/brim.py`), from height,
  the first layer's second moments and the profile's top speed. A brim under 5 mm is omitted. It
  is a heuristic, not a test of adhesion, and the ball is printed with a 5 mm brim all the same:
  so the rule is a design choice, not a physical limit.
- **Room.** `make solve` ends with how far each number set by hand or by a limit goes alone, to
  the first failure, and what stops it, by the algebra and section rules. `gap` has next to none
  (0.2025) and `layer` little (0.213): the twist is solved with no margin, so a looser gap costs
  twist: 0.21 leaves 74°, 0.22 71°. The built piece's rules are not asked, and the report says
  so, naming the numbers only they may stop.
- **Ring behind the notch.** The ring is 1.98 mm wide: 1.0 for the finger leaves 0.98, under the
  1.2 limit, hence `ring_end`'s override.
- **The hoop.** One print is known to have peeled, 2.5 mm thick and 1.36 behind the meander, its
  ledges 0.8 wide; worst at the lower ledge. Hoop and ledges were thickened together, so which
  did it is not known, nor how much is enough. The design had > 3.4 and ≥ 2.3 here, set just
  under that fix's own 3.46 and 2.35: today's ball, not a limit. They are now only in the
  figure's tests. Short hoops printed at 2.5, 3.0 and 3.5 with 1.2 ledges would find the limit.

A **free** variable is solved for its objective, with no margin: "most" (maximise) is the
highest value on its step grid meeting every constraint, "least" (minimise) the lowest. The
search walks down from `hi` (up from `lo`) to the first value that passes; that value is the
solution and `<name>_max` (`_min`), and what fails just past the edge binds (the last step is
halved 6 times to find it: a whole step on, rules that gave way later fail too). A hole further
along (below the most) does not matter, and walking needs no monotone feasibility, which
bisection from the low end did. Walking down from 120
to 76 costs 45 section checks, and 6 more for what binds (about 9 s; with the mesh
rules asked of every value that passes its sections, `make solve`, the room too, takes about 150 s).

A **pinned** variable builds at its value but is searched over its range: the solve fails if the
pinned value is infeasible, and reports as headroom how far it can go from there with every step
on the way holding, ending at the first hole. The naslakh ball no longer pins anything. Pinned or
free, a hole narrower than a step is missed.

The objective must be on the searched variable; on another it is refused. The answer is held to
the rules of every tier: the mesh's, slow, are asked only where the sections' hold, and if they
fail the search goes on. `solve("section")` skips them, and such an answer cannot be locked.

## Constraint tiers

| Tier | Cost | Here |
|---|---|---|
| algebra | µs | ring ledges; lip holds a pull |
| section | ms | ink and ground `narrow` at `wall`; hoop > 2.5; joint invariants; brim; flat above the bed |
| mesh | s | hoop behind the meander > 1.36; hoop ledge; finger catch; ring behind notch; foot edges; overhangs (`check_piece`); ink and ground one piece each; M3 |
| slicer | min | `test_sliced_figures` |

Most twists fail on their sections (0.25 s a check), so only one that passes there is built and
held to the mesh tier (about 40 s). `solved.lock` is written only from such a solve.

**Measured** (section tier): `narrow` passes 0–76° and fails from 77°, the ground first; slow
tests scan both sides. It once failed at lone values too, twist 25, 39, 43 and 56, `wall` 1.37
and 1.53, `R` 23.25, 25.1 and more. Those holes were not in the ball: a corner's cusp can carry a
hair 1 µm long on its outline, which Clipper's `offset` turns inside out, into area outside the
cusp, and `_thickest` took that for thickness. Drawn in, a shape is now held within itself, and a
test holds `narrow` to its logic: wide enough for a wall is wide enough for every thinner one.

## Lock

`figures/naslakh_ball_twist/solved.lock`, JSON, one table per variant:

```json
{"base": {"twist": 76.0, "twist_max": 76.0, "binding": ["ground widths"],
          "solved_for": {"values": {"R": 22.5, "inset": 0.88, "sweep": 0.1, "...": 0},
                         "search": {"goal": "maximize twist", "from": 0, "to": 120, "step": 1.0},
                         "rules": {"hoop": "section > 2.5", "ground widths": "section"},
                         "drawn": {"chart": "Orthographic(steep=1.0)", "...": ""}}}}
```

Binding holds constraint names only, no coordinates. `model.py` builds from the lock, and
`lock()` refuses one whose `solved_for` is not the design's: another value, search, rule,
threshold, print limit (any of `PrintLimits`, as rules use some only inside their code) or thing
drawn (the chart, the meander), each named with what it was and is. It first held only the answer, so a ball whose
`sweep` or `inset` had changed was built at the old twist, feasible or not.

What it cannot see is code: a rule's function, the sign's drawing or the engine changed under the
same numbers. Solving at every import would (minutes); a test does it instead, and fails on any
difference.

## Phase 1 interface

(As first written: the twist pinned at 75. Today it is `free(0, 120, step=1.0, unit="deg")`
with `maximize(twist)`.)

```python
twist = pinned(75.0, lo=0.0, hi=120.0, step=1.0, unit="deg",
               why="printed and tested at 75; the solver reports how far it could go")
R     = fixed(22.5, why="45 mm across, the reference ball's size")
...
BASE = ScrewBall("naslakh_ball_twist", naslakh(joined=True, ring_out=RING_OUT), ...)  # today's

constraints = [
    Constraint("ink widths", "section", lambda env, b: narrow(b.sections["ink"], b.wall)),
    Constraint("ground widths", "section", lambda env, b: narrow(b.sections["ground"], b.wall)),
    Constraint("joint invariants", "section", lambda env, b: b.lattice.check_invariants(L)),
    (Measure("hoop", "section", hoop_mm) > 3.4).because("3.5 nominal; 2.5 mm peeled off"),
    (Measure("behind meander", "mesh", behind_mm) >= 2.3),
    Constraint("ink one piece", "mesh", one_piece("ink")),
    Constraint("ground one piece", "mesh", one_piece("ground")),
    Constraint("moves", "mesh", moves),            # M3: check_mechanics on the finished parts
]
DESIGN = Design("naslakh_ball_twist", vars={"twist": twist, "R": R, ...},
                objective=maximize(twist), constraints=constraints,
                build=lambda d, env: replace(BASE, twist=env["twist"], radius=env["R"], ...))
```

## Phase 2: the ball and its twist as steps

`ScrewBall` does every step of the model, fused in one class of ~40 fields. Phase 2 splits it
into steps a figure composes, so the figure reads as the model does: a ball; the sign projected
on it; the screw carrying that through the ball; two parts on either side of the seam; their
features. `ScrewBall` stays, rebuilt as one composition of these steps, for the engine tests and
the straight sketch.

**Acceptance: byte-identical meshes.** Golden hashes of today's parts (the naslakh ball and the
engine's toy balls) are recorded before any code moves, and must hold after. Builds are
deterministic; the steps keep every boolean operation in today's order. Byte hashes hold only
on the machine that recorded them; each part's volume and surface area (to 1e-5) hold anywhere,
and are what CI checks.

### Steps (`src/ulzy3d/ball/`, geometry; `ulzy3d.design` stays geometry-free)

| Step | Object | Today in `ScrewBall` |
|---|---|---|
| ball | `Sphere(radius, foot_r, segments)`: `solid()`, `low`, `supported_below` | `ball`, `low` |
| view | `Orthographic(steep)`, `Stereographic(steep)`: `radial(r, edge, R)` sign mm → section mm, `seen(r, R)` | `seen()`; identity radial |
| sign on the ball | `project(sign, chart, sphere, scale) -> Top`: `seam_r(c)`, `edge` | `ink.scale(inset·R)`, `c·inset·R` |
| screw | `Screw(rate, start, height, divisions)`: `turned(z)`, `extrude(cs)`, `slide(m, dz)` | `rate`, `turned`, `_extruded`, `slide` |
| seam | `carry(top, screw, gap, sweep, wall) -> Seam`: `sections` (ink, hole, ground), `lattice`, `extruded(name)` | `_unwarp`, `sections`, `_swept`, `lattice` |
| features | functions: `ring_ends`, `flat_depth`, `band_cut`, `flat_band`, `bevels`, `seam_groove`, `dimple_cut`, `dimple_rim`, `grip_cut` | the methods of the same names |
| parts | `seam.part(name) -> Part(name, body, side)` (replaces `inside()`/`outside()`): `add(m)`, `cut(m)`, `solid()` (adds, then cuts, in call order) | `_assembled` |
| figure | `BallFigure(name, sphere, top, screw, seam, make, summary_text)`: the `Piece`. `make()` returns `(parts, features)`, called on first use (built eagerly, `make solve` took 24 s, not 2 s); `members`, `features` are properties | `solids`, `parts`, `joints`, … |

### Decided (were open)

- `wall_r` = `chart.radial(edge) + 0.5`, where `edge` = `scale` (the disc's rim, as
  `inset · R` today). Orthographic: unchanged.
- `seen()` takes the radius after the chart: where the point lies in the section.
- Nothing divides by r yet; when something does, the chart supplies the limit.
- The safety net is the golden hashes, recorded first (see Acceptance).
- **M2 enforced:** `Part.add(m)` refuses `m` unless it lies inside the part's own side of the
  seam (`side` = the screw's extrusion of its section; `(m − side).volume() ≤ 1e-6`). Cuts are
  free. Known limit: the ground body sits about 0.004 mm³ outside `extruded("ground")` on a toy
  ball (the sphere's facets against the circle), so an addition built from the sphere surface
  could be refused by the 1e-6 threshold.

### The figure, composed (`design.py`)

```python
def _build(d, env) -> BallFigure:
    R, inset, rings = env["R"], env["inset"], (RING_IN, env["ring_out"])
    sphere = Sphere(R, env["foot_r"], SEGMENTS)
    top = project(naslakh(joined=True, ring_out=env["ring_out"]), CHART, sphere, inset * R)
    screw = Screw.through(sphere, env["twist"], DIVISIONS)
    seam = carry(top, screw, env["gap"], env["sweep"], env["wall"])

    def make():
        ends = ring_ends(sphere, seam, [
            (top.seam_r(c), env["hoop_end"] if c == max(rings) else env["ring_end"])
            for c in rings])
        band = band_cut(sphere, BAND, int(env["band_n"]), env["band_depth"], env["band_wall"])
        bev = bevels(sphere, seam, env["bevel"])
        h = flat_depth(sphere, seam, top.seam_r(rings[0]), env["ring_end"])
        # cut from half the gap outside the ring: that much deeper, to be `notch` into the ring
        notch = env["notch"] + seam.lattice.xy_gap / 2 if env["notch"] > 0 else 0.0
        flat = flat_band(sphere, seam, top.seam_r(rings[0]), top.seam_r(rings[1]), h, notch,
                         env["lip"])
        shared = ends + flat["cut"]
        ink = seam.part("ink").add(flat["ink"]).cut(shared).cut(bev["ink"])
        ground = seam.part("ground").add(flat["ground"]).cut(shared).cut(band).cut(bev["ground"])
        return [ink, ground], {"ring_ends": ends, "band": band, "flat": flat, "flat_z": h,
                               "bevels": bev}
    return BallFigure(NAME, sphere, top, screw, seam, make, summary(R, env["twist"]))
```

The ball has no seam groove, grip or dimple, so it makes no cut for them. ScrewBall still
subtracts them empty, so this composition's meshes differ from ScrewBall's in the last bit; the
shape is the same (volume and area, `test_shapes_are_todays`), and the byte hashes were
re-recorded once for it. Every radius of a round
seam is `top.seam_r(c)`. Two were `c * inset * R`, to keep the recorded bytes, and any other chart
was refused; the bytes turned out the same without.

Constraints read the figure: `fig.seam.sections`, `fig.seam.lattice`, `fig.assembled()`,
`fig.features["band"]`, `fig.top.seam_r(...)`. `CHART` may be any chart; the rules judge the
ball it gives.

## Variants

- **A, baseline**: twist solved, maximised: 76; binding "ground widths" (77 fails).
  (First: twist pinned 75, headroom 76.)
- **A′, the question turned round** (test only): twist fixed at the solved 76 (read from
  `solved.lock`), `R` free 18–30 step 0.05, minimise. **Measured**: 22.45, binding "ground
  widths". Going up in R the ink's widths hold first (from 22.35), then the ground's. At twist 75: 22.35, the ground too. An earlier version said the hoop binds, then held to 3.4: on a
  0.5 grid all three fail at 22.0 and none at 22.5, which does not tell them apart. So the 22.5
  chosen is 0.05 above the least, not the least itself.
- **B, stereographic: dropped** (2026-12-19), no figure of it; a test builds it: widths,
  hoop ledge, ring behind the notch and moves fail. The sign drawn through a stereographic chart, edge kept at 56.7°.
  Predicted infeasible at any twist: the ring narrows ×0.60 in plan (1.98 → 1.19 mm measured < 1.6).
  **Measured** (one-off probe, sign warped radially, `narrow` at wall 1.6; only twists 0 and 75
  probed): infeasible at both. Ink and ground both fail ("narrower than 1.60 mm somewhere"; 5
  thinned places at 0°, 7 at 75°); the messages are identical, and the ground's ring cut follows
  the ink's ring (offset by the gap), so the ring is the likely cause for both. The ring maps to
  17.62–18.81 mm, 1.19 mm wide (1.98 unwarped). A separate opening test on the ring band (not
  `narrow`) has it survive only up to 1.15 mm; the warped ink's widest feature is 2.95 mm.
  A thinner wall does not save it: at the 1.2 mm print limit the ring still fails by 0.05 mm.
  A wider ring would change the sign, and matching the chart at the ring was not tried. The
  `Stereographic` chart stays in the engine, tested, with no figure on it.

## Report (shape)

```
twist    76     solved (most); 77: ground widths fail
hoop     3.46   > 2.5 (slack 0.96)          a print peeled at 2.5
behind   2.35   > 1.36                      [mesh] the same print
```

## Open

- Surface widths and thickness square to the seam (×0.86 at the rim) as constraints: both would
  lower the solved twist below 76.
- Free `inset`: trades sign size for hoop strength; needs a second objective.

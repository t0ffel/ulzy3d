# ulzy3d

3D-printable jewelry and fidgets from Buryat ornaments, built with manifold3d.

Each figure is a folder in `figures/`, built and tested only when you name it. They share one
engine, `src/ulzy3d/`.

```
make                                              # all commands and figures
make list                                         # every figure and its size
make figure FIG=soyombo_twist                     # build/soyombo_twist/soyombo_twist.3mf
make figure FIG="bracelet_meander soyombo_twist"  # both on one plate
make export FIG=bracelet_meander                  # build/bracelet_meander/bracelet_meander.stl
make render FIG=soyombo_twist                     # build/soyombo_twist/soyombo_twist.png, a picture
make sketch FIG=NAME                              # run a figure's sketch.py, if it has one
make solve FIG=NAME                               # rewrite figures/NAME/solved.lock from its design.py
make test FIG=soyombo_twist                       # test one figure
make test-engine                                  # test the engine
make test-all                                     # both, for every figure
```

The 3MF is laid out for a Bambu P2S plate. `make figure`, `make export` and `make render` run
`uv run ulzy3d plate`, `export` and `render`, which can also write elsewhere (`--out`, `--dir`).
All output goes to `build/`, which git ignores.

Open the 3MF in Bambu Studio, choose PLA, slice. Each figure is one object, so its
print-in-place joints keep their clearances; only soyombo_ball, soyombo_mantra and
naslakh_ball_twist, put together by hand, are one object per part. No supports, except under naslakh_ball_twist.

- **bracelet_meander**, openwork links of a meander band, prints flat. So do the other bracelets.
- **bracelet_meander_negative**: the links are that meander's background, its strokes cut away.
- **bracelet_spiral**: each link a pair of square spirals.
- **soyombo_twist**, the twist fidget, prints upright as exported. An үүлэн хээ (cloud band) frieze
  runs round the moon's outer dish, raised 0.8 mm, with one whole curl on every wedge. The flame is
  flat and rounded, the flat figures' flame, in one piece on a post through the middle; the
  other wedges slide round the post.
- **soyombo_spinner**, on a caged roller bearing, prints flat, cage and all. Hold the inner ring and
  flick the flame or the moon round the sun, which is the hole. Clouds join the three, a cloud
  scroll is engraved along the moon and a small flame in the flame. A drop-shaped hole in the flame
  takes a cord to hang it by.
- **soyombo_click** clicks round instead: hold the sun, an open ring with a meander on its face, and
  turn flame and moon, 36 clicks a turn. Prints flat and in place. The first turn may need a firm
  twist. For a softer or harder click set `finger_lines` in its `design.py` to 3 or 5. Slice it in
  plain PLA: matte and silk are too weak for its fingers.
- **soyombo_gear**, that spinner as a machine, prints flat and in place. Hold the toothed hub, which
  is the sun, and turn flame and moon: six planet gears roll between. The moon is a piece of a cog
  wheel. The hex hole in the flame takes a cord.
- **soyombo_ball** has a whole ball for its sun, which turns any way in its ring. It prints as five
  parts. Press the two halves of the sun together on the pin, lay the ball in the body from the
  front, drop the rayed cap in and turn it clockwise until it clicks; the other way opens it. No
  glue. For two colours, give the parts different filaments, or move the body to a plate of its
  own.
- **soyombo_gyro** has a gyroscope for its sun: three rings one inside the other, each on two pins
  square to the last, that tumble any way round an open middle. Prints flat, in place, in one go.
  Work the rings loose by hand first. If one sticks, raise `pin_gap_mm` in its `design.py`, then
  `make solve FIG=soyombo_gyro`. The hole in the flame takes a cord.
- **soyombo_mantra** is a pocket prayer wheel, 83 mm across. Its sun is a dial: a turn of it, clockwise,
  brings the next syllable of ཨོཾ་མ་ཎི་པདྨེ་ཧཱུྃ to the window, its sound under it in Latin capitals, and
  clicks. It does not turn back. It prints as four flat parts. Lay the wheel in the case, set the dial
  in the wheel, its pit up, below the middle, and press the lid straight down, its key under the flame,
  until it snaps. To open it, lift the lid with a fingernail in the notch at the bottom. No glue. For letters in a second colour print the wheel on
  a plate of its own and change filament at 2.4 mm; for the moon, the lid likewise, at 2.8 mm. For a softer or
  harder click set `finger_lines` in its `design.py` to 3 or 5, for the lid's snap `tab_lines`, likewise (at 5 it is hard to open by hand); then
  `make solve FIG=soyombo_mantra`. Slice it in plain PLA. Printed once and mended since, not printed again yet, and **have a reader of
  Tibetan check the lettering first**. The hole in the flame takes a cord.
- **gyro_ball_meander** is a gyroscope in a 50 mm ball, levelled top and bottom: two rings that
  tumble any way round an open middle, a meander round the ball and round each ring. Its joints are
  soyombo_gyro's. Prints flat, in place, in one go. Work the rings loose by hand first. If one
  sticks, raise `pin_gap_mm` in its `design.py`, if they are loose, lower it; if one pops out, raise
  `pin_grip_mm`; then `make solve FIG=gyro_ball_meander`.
- **naslakh_ball_twist**, a 45 mm ball of two parts that screw together. From above, the two
  colours draw the түмэн наслах (tümen naslakh, "live ten thousand years"), the round longevity
  sign: the black part is its strokes, the white part its ground, a hoop round the middle,
  3.5 mm thick, holding the ground together. They interlock right through the ball along a 76° twist (the most the widths allow), so from
  below the sign comes out swirled. Round its middle, on the white hoop, runs the square
  meander of soyombo_ball, raised 0.7 mm. Each part prints upright on its foot with **tree supports**
  under the lower half of the ball, as the vortex ball it is after is printed: support type
  tree(auto), style tree slim, threshold 42°, not on build plate only, with a 5 mm brim: on
  its foot each part is separate strips, joined only higher up. Give the parts two filaments, or put each on a plate of its own. Screw the
  white part down onto the black one, turning it as it goes; to take it apart, lift the white
  part turning it anticlockwise (seen from above). It comes apart by pushing and pulling:
  underneath, the black ring is levelled flat, a short cylinder with a notch round its side
  for a finger to catch and pull the black part out by while the other hand holds the white
  hoop; the top keeps the ball's curve. Both parts' edges are bevelled 0.3 mm at the foot,
  so the first layer's squish does not catch. Its sketch,
  `make sketch FIG=naslakh_ball_twist`, is the same design without twist, `naslakh_ball_straight`,
  written to `build/naslakh_ball_straight/`: it slides straight, the sign exact from both ends.

## Adding a figure

Make a folder, `figures/NAME/`. Its name is all the registration there is: first the kind, then
what sets it apart from its siblings, a bracelet's ornament or how a Soyombo moves. No numbers.

1. **Sketch**, `sketch.py`: one quick, self-contained script that writes a picture and a 3MF for a
   test print, `build/NAME/NAME.png` and `NAME.3mf`. Once there is a model, `NAME.3mf` is the
   model's: if you keep the sketch, have it write `sketch.png` and `sketch.3mf` instead.
   Sketches are disposable: checked in as a record, but nothing imports or tests them, and nobody
   keeps an old one working when the engine changes.
2. **Model**, `model.py`, once the shape is settled: defines `PIECE`, with the methods of `Piece`
   (`piece.py`), `name` the same as the folder's, and its mechanism a `Joint`. It never imports
   the sketch. Now `make figure` and `make test` know it.
3. **Design**, `design.py`, optional: a figure may define itself as variables with their
   reasons, constraints and an objective (`ulzy3d.design`). Each variable says where its value
   comes from: `free` (solved), `choice`, `override` of a limit, `limit` or `derived`; each
   constraint what it rests on: design, physical, evidence (a print failed) or function. Keep
   what was decided apart from what is dictated. `model.py` then builds `PIECE` from
   `solved.lock`. When the design changes, `make solve FIG=NAME` prints how far each number could
   go and rewrites the lock (a stale one is refused).
4. **Tests**, `test_NAME.py`: only what is special to this figure. `checks/` already holds it to
   the print limits and its joints' contracts.

For a bracelet, `model.py` is one `Chain` with an ornament grid and a clasp; for a twist fidget, a
`TwistFidget`. Longer models can be split: `from .flame import ...`.

Figures import the engine, never each other, and the engine imports no figure (a test sees to
it). What a second figure needs moves into the engine.

## Releasing

`git tag v0.1.0 && git push origin v0.1.0`. For any tag `v*`, `.github/workflows/release.yml` runs
`make test-all`, then publishes a GitHub release with every figure's 3MF and picture.

## Layout

```
figures/NAME/           sketch.py, model.py, design.py, solved.lock (the last two optional),
                        test_NAME.py
src/ulzy3d/             the engine
  design/               variables, constraints, one-variable solve, lock
    rules.py              rules every figure shares: prints without supports
  figures.py            finds the figures by folder, loads those named
  cli.py                `ulzy3d` command (list / plate / export / render)
  piece.py              Piece: the interface every figure has, all the CLI and checks rely on;
                        SolidPiece and LoosePiece, bases for figures made of manifold3d solids
  grid.py               ornament grids ('#' solid, '.' cut): rects, framed, negative
  drawings/             flat drawings as SVG files, to be redrawn without touching code: see its README
  ornaments.py          ornament motifs as grids, and the meander as a drawing
  limits.py             PrintLimits: every print and material limit, in one place
  brim.py               would the slicer give a part a brim, from its foot and height
  joints/               composable joint primitives + built-in mechanical verification contracts:
    base.py               Joint, BoundJoint, verify_all
    beam.py               cantilever strain (no CAD)
    hinge.py              RevoluteHinge
    snap.py               CantileverSnap, RampBarb, DiamondDetent
    tbar.py               TBarJoint
    screw.py              ScrewSlideJoint
    lattice.py            ScrewLattice: a twisted extrusion of any section against its outside
    roller.py             RollerBearing
    caged.py              CagedRollerBearing
    click.py              ClickRing: a ring that clicks round a hub on springy fingers
    planetary.py          PlanetaryGears
    gimbal.py             GimbalRings
    bayonet.py            BayonetSocket
    lathe.py              lathe(): turned solids, for the round joints
    solids.py             box(), rods, moves and overlaps, for the flat, boxy joints and chains
  gridhinge.py          GridHinge: RevoluteHinge recessed into a link's ornament grid
  pattern/              cultural ornament engine (pure NumPy, no CAD):
    strokes.py            G1-continuous Line/Arc/CubicBezier/biarc paths + 2D SDFs
    symmetry.py           all 7 frieze and 17 wallpaper groups (folding + exact SDF tiling)
    motifs.py             curved Buryat motifs (ever_ugalz, uulen_khee, uulen_scroll, ulzy, lotus_petal)
    surface.py            conformal UV charts & 3D SDF wrapping (rings, cuffs, revolved bodies)
  emblem.py             the Soyombo's flame, moon and rays from the front, as drawings
  bridges.py            the low bridges that hold flame and moon to the sun's ring; their strength
  flat/                 the flat Soyombo, for figures that print lying down: flame, moon and clouds as
                        solids, engraved and balanced, with their variables and rules
  naslakh.py            the түмэн наслах, the round longevity sign, as a drawing; its ring measured
  ball/                 a ball of two parts that screw together, in steps:
    sphere.py             Sphere, and project(): a sign projected onto its top (Top)
    charts.py             Chart: Orthographic, Stereographic
    screw.py              Screw: a constant twist along z
    seam.py               carry(): the sign carried down the screw as a Seam (sections, lattice, parts)
    features.py           ring ends, flat, bevels: cuts and additions
    figure.py             Part (body, additions, cuts) and BallFigure, the Piece
    measure.py            what a built ball measures, for constraints: ledge, notch, foot, brim
  band.py               a drawn band cut into a ball, round it or over a dome; its thinnest lines
  relief.py             flat relief (strokes, slabs) wrapped onto a pattern surface as a mesh
  chain.py              Chain: links, hinges, wrist sizing from a section grid
  clasps.py             Clasp base + BoxClasp (snap box), ToggleClasp (T-bar), LatchClasp (fold-over);
                        the chamfer every bracelet piece gets
  fidget.py             TwistFidget: any silhouette cut into spiral wedges by a ScrewSlideJoint,
                        with bevelled edges and reliefs trimmed at the seams
  plate.py              meshes, P2S plate layout, 3MF + STL writers (any models, mixed)
  render.py             PNG pictures of any model, in plain NumPy: no display or GPU
  printcheck.py         check_piece: overhangs, bridges and mid-air starts of any piece
  slicecheck.py         runs the slicer, checks G-code beads against the 3MF's bodies
checks/                 what figures must pass, run on those named:
  test_every_figure.py    interface, joint contracts, no supports (above a figure's
                          `supported_below`), fits the plate, STL
  test_every_chain.py     bracelets: sizing, hinges, clasp closure, layer-by-layer walls and gaps
  test_every_clasp.py     bracelets, per clasp type: snap / insertion / fold simulations
  test_sliced_figures.py  the sliced plate; only with `pytest --slicer`
tests/                  the engine's own tests, on toy pieces; a file per module
```

### Running the tests (people and coding agents)

- Changed one figure: `make test FIG=NAME`. From 10 seconds to a minute and a half.
- Changed the engine: `make test-engine` while editing, and `make test-all` before merging. Every
  figure has to stay printable, also the old ones.

`FAST=1` with any of these leaves out the tests marked `@pytest.mark.slow` (layer slicing, joint
simulations, exports, most Soyombo wedge checks); `make test-fast` is `make test-all FAST=1`, about
half a minute. Mark a new test slow if it takes more than a few seconds.

All run on 6 parallel workers. To add options, call pytest yourself:
`uv run pytest -n 6 checks figures/NAME --figure NAME`. Do not run the whole suite as plain
`uv run pytest`: that is one process and takes about 15 minutes instead of about 3. For a single
file or a few tests, plain `uv run pytest tests/test_grid.py` is fine.

A full run on 6 workers takes about 11 GB of memory. Do not run two at once on a 16 GB machine,
in other worktrees either: the kernel kills workers (`node down: Not properly terminated`).
Wait for the other run to end. `JOBS=4` uses fewer workers.

GitHub Actions (`.github/workflows/ci.yml`) runs `make test-all` on every pushed branch, then builds
every figure; the 3MF, STL and PNG files are the run's `figures` artifact, kept for 14 days. It
does not run the slicer.

`make test-slicer [FIG=...]` slices each figure's P2S 3MF (stock 0.20 mm profile, PLA Basic) and checks
that no bead joins two print-in-place bodies, no stem or wall drops out and there is no support.
It uses OrcaSlicer if it finds one, else Bambu Studio (Linux, or the Windows install from WSL).
`ULZY3D_SLICER=/path/to/executable` picks one; if its Bambu Lab profiles are not beside it, add
`ULZY3D_SLICER_PROFILES=/path/to/resources/profiles/BBL`. An AppImage must be extracted first
(`--appimage-extract`; then use `squashfs-root/AppRun`).

Printability (`printcheck.check_piece(piece)`): every part of every figure is
checked against `PrintLimits` (`limits.py`) for overhangs and for layers that start in mid-air.
A piece of planes and horizontal cylinders can have its own `overhangs(layer)`, as `Chain` does,
so that bridges, hinge pins and holes are judged as such: `printcheck.overhangs` finds those faces
again in the mesh. Any other is judged more bluntly: nothing may slope more than 45 deg from
vertical, so no flat bridges, however short.

Joint primitives (`joints/`): `RevoluteHinge`, `CantileverSnap` (with `RampBarb` or
`DiamondDetent`), `TBarJoint`, `ScrewSlideJoint`, `RollerBearing`, `CagedRollerBearing`,
`ClickRing`, `PlanetaryGears`, `GimbalRings` and `BayonetSocket`. Each carries closed-form
clearance / wall / beam-strain invariants and 3D motion-trajectory collision sweeps. Any figure
(or any custom assembly passed to `verify_all(piece)`) exposing bound joints from `.joints()`
gets full mechanical simulation tests automatically.

A `ScrewSlideJoint` needs end stops, or its wedges slide right out of each other: give it a
`stop_zone`, the heights between which the body is wide enough to wall in the stop grooves.
Each tongue then carries a peg that runs in a groove closed at both ends, as in the dragon egg,
and neighbours stop after `travel` mm either way. `check_mechanics` slides every wedge up and
down past the next one and fails if nothing stops it.

Clasps: bracelet_meander has the snap box, bracelet_meander_negative the T-bar toggle,
bracelet_spiral the fold-over latch. Pick one with `Chain(section, clasp=ToggleClasp)`; the links resize so the closed ring still fits
the wrist. New clasp: subclass `Clasp` (start/end pieces, `reach`, `length`, `joints`).
`reach` and `length` are classmethods (class constants only): the chain is sized from them,
then the clasp is built from the resulting `Frame` (width, hinge, ornament).

- **Toggle**: push the T-bar up into the ring's pocket from the wrist side (window faces
  out). To open, slacken the bracelet and push the bar down through the window.
- **Fold-over latch**: fold the lever down into the catch until the teeth click. To open,
  lift the end of the lever.

## License

Copyright (c) 2026 Anton Sherkhonov.

Everything in this repository is licensed under [CC BY-NC-SA 4.0](LICENSE). That covers the
engine (`src/ulzy3d/`), the figures (`figures/`), the tests and tooling, and everything built from
them: the 3MF, STL and PNG files in `build/`, and prints of them. You may share and remix
them with credit, under the same license, but not commercially. Don't sell the code, the models
or prints of them.

The traditional ornaments themselves (the meander, the Soyombo) belong to no one; the license
covers only this code and these models of them. For commercial use, ask the author.

# ulzy3d

3D-printable jewelry and fidgets from Buryat ornaments, built with build123d and manifold3d.

```
make            # build/bracelets_p2s.3mf: all bracelets side by side on a Bambu P2S plate
make sketch SKETCH=soyombo_flat   # run one sketch, output in build/sketches/ (see below)
make soyombo    # build/soyombo.3mf: Soyombo twist fidget
make soyombo-flat   # build/soyombo_flat.3mf: flat Soyombo spinner
make mixed      # build/mixed_p2s.3mf: all bracelets and the fidget on one plate
make export     # build/<name>.stl + .step per bracelet
make test       # the whole suite on 6 parallel workers
make test-fast  # the same without the slow geometry tests
make test-slicer    # slice the plates headless and check the G-code (see below)
uv run ulzy3d --help
```

`ulzy3d list` shows every piece, bracelets and fidgets. `plate` and `export` take any of
those names; with none they mean all bracelets. `ulzy3d export NAME` writes an STL, plus a
STEP if the piece has exact CAD geometry: the bracelets do, the Soyombo fidgets are mesh only.

Open the 3MF in Bambu Studio, choose PLA, slice. Each bracelet is one object, so its
print-in-place hinges and clasp keep their clearances. Print flat, no supports.
`ulzy3d plate soyombo` writes the twist fidget: prints upright as exported, no supports.
An үүлэн хээ (cloud band) frieze runs round the moon's outer dish, raised 0.8 mm, with one
whole curl on every wedge.

`ulzy3d plate soyombo_flat` writes the spinner: prints flat, no supports. Hold the inner ring
and flick the flame or the moon round the sun, which is the hole.

## From sketch to model

A new piece starts as a sketch. Once its shape is settled, it is built again as a proper model.

1. **Sketch**: one script, `sketches/NAME.py`, quick and self-contained. `make sketch SKETCH=NAME`
   runs it; it writes a picture and a 3MF for a test print to `build/sketches/`. Sketches are
   disposable: checked in as a record, but nothing imports, builds or tests them, and nobody
   keeps an old one working when `ulzy3d` changes.
2. **Model**: a module in `src/ulzy3d/` with the methods of `Piece` (`piece.py`), its mechanism
   a `Joint`, entered in the catalogue. The tests hold it to the print limits and the joint's
   contract; `plate` and `export` write it to `build/`. It never imports the sketch.

All output goes to `build/`, which git ignores.

## Layout

```
assets/                 reference images of the ornaments
sketches/               disposable first drafts, one script each; not tested
src/ulzy3d/
  grid.py               ornament grids ('#' solid, '.' cut): rects, framed, negative
  ornaments.py          ornament motifs as grids
  limits.py             PrintLimits: every print and material limit, in one place
  joints/               composable joint primitives + built-in mechanical verification contracts:
    base.py               Joint, BoundJoint, verify_all
    beam.py               cantilever strain (no CAD)
    hinge.py              RevoluteHinge
    snap.py               CantileverSnap, RampBarb, DiamondDetent
    tbar.py               TBarJoint
    screw.py              ScrewSlideJoint (manifold3d, like roller.py; the others use build123d)
    roller.py             RollerBearing
    solids.py             box() from coordinate bounds
  gridhinge.py          GridHinge: RevoluteHinge recessed into a link's ornament grid
  pattern/              cultural ornament engine (pure NumPy, no CAD):
    strokes.py            G1-continuous Line/Arc/CubicBezier/biarc paths + 2D SDFs
    symmetry.py           all 7 frieze and 17 wallpaper groups (folding + exact SDF tiling)
    motifs.py             curved Buryat motifs (ever_ugalz, uulen_khee, uulen_scroll, ulzy, lotus_petal)
    surface.py            conformal UV charts & 3D SDF wrapping (rings, cuffs, Soyombo)
  relief.py             flat relief (strokes, slabs) wrapped onto a pattern surface as a mesh
  piece.py              Piece: the interface every product has, all the CLI relies on
  chain.py              Chain: links, hinges, wrist sizing from a section grid
  clasps.py             Clasp base + BoxClasp (snap box), ToggleClasp (T-bar), LatchClasp (fold-over)
  bracelets.py          BRACELETS catalogue: name -> Chain
  plate.py              meshes, P2S plate layout, 3MF + STL writers (any models, mixed)
  printcheck.py         check_piece: overhangs, bridges and mid-air starts of any piece
  slicecheck.py         runs the slicer, checks G-code beads against the 3MF's bodies
  fidget.py             TwistFidget: any silhouette cut into spiral wedges by a ScrewSlideJoint,
                        with bevelled edges and reliefs trimmed at the seams
  soyombo.py            the Soyombo: silhouette, flames, sun band, moon frieze; FIDGETS catalogue
  soyombo_flat.py       the flat Soyombo spinner: flame and moon round a RollerBearing, the sun
  cli.py                `ulzy3d` command (list / plate / export)
tests/
  test_grid.py          grids and sections, no CAD
  test_joints.py        automatic joint contract verification across catalogue + negative controls
  test_pattern.py       G1 strokes, 7 frieze + 17 wallpaper groups, Buryat motifs, conformal UV/SDF
  test_relief.py        wrapped relief, up to a frieze-group tiling on a ring
  test_chain.py         geometry, hinges, clasp closure, for every bracelet
  test_clasps.py        clasp mechanics per clasp type: snap / insertion / fold simulations
  printing.py           print limits re-exported from limits.py
  test_piece.py         the Piece interface across the catalogue; the CLI with an added fidget
  test_cli.py           end-to-end exports and plate layout
  test_print.py         every piece prints without supports, no printer; bad shapes are caught
  test_slicecheck.py    the G-code checker on hand-written G-code, no slicer
  test_slicer.py        the sliced plates; only with `pytest --slicer`
  test_fidget.py        a plain fidget with its own joint: grooves and reliefs follow its seams
  test_soyombo_flat.py  flat Soyombo: balance, emblem proportions, webs
  test_soyombo.py       Soyombo profile, wedge joints and slide, relief and flame details, 3MF
```

### Running the tests (people and coding agents)

Run the whole suite on 6 parallel workers: `make test`, or `uv run pytest -n 6` to add options.
Do not run it as plain `uv run pytest`: that is one process and takes about 15 minutes instead
of about 3. For a single file or a few tests, plain `uv run pytest tests/test_grid.py` is fine.

While editing, `make test-fast` gives an answer in about half a minute. It leaves out the tests
marked `@pytest.mark.slow` (layer slicing, joint simulations, exports, most Soyombo wedge checks),
so run `make test` before merging. Mark a new test slow if it takes more than a few seconds.

A full run on 6 workers takes about 11 GB of memory. Do not run two at once on a 16 GB machine,
in other worktrees either: the kernel kills workers (`node down: Not properly terminated`).
Wait for the other run to end. `make test JOBS=4` uses fewer workers.

`pytest --slicer` slices the generated P2S 3MFs (stock 0.20 mm profile, PLA Basic) and checks
that no bead joins two print-in-place bodies, no stem or wall drops out and there is no support.
It uses OrcaSlicer if it finds one, else Bambu Studio (Linux, or the Windows install from WSL).
`ULZY3D_SLICER=/path/to/executable` picks one; if its Bambu Lab profiles are not beside it, add
`ULZY3D_SLICER_PROFILES=/path/to/resources/profiles/BBL`. An AppImage must be extracted first
(`--appimage-extract`; then use `squashfs-root/AppRun`).

New bracelet: add its grid to `ornaments.py` and an entry to `BRACELETS`;
tests, `make` and the plate pick it up automatically.

New fidget: build a `TwistFidget` (`fidget.py`) and add it to `FIDGETS` in `soyombo.py`;
`list`, `plate`, `export` and the joint, printability and slicer tests pick it up by
name. Another kind of product needs only the methods of `Piece` (`piece.py`) and a place in
`catalogue()`; `export_step` and `overhangs` are optional.

Printability (`printcheck.check_piece(piece)`): every part of every piece in the catalogue is
checked against `PrintLimits` (`limits.py`) for overhangs and for layers that start in mid-air.
A piece with exact CAD geometry can have its own `overhangs(layer)`, as `Chain` does, so that
bridges, hinge pins and holes are judged as such. Any other is judged by its mesh: nothing may
slope more than 45 deg from vertical, so no flat bridges, however short.

Joint primitives (`joints/`): `RevoluteHinge`, `CantileverSnap` (with `RampBarb` or
`DiamondDetent`), `TBarJoint`, `ScrewSlideJoint` and `RollerBearing`. Each carries closed-form
clearance / wall / beam-strain invariants and 3D motion-trajectory collision sweeps. Any piece in
`BRACELETS` or `FIDGETS` (or any custom assembly passed to `verify_all(piece)`) exposing
bound joints from `.joints()` gets full mechanical simulation tests automatically.

A `ScrewSlideJoint` needs end stops, or its wedges slide right out of each other: give it a
`stop_zone`, the heights between which the body is wide enough to wall in the stop grooves.
Each tongue then carries a peg that runs in a groove closed at both ends, as in the dragon egg,
and neighbours stop after `travel` mm either way. `check_mechanics` slides every wedge up and
down past the next one and fails if nothing stops it.

Clasps: bracelet1 snap box, bracelet2 T-bar toggle, bracelet3 fold-over latch. Pick one
with `Chain(section, clasp=ToggleClasp)`; the links resize so the closed ring still fits
the wrist. New clasp: subclass `Clasp` (start/end pieces, `reach`, `length`, `joints`).
`reach` and `length` are classmethods (class constants only): the chain is sized from them,
then the clasp is built from the resulting `Frame` (width, hinge, ornament).

- **Toggle**: push the T-bar up into the ring's pocket from the wrist side (window faces
  out). To open, slacken the bracelet and push the bar down through the window.
- **Fold-over latch**: fold the lever down into the catch until the teeth click. To open,
  lift the end of the lever.

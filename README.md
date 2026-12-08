# buryad

3D-printable jewelry from Buryat ornaments, built with build123d.

```
make            # build/bracelets_p2s.3mf: all bracelets side by side on a Bambu P2S plate
make export     # build/<name>.stl + .step per bracelet
make show       # all bracelets side by side in OCP CAD Viewer (make show-bracelet1: one)
make test
uv run buryad --help
```

Open the 3MF in Bambu Studio, choose PLA, slice. Each bracelet is one object, so its
print-in-place hinges and clasp keep their clearances. Print flat, no supports.

## Layout

```
assets/                 reference images of the ornaments
src/buryad/
  grid.py               ornament grids ('#' solid, '.' cut): rects, framed, negative
  ornaments.py          ornament motifs as grids
  chain.py              Chain: links, hinges, box clasp, wrist sizing from a section grid
  bracelets.py          BRACELETS catalogue: name -> Chain
  plate.py              P2S plate layout + 3MF export
  printcheck.py         overhang / bridge / cantilever finder for flat-printed pieces
  cli.py                `buryad` command (list / plate / export / show)
tests/
  test_grid.py          grids and sections, no CAD
  test_chain.py         geometry, hinges, clasp simulation, for every bracelet
  test_cli.py           end-to-end exports and plate layout
  test_print.py         overhangs and bridges within printable limits, no printer
```

New bracelet: add its grid to `ornaments.py` and an entry to `BRACELETS`;
tests, `make` and the plate pick it up automatically.

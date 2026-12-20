# Drawings: design

Status: built, on the branch `drawings`, on top of `2026-12-19-soyombo-ball-constraints-design.md` as far as that is built: its
ring height and lock, not yet its bridges nor its meander's depth. Started before that figure was printed.

## Intent

Flame, moon, rays and meander are shapes someone drew, but they live as code: splines, circles, hulls and a grid of
cells, mixed with millimetres and with the mechanism round them. Make each a drawing, in a file, that can be opened, looked at
and redrawn without touching code, and give it depth by one general step.

## Goals

- `Drawing`: one record for a flat drawing, what it is drawn against, and what a redrawing must keep.
- Flame, moon, rays and the ball's meander as SVG files.
- One general step, `ridge`, that makes flame and moon solid; the rays take `slab`, which is there.
- `soyombo_ball` uses them, and looks as it does now. The spinner's flame is the same file, so there is one flame, not two.
- A redrawn flame, moon and band, the band with curves, go through without a change of code, and a test shows it.

## Non-goals

- New looks, or any change of a size or a joint.
- Where numbers come from, and rules over them: the constraints spec, already built. One rule is added, one variable
  becomes two, and the meander's rule and depth no longer count cells (last section).
- The gear's and the twist's flames, which are drawings of their own in their own code, and the moon of spinner and gear:
  they need `moon_circles` as circles, for the scroll's chart and the bushings. So a redrawn `moon.svg` changes the ball only.
- The other users of the text grid `ORNAMENT1`: bracelets, the twist's sun and the naslakh ball's hoop. They are migrated later, each with its own
  checks; until then grid and `meander.svg` are two sources, and a redrawn meander changes the soyombo ball only.
- Projecting the flame. A projection (`ball.project`) is for a drawing on a curved face, as the naslakh sign on its
  ball. Here flame and moon lie flat: they are placed and ridged.
- The naslakh sign as an SVG: a follow-up (below).

## What it is

A drawing is **flat, without a size, and can be redrawn without changing any
mechanism**. One word for it everywhere, in text and code: *drawing*. All three must hold:

1. *Flat*: an outline in the plane. It could be printed on paper.
2. *No millimetres*: what it is drawn against, the ring or a tile, is in the drawing, and gives its scale; it never says how big, deep, steep or
   how many. Those belong to the figure that uses it.
3. *Replaceable*: another drawing in its place needs no change of code. Sizes that follow from it (a bridge's width, the
   distance to the ring) are worked out again; at worst a rule fails, and says which.

**What a redrawing must keep** is small, and stated in code, beside the drawing's name: how many outlines, that they have no
holes, and which **marks** the file must have. A mark is a circle with a name, at a place others rely on. Where each must
be is stated too, so that one left out, or left behind when the outline moved, is named at once:

| Drawing | Outlines | Marks, and where they must be | Stored as |
|---|---|---|---|
| `FLAME` | 1, no holes | `foot` (0, -62), on the edge: where it is nearest the ring. `cord` (3.5, 60), inside: the hole for a string or key ring | `flame.svg` |
| `MOON` | 1, no holes | `cradle`, on the edge: where it is nearest the ring | `moon.svg` |
| `RAYS` | any number, no holes | `halo`, a circle about the ring's centre: its radius counts | `rays.svg` |

These three need `ring` as well, 112 units in radius today. `foot` and `cradle` lie on the middle line, x = 0, where the bridges run. On
the edge means within a thousandth of the ring's radius, 0.02 mm on the ball: room for the sides a curve is cut into.

**The meander is drawn against its tile**, not the ring: a rectangle `tile`, one repeat of the band. How often it repeats gives its
scale. What it must keep:

- it lies within the tile;
- its two ends join: what the outline meets at the tile's left edge, it meets at the right one;
- any number of outlines, and holes are allowed: a hole is an island of ground.

The tile's left edge is where the ball's domes meet; today that is the middle of a bar, so the bar is drawn as a half at either end. The tile's middle
height runs on the ball's widest line. Above and below the tile is plain ball.

**The ring is drawn in each of the three**, as a circle `ring`. It is their only unit: scale is the figure's ring radius over that
circle's radius, place is that circle's centre on the figure's. So no text says "112 = ring radius" for code to
contradict, and what were numbers in code are simply how things are drawn: moon 4/3 of the ring, a sixth
of it away, as the flame is. Checked: placed so, flame, moon and cord hole are today's exactly.

The halo is a trim of the cap, no drawing, but where it runs is part of the sunburst: its circle is drawn with the rays, and
only its depth is the figure's. The rays are one drawing, the whole sunburst: how many, how long and how
wide is all in it, and the figure has no number for them.

## How it is stored

As asset files: one SVG per drawing. Whether a shape was first made by eye or by a rule is how it
came about, not what it is; once unitless, nothing in it is left to compute.

```
src/ulzy3d/drawings/
    __init__.py                     Drawing, and the loader
    flame.svg, moon.svg, rays.svg, meander.svg
    README.md                       how to redraw one
```

**All drawings are the engine's**, used by one figure or by many: one place to look, one loader's path, one test that every drawing keeps
what it must. The rays are the Soyombo's, as flame and moon are, and the next figure with a sun may want them. A figure holds no drawing,
only which it uses and how big, deep and where.

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-115 -140 230 448">
  <desc>As in the Mongolian state emblem. Circles are marks: only their centres count, but for the ring's radius.</desc>
  <circle id="ring" cx="0" cy="192.6667" r="112"/>
  <path id="outline" d="M-62,0 C..."/>
  <circle id="foot" cx="0" cy="62" r="1"/>
  <circle id="cord" cx="3.5" cy="-60" r="1"/>
</svg>
```

- `id="outline"` is the drawing; `id="tile"`, in the meander, is a rectangle, the only one that is read; every other `id` is a circle, a mark: its centre, and for `ring` and `halo` its radius
  too. The other marks' radii mean nothing: the figure sizes the cord's hole, 1.5 mm. `desc` says so, as the file is where one
  would try to change it, and says where the drawing comes from (the moon's: two equal circles half a ring radius apart).
- What a redrawing must keep stays in code, with the `Drawing` record. It names each mark it needs, so that a file without one is
  refused, and a redrawing cannot loosen what the figure asks of it. A circle that nothing asks for is refused too: it may be a name misspelt. Names are checked against, not merely read.
- The loader is our own and small, with no library: what it does not know, it must refuse. It reads paths of lines, cubics and circular arcs. Inkscape's layers (groups) and its
  notes in its own namespace are read through. Anything else that draws or moves (transforms, text,
  other shapes, images) is refused by name, not skipped: a drawing half read would print.
- Contours are filled even-odd: editors do not keep their direction.

**The meander was a text grid**, and a good one: readable, and cells cannot be drawn askew. But it can only hold square steps, where the next
band may want curves, as a cloud scroll does. The two things the grid gave for nothing, ends that join and walls of one width, are now checked.

**What SVG costs**: noisy diffs from editors; a drawing's symmetry no longer holds by construction
(nothing here needs it to); the loader.

Measured through a file and back: the flame's outline differs by 0.002 mm^2, all of it. Arcs come
out finer than today's (160 sides to a circle; the rays' had 32), and the flame gains 0.6 mm^3 in 1855.

**The naslakh sign** is a drawing too, by the same test, and belongs in an SVG. Its one parameter in use,
`ring_out`, is a share of the drawing, fixed by choice, and solved for by nothing. Tried: its
outline read back from an SVG gives the same twist, 76, bound by the same rule. It is a follow-up of
its own, since it changes another figure's design, lock and recorded shapes: `ring_out` leaves the
variables, and the ring's two radii become circles in the drawing.

## Redrawing one

Written in `src/ulzy3d/drawings/README.md`, beside the files:

1. Edit the SVG, and move its marks along with the outline. In the meander, keep the two ends alike.
2. `uv run pytest tests/test_drawings.py`: is it still what the figures need?
3. `make solve FIG=soyombo_ball`: the lock is stale. Bridges and distances are worked out again; a rule that fails is named.
4. `make test FIG=soyombo_ball`. Only the recorded volumes and areas, `SHAPES`, may fail: look at the picture, then record the new ones.
5. The flame is the spinner's too: `make test FIG=soyombo_spinner`. Its engraved licks are drawn for this flame. Its tests say
   if they no longer fit, and then they need redrawing, which is code.

So no code changes for the ball; a lock and recorded numbers do, and should.

## How it is applied

Three steps, always in this order:

1. **Place**: `drawing.place(scale, at)`. Now it is an outline in millimetres.
2. **Make**: one general step gives it depth. It takes any outline and knows no drawing by name.
3. **Join**: the part adds it, cuts it, or is it. *The mechanism wins*: a drawing is trimmed to keep out
   of working surfaces, never the other way round.

| Drawing | Make | Join |
|---|---|---|
| flame, moon | `ridge`: rises from its edge at one slope to a ridge | is the part |
| meander | its ground, the tile less the drawing, wrapped round the ball | cut into the domes, so nothing stands out of the ball |
| rays | `slab`, which is there: flat top, its bevel in steps of half a layer | added to the cap, trimmed clear of the halo and the ball |

Steps other figures have: `engrave`, `wrap_relief` (raised on a curved face), and
`ball.project` with `carry` (right through a ball). On a curved face there are two ways, and they
differ: *wrap* keeps the drawing's sizes along the face (meander), *project* keeps how it looks from
one side (the naslakh sign). Flame, moon and rays lie flat and need neither.

Checks: `drawing.check()` holds each to what it must keep; the design's rules hold what was made
(meander lines, rays clear flame and moon); the joint's own check runs on the parts with their
drawings on, so one that blocks a mechanism fails there.

Measured: the flame ridged is as today. The moon ridged, for today's two cones, differs by
0.49 mm^3 of 2564. The rays through `slab`, arcs at 160 sides, add 5.1 mm^3 to the cap, which stays one piece. A step of
their own with a smooth bevel would come within 0.07 of today's, but a bevel of 0.4 mm prints as two layers either way, and it would
ask every ray to be convex.

**Redrawn, tried**: flame and moon 1.08 times as wide, so that the moon is no longer two circles, and the flame a fifth of the
ring away, not a sixth. Both ridge, the body is one piece, the cap clears by 1.56 mm as it turns, the cord's wall is 2.13 mm, and it hangs
0.84 deg off (today 0.79). That was on the constraints' code before its rules; the test asks the rules too.

**The meander as an outline, tried** on the ball's design as built: the dome is today's to 3e-7, in volume and area. The wall measure refuses it from
1.28 mm on, as the cells' formula did (1.278), and refuses 8 repeats, as now. A band of another kind, a curved line as thick as the
meander's, waving by 0.07 of its length, passes every rule of the design, print and joint included.

## What others do

- **BOSL2** (OpenSCAD) textures: a tile in the unit square, height 0 to 1; size, count, depth and
  inset given where it is used. The same cut as here between drawing and use.
- **UFO fonts**: one file per glyph, outline and anchors, with the scale kept once for the font.
  Hence the marks, and the one `ring`.
- **cq_warehouse** (CadQuery): `projectToShape` and `embossToShape` are two operations, the second
  "maintaining original face dimensions where possible": project and wrap, above.
- **PrusaSlicer**: SVG kept as the source, still editable after placing; size and depth are set on
  the object, and it is joined, cut, or used as a modifier.
- **build123d**: `import_svg` gives faces labelled by their SVG id. It also has an importer that
  turns an SVG into code, the way drawing to code could go here.

None of those read state what a redrawing must keep; that is ours, as here a joint and a hanging hole
depend on the drawing.

## Files

| File | Holds |
|---|---|
| `src/ulzy3d/drawings/__init__.py` | `Drawing`: outline, marks, what it must keep, `place`, `on_ring`, `gap`, `check`; `svg_drawing` |
| `src/ulzy3d/relief.py` | + `ridge`, `along`, `to_edge`, `within`, from the ball's `parts.py` |
| `src/ulzy3d/ornaments.py` | + `MEANDER`; `ORNAMENT1` stays, for the figures not migrated |
| `src/ulzy3d/emblem.py` | + `FLAME`, `MOON`, `RAYS`; `flame_section`, its splines and `SIDE_TIP` go |
| `src/ulzy3d/drawings/` | beside it, the SVG files, all of them, and `README.md`, how to redraw one |
| `figures/soyombo_ball/drawings.py` | `DRAWINGS` filled from the engine's drawings; today's circles, hulls and numbers go |
| `figures/soyombo_ball/parts.py` | flame and moon by `ridge`, rays by `slab`, the band from an outline; its own two ridges and the band's cells go |
| `figures/soyombo_ball/connectors.py` | a distance for each bridge; the moon's ends flat, 1.5 mm past the moon's edge |
| `figures/soyombo_spinner/` | its flame from `FLAME` |
| `figures/soyombo_ball/design.py`, `solved.lock` | one more rule, two distances for one; solved again |

## Safety net

Volume and area of every part, as the constraints work leaves them in `SHAPES`, must hold to 1e-5.

Two exceptions, each re-recorded in a commit of its own: the body when the moon goes over to `ridge`
(about 0.5 mm^3), then body and cap when the drawings are read from SVG (arcs finer, the rays by `slab`: the body by 0.5, the cap by 5 mm^3).
The domes hold: the meander has only straight lines.

The spinner's body, its flame read from the file, must hold its volume to 1e-4, as its arc is finer: checked once, 0.18 mm^3 less of 10556.

That the files hold today's shapes is checked once, when they are drawn, and not kept as a test: such a test would fail on
every redrawing, and need the old splines kept to compare with. Tests that stay ask only what any drawing must keep.

## What changes in the constraints' work

It gets its drawings through one record, `Drawings`: what one figure uses, each sized for its ring. A `Drawing` here is one of them, as
drawn, without a size. That record is where this comes in:

- `DRAWINGS` takes flame, cord, moon, rays and halo from `Drawing`, by `on_ring(ring_r, size, about)`.
- `Drawings.band`, rows of text, becomes the outline of the ground and the band's height, for a tile 1 long. Tiles are joined flat, before they
  are wrapped, so that a ground that runs across from one tile to the next, as a curved one does, leaves no skin between them.
- The rule "meander cells" reckons with the cell's side, and an outline has no cells. It becomes "meander lines": lines and grooves, three repeats long, at the scale
  they have at the band's edge, where it is least, go through `narrow`, which the naslakh ball has. The limit stays `min_xy_wall`.
- Not yet built, as the constraints' own last step is not: `meander_depth_in_cells`, 0.5, becomes `meander_depth_in_bands`, 0.1 of the band's height. The depth is the same to the last digit, 0.6545.
- `Drawings.moon` and `Drawings.rays` give outlines, as the flame's does, not two circles and a solid. A redrawn moon need not be made of
  circles; and the rays' hash, now of a slice in mid bevel, would fall right on one of `slab`'s steps, where the last bits decide
  between 412 and 374 mm^2. The figure makes the rays solid, as it does flame and moon.
- **The distances to the ring come from the drawings**: `Drawings.gaps(ring_r)`, read off `cradle` and `foot`. The variable
  `ring_distance_mm` is read off the moon's two circles and used for the flame as well, so a flame redrawn at another distance would be
  bridged and judged by the moon's. It becomes `moon_distance_mm` and
  `flame_distance_mm`, as either may be redrawn alone; today both are 3.217. `APART` goes, and whatever used the one distance
  (bridges, their widths, the rule "moon stands clear") takes its part's own.
- The other user of the moon's circles was its bridge. It now ends flat, 1.5 mm past the moon's edge, which is at ring plus
  distance whatever the moon's size. Checked: inside the moon either end is swallowed, and the body is the same.
- `Drawings.hashes()` sees every drawing change, so the lock is refused as stale until solved again.
- One rule more: "drawings keep what they must" (`Drawing.check`, each), asked before anything is built, and broken in the tests by
  a flame whose `foot` was left behind. A hole, or a mark left out, also stops whatever is worked out from the drawing, with an error that names the
  drawing and what is wrong: `along` and `spot` raise it.

- The steepest the grooves' walls may be is 45 deg from flat, where it was 46: the outline's mesh is as steep as drawn, the cells' was 0.11 deg off.

All other variables, formulas and rules stay.

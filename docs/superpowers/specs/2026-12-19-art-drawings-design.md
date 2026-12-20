# Art as drawings: design

Status: proposed, not yet approved. **Second**, after `2026-12-19-soyombo-ball-constraints-design.md` is built and its figure
printed. This branch, `worktree-art-drawings`, stands on that one's.

## Intent

Flame, moon and rays are shapes someone drew, but they live as code: splines, circles and hulls mixed with
millimetres and with the mechanism round them. Make each a drawing, in a file, that can be opened, looked at
and redrawn without touching code, and give it depth by one general step.

## Goals

- `Art`: one record for a flat drawing, what it is drawn against, and what a redrawing must keep.
- Flame, moon and rays as SVG files; the meander stays the text grid it is.
- Two general steps that make an outline solid: `ridge` and `raised`.
- `soyombo_ball` uses them, and looks as it does now.

## Non-goals

- New looks, or any change of a size or a joint.
- Where numbers come from, and rules over them: the constraints spec, already built. One rule is added (last section).
- The spinner, gear and twist, which keep `flame_section` and `moon_circles`.
- Projecting the flame. A projection (`ball.project`) is for art on a curved face, as the naslakh sign on its
  ball. Here flame and moon lie flat: they are placed and ridged.
- The naslakh sign as an SVG: a follow-up (below).

## What it is

An art component is a **flat drawing without a size, that can be redrawn without changing any
mechanism**. All three must hold:

1. *Flat*: an outline in the plane. It could be printed on paper.
2. *No millimetres*: the ring it is drawn against is in the drawing, and gives its scale; it never says how big, deep, steep or
   how many. Those belong to the figure that uses it.
3. *Replaceable*: another drawing in its place moves no part and changes no joint. At worst a rule
   fails, and says which.

With the drawing goes its **frame**, what any redrawing must keep: how many outlines and holes, the
tile if it repeats, named **anchors** (places others rely on, such as the flame's cord hole, which a string or key ring goes through).

| Art | Drawn against | Frame | Stored as |
|---|---|---|---|
| `FLAME` | `ring`, 112 units in radius | 1 outline, no holes; anchors `foot` (0, -62), `cord` (3.5, 60) | `flame.svg`, engine |
| `MOON` | `ring`, the same | 1 outline, no holes; anchor `cradle`, its edge under the ring | `moon.svg`, engine |
| `MEANDER` | 1 = a cell | tile 12 x 5, joins itself end to end | text grid, `ulzy3d.ornaments` |
| `RAYS` | `ring`, the same | any number of outlines, each convex, no holes; circle `halo` | `rays.svg`, engine |

**The ring is drawn in each SVG**, as a circle `ring`. It is the only unit: scale is the figure's ring radius over that
circle's radius, place is that circle's centre on the figure's. So no text says "112 = ring radius" for code to
contradict, and what were numbers in code are simply how things are drawn: moon 4/3 of the ring, a sixth
of it away, as the flame is. Checked: placed so, flame, moon and cord hole are today's exactly.

The halo is a trim of the cap, not art, but where it runs is part of the sunburst: its circle is drawn with the rays, and
only its depth is the figure's. The rays are one drawing, the whole sunburst: how many, how long and how
wide is all in it, and the figure has no number for them.

## How it is stored

As asset files: one SVG per drawing. Whether a shape was first made by eye or by a rule is how it
came about, not what it is; once unitless, nothing in it is left to compute.

```
src/ulzy3d/drawings/flame.svg, moon.svg, rays.svg
```

**All art is the engine's**, used by one figure or by many: one place to look, one loader's path, one test that every drawing keeps to its
frame. The rays are the Soyombo's, as flame and moon are, and the next figure with a sun may want them. A figure holds no drawing,
only which it uses and how big, deep and where.

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-115 -140 230 448">
  <desc>As in the Mongolian state emblem.</desc>
  <circle id="ring" cx="0" cy="192.6667" r="112"/>
  <path id="outline" d="M-62,0 C..."/>
  <circle id="cord" cx="3.5" cy="-60" r="1"/>
</svg>
```

- `id="outline"` is the drawing; every other `id` is a circle: an anchor at its centre, and a radius
  where one is asked for (`ring`, `halo`). `desc` holds where the drawing comes from (the moon's: two equal circles half a ring
  radius apart).
- The frame stays in code, with the `Art` record: it is what the figure asks of the drawing, so a
  redrawing must not be able to loosen it.
- The loader reads paths of lines, cubics and circular arcs. Inkscape's layers (groups) and its
  notes in its own namespace are read through. Anything else that draws or moves (transforms, text,
  other shapes, images) is refused by name, not skipped: a drawing half read would print.
- Contours are filled even-odd: editors do not keep their direction.

**The meander stays a text grid.** It is an asset already: data, no logic, and readable in a diff.
The bracelets read the same grid cell by cell, which an SVG would not give them.

**What SVG costs**: noisy diffs from editors; a drawing's symmetry no longer holds by construction
(nothing here needs it to); the loader.

Measured through a file and back: the flame's outline differs by 0.002 mm^2, all of it. Arcs come
out finer than today's (160 sides to a circle; the rays' had 32), so the rays gain 3 mm^3 in
903, and the flame 0.6 in 1855.

**The naslakh sign** is art too, by the same test, and belongs in an SVG. Its one parameter in use,
`ring_out`, is a share of the drawing, fixed by choice, and solved for by nothing. Tried: its
outline read back from an SVG gives the same twist, 76, bound by the same rule. It is a follow-up of
its own, since it changes another figure's design, lock and recorded shapes: `ring_out` leaves the
variables, and the ring's two radii become circles in the drawing.

## How it is applied

Three steps, always in this order:

1. **Place**: `art.place(scale, at, turn, round_r)`. Now it is an outline in millimetres.
2. **Make**: one general step gives it depth. It takes any outline and knows no art by name.
3. **Join**: the part adds it, cuts it, or is it. *The mechanism wins*: art is trimmed to keep out
   of working surfaces, never the other way round.

| Art | Make | Join |
|---|---|---|
| flame, moon | `ridge`: rises from its edge at one slope to a ridge | is the part |
| rays | `raised`: flat top, bevelled edge | added to the cap, trimmed clear of the halo and the ball |
| meander | `band_ground`: wrapped round the ball | its ground is cut into the domes, so nothing stands out of the ball |

Steps other figures have: `slab`, `engrave`, `wrap_relief` (raised on a curved face), and
`ball.project` with `carry` (right through a ball). On a curved face there are two ways, and they
differ: *wrap* keeps the drawing's sizes along the face (meander), *project* keeps how it looks from
one side (the naslakh sign). Flame, moon and rays lie flat and need neither.

Checks: `art.check()` holds each drawing to its frame; the design's rules hold what was made
(meander cells, rays clear flame and moon); the joint's own check runs on the parts with their
art on, so art that blocks a mechanism fails there.

Measured: the flame ridged is as today. The moon ridged, for today's two cones, differs by
0.49 mm^3 of 2564. The rays through `raised`, for today's hulls of the same drops, by 0.07 of 903; through
the existing `slab`, stepped and of any outline, by 6.3, so `raised` is worth having. The meander's
ground, as its tile less its ink, is exactly today's.

## What others do

- **BOSL2** (OpenSCAD) textures: a tile in the unit square, height 0 to 1; size, count, depth and
  inset given where it is used. The same cut as here between drawing and use.
- **UFO fonts**: one file per glyph, outline and anchors, with the scale kept once for the font.
  Hence `anchors`, and the one `ring`.
- **cq_warehouse** (CadQuery): `projectToShape` and `embossToShape` are two operations, the second
  "maintaining original face dimensions where possible": project and wrap, above.
- **PrusaSlicer**: SVG kept as the source, still editable after placing; size and depth are set on
  the object, and it is joined, cut, or used as a modifier.
- **build123d**: `import_svg` gives faces labelled by their SVG id. It also has an importer that
  turns an SVG into code, the way drawing to code could go here.

None of those read have anything like the frame; it is ours, as here a joint and a hanging hole
depend on the drawing.

## Approaches

- **A. Leave the art in code, only gather it in one module.** Least work; a drawing still cannot be opened or redrawn
  without Python.
- **B. SVG files, read by a small loader of our own (recommended).** Costs the loader, and noisy diffs.
- **C. SVG files, read by a library** (`svgpathtools`, `svgelements`). Reads more than is wanted, transforms and
  text too, where refusing them by name is the point; and is one more dependency.

## Files

| File | Holds |
|---|---|
| `src/ulzy3d/art.py` | `Art`: drawing, frame, anchors, `place`, `on_ring`, `check`; `svg_art`, `grid_art` |
| `src/ulzy3d/relief.py` | + `ridge`, `raised`, `edge_points`, `to_edge` |
| `src/ulzy3d/emblem.py`, `ornaments.py` | + `FLAME`, `MOON`, `RAYS`; `MEANDER` |
| `src/ulzy3d/drawings/` | the SVG files, all of them |
| `figures/soyombo_ball/drawings.py` | `ART`, the engine's drawings this figure uses, and `DRAWINGS` filled from them; today's splines, circles and hulls go |
| `figures/soyombo_ball/parts.py` | flame and moon by `ridge`, rays by `raised`; its own two ridges go |
| `figures/soyombo_ball/connectors.py` | the moon's bridge ends flat, 1.5 mm past the moon's `cradle` |
| `figures/soyombo_ball/design.py`, `solved.lock` | one more rule; solved again |

## Safety net

Volume and area of every part, as the constraints work leaves them in `SHAPES`, must hold to 1e-5.

Two exceptions, each re-recorded in a commit of its own: the body when the moon goes over to `ridge`
(about 0.5 mm^3), then body and cap when the art is read from SVG, its arcs finer (the cap by about 3 mm^3).

## What changes in the constraints' work

It gets its drawings through one record, `Drawings`, and that is where this comes in:

- `DRAWINGS` takes flame, cord, rays, halo and meander from `Art`, by `on_ring(ring_r, size, about)`.
- `Drawings.moon` gives an outline, as the flame's does, not two circles: a redrawn moon need not be made of circles. The one other
  user of those circles, the moon's bridge, now ends flat, 1.5 mm past `cradle`. Checked: inside the
  moon either end is swallowed, and the body is the same.
- `Drawings.hashes()` sees every drawing change, so the lock is refused as stale until solved again.
- One rule more: "art fits its frame" (`Art.check`, each), broken in the tests by a flame with a hole.

Variables, formulas and all other rules stay. If the test print changed a size, that is already in.

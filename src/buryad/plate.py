"""Lay models out on a Bambu Lab P2S plate and write a 3MF for Bambu Studio.

Each model (e.g. one bracelet) becomes ONE 3MF object, so its print-in-place
parts (hinges, clasp) keep their relative positions and clearances. Models are
placed side by side along y, GAP apart, and the group is centred on the plate
with its bottom at z = 0; the whole group is turned 90 deg (or 45 deg) if that
is what it takes to fit.
"""
from pathlib import Path

from build123d import Compound, Mesher, Pos, Rot, Unit

# Bambu Lab P2S build volume, mm
BED_X = 256.0
BED_Y = 256.0
BED_Z = 256.0
MARGIN = 5.0  # mm, keep clear of the plate edge
GAP = 10.0    # mm, between neighbouring models


def size(shape):
    bb = shape.bounding_box()
    return bb.size.X, bb.size.Y, bb.size.Z


def side_by_side(shapes, gap=GAP):
    """Stack shapes along +y, gap apart, left edges aligned at x = 0, bottoms at z = 0."""
    out, y = [], 0.0
    for s in shapes:
        bb = s.bounding_box()
        out.append(Pos(-bb.min.X, y - bb.min.Y, -bb.min.Z) * s)
        y += bb.size.Y + gap
    return out


def place_on_bed(shapes):
    """Rotate the group (if needed) to fit, then centre it on the plate at z = 0."""
    for angle in (0, 90, 45):
        group = [Rot(0, 0, angle) * s if angle else s for s in shapes]
        sx, sy, sz = size(Compound(group))
        if sx <= BED_X - 2 * MARGIN and sy <= BED_Y - 2 * MARGIN:
            break
    else:
        raise ValueError(f"models do not fit the {BED_X:.0f} x {BED_Y:.0f} mm P2S plate")
    if sz > BED_Z:
        raise ValueError(f"models are {sz:.1f} mm tall, P2S max is {BED_Z:.0f} mm")
    bb = Compound(group).bounding_box()
    c = bb.center()
    move = Pos(BED_X / 2 - c.X, BED_Y / 2 - c.Y, -bb.min.Z)
    return [move * s for s in group]


def export_3mf(models, path, gap=GAP):
    """Write {name: pieces} as one bed-placed object per name to a 3MF at path.

    Returns {name: placed compound}.
    """
    names = list(models)
    placed = place_on_bed(side_by_side([Compound(list(models[n])) for n in names], gap))
    mesher = Mesher(unit=Unit.MM)
    for name, shape in zip(names, placed):
        shape.label = name  # a labelled compound is written as one 3MF object
        mesher.add_shape(shape, linear_deflection=0.01, angular_deflection=0.1,
                         part_number=name)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mesher.write(str(path))
    return dict(zip(names, placed))

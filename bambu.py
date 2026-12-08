"""Export a model as a 3MF ready to open in Bambu Studio for a Bambu Lab P2S.

The model's pieces are merged into ONE 3MF object, so print-in-place parts
(hinges, clasp) keep their relative positions and clearances when the slicer
arranges the plate. The object is laid on z = 0 and centred on the P2S plate;
it is rotated 90 deg (or 45 deg) if that is what it takes to fit.

Usage: uv run python bambu.py MODULE [--out PATH]
       MODULE is a model script exposing build() -> list of pieces,
       e.g. `bambu.py bracelet1` -> build/bracelet1_p2s.3mf
"""
import argparse
import importlib
from pathlib import Path

from build123d import Compound, Mesher, Pos, Rot, Unit

# Bambu Lab P2S build volume, mm
BED_X = 256.0
BED_Y = 256.0
BED_Z = 256.0
MARGIN = 5.0  # mm, keep clear of the plate edge


def _size(shape):
    bb = shape.bounding_box()
    return bb.size.X, bb.size.Y, bb.size.Z


def place_on_bed(shape):
    """Rotate (if needed) to fit, then centre on the plate with the bottom at z = 0."""
    for angle in (0, 90, 45):
        candidate = Rot(0, 0, angle) * shape if angle else shape
        size = _size(candidate)
        if size[0] <= BED_X - 2 * MARGIN and size[1] <= BED_Y - 2 * MARGIN:
            break
    else:
        raise ValueError(f"model does not fit the {BED_X:.0f} x {BED_Y:.0f} mm P2S plate")
    if size[2] > BED_Z:
        raise ValueError(f"model is {size[2]:.1f} mm tall, P2S max is {BED_Z:.0f} mm")
    bb = candidate.bounding_box()
    centre = bb.center()
    return Pos(BED_X / 2 - centre.X, BED_Y / 2 - centre.Y, -bb.min.Z) * candidate


def export_p2s(pieces, path, name):
    """Write pieces as a single, bed-placed object to a 3MF file at path."""
    placed = place_on_bed(Compound(list(pieces)))
    placed.label = name  # a labelled compound is written as one 3MF object
    mesher = Mesher(unit=Unit.MM)
    mesher.add_shape(placed, linear_deflection=0.01, angular_deflection=0.1,
                     part_number=name)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mesher.write(str(path))
    return placed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("module", help="model script exposing build(), e.g. bracelet1")
    ap.add_argument("--out", help="output .3mf (default: build/MODULE_p2s.3mf)")
    args = ap.parse_args(argv)

    model = importlib.import_module(args.module)
    out = Path(args.out or f"build/{args.module}_p2s.3mf")
    placed = export_p2s(model.build(), out, args.module)
    x, y, z = _size(placed)
    print(f"{out}: {x:.1f} x {y:.1f} x {z:.1f} mm, centred on P2S plate")


if __name__ == "__main__":
    main()

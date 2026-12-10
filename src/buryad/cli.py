"""buryad command line.

  buryad list                           every piece (bracelets and fidgets) and its size
  buryad plate [NAME...] [--out PATH]   one P2S-ready 3MF, pieces side by side
                                        (default out: build/bracelets_p2s.3mf)
  buryad export [NAME...] [--dir DIR]   an STL per piece, and a STEP where the piece has
                                        exact CAD geometry (default dir: build/)
  buryad show [NAME...]                 OCP CAD Viewer, pieces side by side

NAME is any piece from `buryad list`; with none given, all bracelets.
"""
import argparse
from pathlib import Path

from . import BRACELETS, catalogue


def _pieces(names):
    """The pieces named, in that order; all bracelets if none is."""
    known = catalogue()
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"unknown piece(s): {', '.join(unknown)}; "
                         f"choose from {', '.join(known)}")
    return [known[n] for n in (names or BRACELETS)]


def cmd_list(args):
    for piece in catalogue().values():
        print(piece.summary())


def cmd_plate(args):
    from .plate import export_3mf, size

    placed = export_3mf({p.name: p.parts() for p in _pieces(args.names)}, args.out)
    for name, model in placed.items():
        x, y, z = size(model)
        print(f"{name}: {x:.1f} x {y:.1f} x {z:.1f} mm, {len(model)} part(s)")
    print(f"{args.out}: {len(placed)} object(s), centred on P2S plate")


def cmd_export(args):
    from .plate import write_stl

    for piece in _pieces(args.names):
        stem = Path(args.dir) / piece.name
        write_stl(piece.parts(), f"{stem}.stl")
        export_step = getattr(piece, "export_step", None)  # optional, see piece.Piece
        if export_step:
            export_step(f"{stem}.step")
            print(f"{stem}.stl, {stem}.step -- {piece.summary()}")
        else:
            print(f"{stem}.stl (STEP skipped: mesh-only piece) -- {piece.summary()}")


def cmd_show(args):
    from build123d import Pos
    from ocp_vscode import show

    from .plate import GAP

    shapes, names, colors, end = [], [], [], None
    for piece in _pieces(args.names):  # side by side along +y, as on the plate
        view = piece.view()
        boxes = [s.bounding_box() for s, _ in view]
        lo, hi = min(b.min.Y for b in boxes), max(b.max.Y for b in boxes)
        dy = 0.0 if end is None else end + GAP - lo  # the first stays where it is built
        end = hi + dy
        shapes += [Pos(0, dy, 0) * s for s, _ in view]
        names += [f"{piece.name}/{n}" for n in piece.part_names()]
        colors += [c for _, c in view]
        print(piece.summary())
    show(*shapes, names=names, colors=colors)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="buryad", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    names = dict(nargs="*", metavar="NAME",
                 help="pieces from `buryad list` (default: all bracelets)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="every piece and its size").set_defaults(func=cmd_list)

    p = sub.add_parser("plate", help="P2S-ready 3MF with pieces side by side")
    p.add_argument("names", **names)
    p.add_argument("--out", default="build/bracelets_p2s.3mf", help="output .3mf")
    p.set_defaults(func=cmd_plate)

    p = sub.add_parser("export", help="STL per piece, plus STEP where it has one")
    p.add_argument("names", **names)
    p.add_argument("--dir", default="build", help="output directory")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("show", help="open pieces in OCP CAD Viewer, side by side")
    p.add_argument("names", **names)
    p.set_defaults(func=cmd_show)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

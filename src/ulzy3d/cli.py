"""ulzy3d command line.

  ulzy3d list                           every figure and its size
  ulzy3d plate NAME... [--out PATH]     one P2S-ready 3MF, the figures side by side
                                        (default out: build/NAME/NAME.3mf, or
                                        build/A+B/A+B.3mf for several)
  ulzy3d export NAME... [--dir DIR]     an STL per figure, and a STEP where the figure has
                                        exact CAD geometry (default dir: build/NAME/)
  ulzy3d render NAME... [--dir DIR]     a picture of each figure, NAME.png (same default dir)

NAME is a folder in figures/. Only the figures named are loaded.
"""
import argparse
from pathlib import Path

from . import figures


def _pieces(names):
    """The figures named, in that order."""
    unknown = [n for n in names if n not in figures.names()]
    if unknown:
        raise SystemExit(f"unknown figure(s): {', '.join(unknown)}; "
                         f"choose from {', '.join(figures.names())}")
    return [figures.load(n) for n in names]


def cmd_list(args):
    for name in figures.names():
        print(figures.load(name).summary())
    for name in figures.sketches():
        print(f"{name}: sketch only")


def cmd_plate(args):
    from .plate import export_3mf, size

    pieces = _pieces(args.names)
    stem = "+".join(args.names)
    out = args.out or Path("build") / stem / f"{stem}.3mf"
    loose = {p.name: p.part_names() for p in pieces if getattr(p, "loose", False)}
    placed = export_3mf({p.name: p.parts() for p in pieces}, out, loose=loose)
    for name, model in placed.items():
        x, y, z = size(model)
        print(f"{name}: {x:.1f} x {y:.1f} x {z:.1f} mm, {len(model)} part(s)")
    objects = sum(len(loose.get(name, [name])) for name in placed)
    print(f"{out}: {objects} object(s), centred on P2S plate")


def cmd_export(args):
    from .plate import write_stl

    for piece in _pieces(args.names):
        stem = Path(args.dir or Path("build") / piece.name) / piece.name
        write_stl(piece.parts(), f"{stem}.stl")
        export_step = getattr(piece, "export_step", None)  # optional, see piece.Piece
        if export_step:
            export_step(f"{stem}.step")
            print(f"{stem}.stl, {stem}.step -- {piece.summary()}")
        else:
            print(f"{stem}.stl (STEP skipped: mesh-only piece) -- {piece.summary()}")


def cmd_render(args):
    from .render import write_png

    for piece in _pieces(args.names):
        out = Path(args.dir or Path("build") / piece.name) / f"{piece.name}.png"
        write_png(getattr(piece, "assembled_parts", piece.parts)(), out)     # see piece.Piece
        print(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ulzy3d", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    names = dict(nargs="+", metavar="NAME", help="figures from `ulzy3d list`")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="every figure and its size").set_defaults(func=cmd_list)

    p = sub.add_parser("plate", help="P2S-ready 3MF with the figures side by side")
    p.add_argument("names", **names)
    p.add_argument("--out", help="output .3mf (default: build/NAME/NAME.3mf)")
    p.set_defaults(func=cmd_plate)

    p = sub.add_parser("export", help="STL per figure, plus STEP where it has one")
    p.add_argument("names", **names)
    p.add_argument("--dir", help="output directory (default: build/NAME/)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("render", help="PNG picture per figure")
    p.add_argument("names", **names)
    p.add_argument("--dir", help="output directory (default: build/NAME/)")
    p.set_defaults(func=cmd_render)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

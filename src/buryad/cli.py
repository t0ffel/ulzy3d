"""buryad command line.

  buryad list                           bracelets and their sizes
  buryad plate [NAME...] [--out PATH]   one P2S-ready 3MF, bracelets side by side
                                        (default: all, build/bracelets_p2s.3mf)
  buryad export [NAME...] [--dir DIR]   STL + STEP per bracelet (default: all, build/)
  buryad soyombo [--out PATH]           Soyombo twist fidget, one P2S-ready 3MF
                                        (default: build/soyombo.3mf)
  buryad show [NAME...]                 OCP CAD Viewer, side by side (default: all
                                        bracelets; `soyombo` shows the fidget)
"""
import argparse
from pathlib import Path

from .bracelets import BRACELETS


def _chains(names):
    unknown = [n for n in names if n not in BRACELETS]
    if unknown:
        raise SystemExit(f"unknown bracelet(s): {', '.join(unknown)}; "
                         f"choose from {', '.join(BRACELETS)}")
    return [BRACELETS[n] for n in (names or BRACELETS)]


def cmd_list(args):
    for chain in BRACELETS.values():
        print(chain.summary())


def cmd_plate(args):
    from .plate import export_3mf, size

    placed = export_3mf({c.name: c.build() for c in _chains(args.names)}, args.out)
    for name, shape in placed.items():
        x, y, z = size(shape)
        print(f"{name}: {x:.1f} x {y:.1f} x {z:.1f} mm")
    print(f"{args.out}: {len(placed)} object(s), centred on P2S plate")


def cmd_soyombo(args):
    import numpy as np

    from .soyombo import wedges, write_3mf

    parts = wedges()
    write_3mf(parts, args.out)
    bb = np.array([np.ravel(m.bounding_box()) for m in parts])
    x, y, z = bb[:, 3:].max(0) - bb[:, :3].min(0)
    print(f"soyombo: {x:.1f} x {y:.1f} x {z:.1f} mm")
    print(f"{args.out}: {len(parts)} wedges, centred on P2S plate")


def cmd_export(args):
    from build123d import Compound, export_step, export_stl

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for chain in _chains(args.names):
        shape = Compound(children=chain.build())
        stem = out_dir / chain.name
        export_stl(shape, f"{stem}.stl", tolerance=0.01, angular_tolerance=0.1)
        export_step(shape, f"{stem}.step")
        print(f"{stem}.stl, {stem}.step -- {chain.summary()}")


def cmd_show(args):
    from build123d import Pos
    from ocp_vscode import show

    from .plate import GAP

    shapes, names, colors, y = [], [], [], 0.0
    wanted = list(args.names)
    if "soyombo" in wanted:  # the fidget first, centred on the origin
        from .soyombo import profile, to_face, wedges

        wanted.remove("soyombo")
        for k, w in enumerate(wedges()):
            shapes.append(to_face(w))
            names.append(f"soyombo/wedge{k}")
            colors.append(("goldenrod", "darkgoldenrod")[k % 2])
        y = profile()[:, 0].max() + GAP  # bracelets, if named, go beside it along +y
        print(f"soyombo: {len(shapes)} wedges")
        chains = _chains(wanted) if wanted else []
    else:
        chains = _chains(wanted)
    for chain in chains:  # side by side along +y, as on the plate
        shapes += [Pos(0, y, 0) * p for p in chain.build()]
        names += [f"{chain.name}/{n}" for n in chain.piece_names()]
        colors += (["sienna"] + [("goldenrod", "darkgoldenrod")[i % 2]
                                 for i in range(chain.LINKS)] + ["sienna"])  # clasp: sienna
        y += chain.W + GAP
        print(chain.summary())
    show(*shapes, names=names, colors=colors)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="buryad", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="bracelets and their sizes").set_defaults(func=cmd_list)

    p = sub.add_parser("plate", help="P2S-ready 3MF with bracelets side by side")
    p.add_argument("names", nargs="*", help="bracelets (default: all)")
    p.add_argument("--out", default="build/bracelets_p2s.3mf", help="output .3mf")
    p.set_defaults(func=cmd_plate)

    p = sub.add_parser("soyombo", help="Soyombo twist fidget as a P2S-ready 3MF")
    p.add_argument("--out", default="build/soyombo.3mf", help="output .3mf")
    p.set_defaults(func=cmd_soyombo)

    p = sub.add_parser("export", help="STL + STEP per bracelet")
    p.add_argument("names", nargs="*", help="bracelets (default: all)")
    p.add_argument("--dir", default="build", help="output directory")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("show", help="open bracelets in OCP CAD Viewer, side by side")
    p.add_argument("names", nargs="*", help="bracelets (default: all)")
    p.set_defaults(func=cmd_show)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

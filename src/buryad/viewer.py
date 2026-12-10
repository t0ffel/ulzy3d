"""Pieces in the OCP CAD Viewer. The viewer and build123d load only when used."""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manifold3d import Manifold

    from .piece import Piece


def to_face(m: Manifold):
    """m as a build123d Face backed only by its triangle mesh (no surface), like an
    imported STL: cheap to build, and enough for the OCP CAD Viewer."""
    from build123d import Face
    from OCP.BRep import BRep_Builder
    from OCP.gp import gp_Pnt
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopoDS import TopoDS_Face

    mesh = m.to_mesh()
    verts, tris = mesh.vert_properties[:, :3], mesh.tri_verts
    tri = Poly_Triangulation(len(verts), len(tris), False)
    for i, (x, y, z) in enumerate(verts.tolist(), 1):
        tri.SetNode(i, gp_Pnt(x, y, z))
    for j, (a, b, c) in enumerate(tris.tolist(), 1):
        tri.SetTriangle(j, Poly_Triangle(a + 1, b + 1, c + 1))
    face = TopoDS_Face()
    BRep_Builder().MakeFace(face, tri)
    return Face(face)


def show(pieces: Iterable[Piece]) -> None:
    """Send the pieces to the viewer, side by side along +y as on the plate."""
    import ocp_vscode
    from build123d import Pos

    from .plate import GAP

    shapes, names, colors, end = [], [], [], None
    for piece in pieces:
        view = piece.view()
        boxes = [s.bounding_box() for s, _ in view]
        lo, hi = min(b.min.Y for b in boxes), max(b.max.Y for b in boxes)
        dy = 0.0 if end is None else end + GAP - lo  # the first stays where it is built
        end = hi + dy
        shapes += [Pos(0, dy, 0) * s for s, _ in view]
        names += [f"{piece.name}/{n}" for n in piece.part_names()]
        colors += [c for _, c in view]
        print(piece.summary())
    ocp_vscode.show(*shapes, names=names, colors=colors)

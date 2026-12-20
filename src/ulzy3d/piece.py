"""What every product offers, whichever CAD kernel builds it.

chain.Chain and fidget.TwistFidget both satisfy `Piece`; neither inherits from it: they
need no base. Figures made of manifold3d solids inherit SolidPiece, or LoosePiece if put
together by hand. Meshes (plate.py's parts) are what every piece hands on, whatever builds them.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from . import plate

if TYPE_CHECKING:
    import numpy as np
    from manifold3d import Manifold

    from .joints import BoundJoint


class Piece(Protocol):
    """A printable product made of parts that print together: in place or, if `loose`,
    side by side.

    part_names() and parts() go through the parts in the same order.

    Optional, for pieces of planes and horizontal cylinders, which bridge and pin:

      overhangs(layer)   -- a list of printcheck.Overhang per part, from printcheck.overhangs,
                            which knows bridges, pins and holes. Without it
                            printcheck.check_piece judges the meshes more bluntly, with
                            printcheck.mesh_overhangs: no flat bridges, no round pins.

    Optional, for pieces printed with the slicer's supports:

      supported_below    -- mm above the bed up to which supports hold the parts. Below it,
                            printcheck.check_piece leaves out overhangs and mid-air starts;
                            above it, everything must still print without.

    Optional, for pieces to be put together by hand:

      loose = True       -- parts() lie apart on the bed. On the plate each is an object of its
                            own, to give it its own colour or move it to another plate.
      assembled_parts()  -- the same parts where they belong once put together, for pictures.
    """
    name: str

    def part_names(self) -> list[str]: ...

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """One closed (vertices, triangles) mesh per part, as plate.py takes them,
        standing as printed: the bed is at z = 0."""

    def joints(self) -> list[BoundJoint]: ...

    def summary(self) -> str:
        """One line, `name: ...`. Cheap: builds no geometry."""


class SolidPiece:
    """A piece made of manifold3d solids: `solids()`, by part name, as printed. Gives the
    meshes in that order. A piece whose names are known without building may override
    `part_names`."""

    def solids(self) -> dict[str, Manifold]:
        raise NotImplementedError

    def part_names(self) -> list[str]:
        return list(self.solids())

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self.solids().values()]


class LoosePiece(SolidPiece):
    """A SolidPiece put together by hand: its parts lie apart on the bed, and `assembled()`,
    by the same names, gives them where they belong."""
    loose = True

    def assembled(self) -> dict[str, Manifold]:
        raise NotImplementedError

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self.assembled().values()]

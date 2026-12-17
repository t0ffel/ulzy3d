"""What every product offers, whichever CAD kernel builds it.

chain.Chain (build123d) and fidget.TwistFidget (manifold3d) both satisfy `Piece`; neither
inherits from it. Meshes (plate.py's parts) are the common ground between the kernels.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

    from .joints import BoundJoint


class Piece(Protocol):
    """A printable product made of parts that print together: in place or, if `loose`,
    side by side.

    part_names() and parts() go through the parts in the same order.

    Optional, for pieces with exact B-rep geometry:

      export_step(path)  -- without it (mesh-only pieces) there is no STEP file.
      overhangs(layer)   -- a list of printcheck.Overhang per part, from printcheck.overhangs,
                            which knows bridges, pins and holes. Without it
                            printcheck.check_piece judges the meshes, more strictly: every
                            face is a slope there, so no flat bridges.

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

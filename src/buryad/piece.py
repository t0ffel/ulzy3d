"""What every product in the catalogue offers, whichever CAD kernel builds it.

chain.Chain (build123d) and soyombo.TwistFidget (manifold3d) both satisfy `Piece`; neither
inherits from it. Meshes (plate.py's parts) are the common ground between the kernels.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    from build123d import Shape

    from .joints import BoundJoint


class Piece(Protocol):
    """A printable product made of parts that print together, in place.

    part_names(), parts() and view() all go through the parts in the same order.

    Optional: a piece with exact B-rep geometry also has `export_step(path)`. Pieces that
    exist only as meshes leave it out, and get no STEP file.
    """
    name: str

    def part_names(self) -> list[str]: ...

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """One closed (vertices, triangles) mesh per part, as plate.py takes them."""

    def view(self) -> list[tuple[Shape, str]]:
        """(shape, colour) per part for the OCP CAD Viewer, placed as in parts()."""

    def joints(self) -> list[BoundJoint]: ...

    def summary(self) -> str:
        """One line, `name: ...`. Cheap: builds no geometry."""

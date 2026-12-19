"""Parts and the figure: each part a body on its side of the seam, with what is added to it and
cut from it; the figure, the parts of one ball, closed and as printed."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from manifold3d import Manifold

from .. import plate

if TYPE_CHECKING:
    from .screw import Screw
    from .seam import Seam
    from .sphere import Sphere, Top

SPACE = 6.0         # mm, between the parts on the plate
OUTSIDE = 1e-6      # mm^3, an addition may reach out of its part's side by no more


@dataclass(frozen=True, eq=False)
class Part:
    """`body`, then each addition, then each cut, in the order they were made. An addition
    stays within `side`: the part's room on its side of the seam, so that it cannot close the
    gap to the other part."""
    name: str
    body: Manifold = field(repr=False)
    side: Manifold = field(repr=False)
    adds: tuple[Manifold, ...] = field(default=(), repr=False)
    cuts: tuple[Manifold, ...] = field(default=(), repr=False)

    def add(self, m: Manifold) -> Part:
        """m added; refused if it reaches outside the part's side."""
        out = (m - self.side).volume()
        if out > OUTSIDE:
            raise ValueError(f"part {self.name!r}: an addition reaches {out:.6g} mm^3 outside "
                             f"its side of the seam")
        return replace(self, adds=self.adds + (m,))

    def cut(self, m: Manifold) -> Part:
        """m cut away (after every addition)."""
        return replace(self, cuts=self.cuts + (m,))

    def solid(self) -> Manifold:
        out = self.body
        for m in self.adds:
            out = out + m
        for m in self.cuts:
            out = out - m
        return out


@dataclass(frozen=True, eq=False)
class BallFigure:
    """A ball of parts that screw together: the steps it was built from, and `make`, which
    returns its parts and its features by name (for constraints to read). The parts are made
    when first asked for: a check of the sections alone needs only the steps. `make` is a closure
    over the steps: build a new figure rather than `replace` its steps. `joints()` assumes parts
    named "ink" and "ground"."""
    name: str
    sphere: Sphere
    top: Top
    screw: Screw
    seam: Seam
    make: Callable[[], tuple[list[Part], dict[str, Any]]] = field(repr=False)
    summary_text: str = ""

    loose = True

    @cached_property
    def _made(self) -> tuple[list[Part], dict[str, Any]]:
        return self.make()

    @property
    def members(self) -> list[Part]:
        return list(self._made[0])

    @property
    def features(self) -> dict[str, Any]:
        return dict(self._made[1])

    @cached_property
    def _assembled(self) -> dict[str, Manifold]:
        return {p.name: p.solid() for p in self.members}

    def assembled(self) -> dict[str, Manifold]:
        """The closed ball about its centre, by part name."""
        return dict(self._assembled)

    def slid(self, dz: float) -> dict[str, Manifold]:
        """Opened: every part but the first slid dz mm up the screw."""
        return {k: m if i == 0 else self.screw.slide(m, dz)
                for i, (k, m) in enumerate(self.assembled().items())}

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        up, across = (0, 0, self.sphere.low), 2 * self.sphere.radius + SPACE
        out = {}
        for i, (k, m) in enumerate(self._assembled.items()):
            m = m.translate(up)
            out[k] = m.translate((i * across, 0, 0)) if i else m
        return out

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed: upright on their feet, side by side. On the foot a
        part is many strips, which join only higher up: a brim holds them on the bed."""
        return dict(self._solids)

    # ------------------------------------------------------------------ Piece

    @property
    def supported_below(self) -> float:
        """mm above the bed up to which the slicer's supports hold the parts: the equator."""
        return self.sphere.supported_below

    def part_names(self) -> list[str]:
        return list(self._solids)

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._assembled.values()]

    def joints(self):
        def resolve():
            a, s = self._assembled, self.seam.sections
            return (a["ink"], a["ground"]), {"sections": [s["ink"], s["ground"]]}
        return [self.seam.lattice.bind(name=f"{self.name}/screw", resolve=resolve)]

    def summary(self) -> str:
        return self.summary_text

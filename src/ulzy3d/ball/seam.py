"""The seam: a projected sign carried down the screw, its sections and its two sides."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ..joints import ScrewLattice
from .figure import Part
from .screw import Screw
from .sphere import Top

STEP = 0.25         # mm, between points of an outline before it is warped
SWEEP_STEPS = 16    # turns the swept hole is joined from
SWEEP_TOL = 0.001   # mm, it is simplified by


@dataclass(frozen=True, eq=False)
class Seam:
    """top's sign carried down `screw`. gap: mm, square to the walls. sweep: mm, the hole swept
    along the screw each way: room for layer steps. wall: mm, narrowest strip or gap; None:
    the print limit."""
    top: Top
    screw: Screw
    gap: float = 0.2
    sweep: float = 0.0
    wall: float | None = None

    @cached_property
    def lattice(self) -> ScrewLattice:
        t = self.top
        R = t.sphere.radius
        return ScrewLattice(rate=self.screw.rate, gap=self.gap,
                            wall_r=float(t.chart.radial(t.edge, t.edge, R)) + 0.5,
                            travel=2 * R + 1.0, wall=self.wall)

    def _unwarp(self, cs: CrossSection) -> CrossSection:
        """The section to extrude for the sign `cs` to be seen on top. A point of it is seen where
        the ball's top is above it, and there the screw has turned by a known angle; turned back
        by as much here, it shows exactly where it was drawn, but near the rim (see `charts`)."""
        t = self.top
        R, edge = t.sphere.radius, t.edge
        out = []
        for p in cs.to_polygons():
            p = np.asarray(p)
            p = np.vstack([a + (b - a) * np.arange(n)[:, None] / n
                           for a, b in zip(p, np.roll(p, -1, axis=0))
                           for n in [max(1, math.ceil(np.linalg.norm(b - a) / STEP))]])
            r = t.chart.radial(np.hypot(p[:, 0], p[:, 1]), edge, R)
            top = t.chart.seen(r, R)
            phi = np.arctan2(p[:, 1], p[:, 0]) - np.radians(self.screw.turned(top))
            out.append(np.column_stack([r * np.cos(phi), r * np.sin(phi)]))
        return CrossSection(out)

    @cached_property
    def sections(self) -> dict[str, CrossSection]:
        """The 2D sections the extrusion starts from, below the ball: every horizontal section of
        either side is its own turned, and cut by the ball's outline."""
        t = self.top
        R = t.sphere.radius
        ink = self._unwarp(t.sign.scale((t.scale, t.scale)))
        hole = ink.offset(self.lattice.xy_gap, JoinType.Miter)
        if self.sweep > 0:
            hole = self._swept(hole)
        return {"ink": ink, "hole": hole,
                "ground": CrossSection.circle(R, t.sphere.segments) - hole}

    def _swept(self, cs: CrossSection) -> CrossSection:
        """cs swept `sweep` mm along the screw each way: turned by up to rate * sweep either way.

        Printed in layers, a wall that slants steps out from its slope by up to half a layer's
        height times its slant, and once the screw turns, the two parts' steps are out of line
        and rub. A wall slants as far as it faces round the axis and stands out from it: the
        sides of strips near the rim most, round seams not at all. Turning the hole widens the
        gap by just that, r * rate * sweep where a wall faces round, nothing on a round seam.

        The turned copies leave corners microns apart, which an STL's float32 would merge into
        an open mesh: the outline is simplified by SWEEP_TOL. That moves it by more than SWEEP_TOL
        at sharp corners, inward too: on the naslakh ball up to 7 um at sweep 0.05, 3 um at 0.1,
        well inside the 0.01 mm the joint's gap checks allow."""
        a = self.screw.rate * self.sweep
        return CrossSection.batch_boolean(
            [cs.rotate(t) for t in np.linspace(-a, a, SWEEP_STEPS + 1)], OpType.Add
        ).simplify(SWEEP_TOL)

    def extruded(self, name: str) -> Manifold:
        """Section `name` ("ink", "hole", "ground") down the whole screw. Extruded once."""
        if name not in self._extrusions:
            self._extrusions[name] = self.screw.extrude(self.sections[name])
        return self._extrusions[name]

    @cached_property
    def _extrusions(self) -> dict[str, Manifold]:
        return {}

    def part(self, name: str) -> Part:
        """The ball on one side of the seam: "ink", inside it; "ground", outside it less the
        gap. Each may grow only within its own extrusion."""
        if name == "ink":
            return Part(name, self.top.sphere.solid() ^ self.extruded("ink"), self.extruded("ink"))
        if name == "ground":
            return Part(name, self.top.sphere.solid() - self.extruded("hole"),
                        self.extruded("ground"))
        raise ValueError(f"a seam has parts 'ink' and 'ground', not {name!r}")


def carry(top: Top, screw: Screw, gap: float = 0.2, sweep: float = 0.0,
          wall: float | None = None) -> Seam:
    """top's sign carried down `screw`, `gap` clear of the rest."""
    return Seam(top, screw, gap, sweep, wall)

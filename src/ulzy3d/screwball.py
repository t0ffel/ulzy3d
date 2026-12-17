"""ScrewBall: a ball of two parts, an ornament's strokes and its ground, that screw together.

The strokes, drawn in a disc of radius 1, are extruded right through the ball with a constant
twist (`ScrewLattice`). The ink part is the ball inside that extrusion; the ground part is the
ball outside it, less a clearance. Seen from straight above, the two colours draw the ornament
exactly; from below, it is swirled by the twist (with no twist, exact from both ends).

What makes the top view exact: a point of the ornament at radius r is seen where the ball's top
is above it, at height sqrt(R^2 - r^2). The extrusion has turned by a known angle there, so the
section it is extruded from has that point turned back by as much. The section is warped; what
shows on top is not.

The strokes fill a disc a little smaller than the ball. Outside it is ground: a hoop round the
ball's middle that holds the ground together, which the strokes cut into pockets otherwise. Both
sides must each be one piece; the ornament has to be drawn so.

Printed upright on a small flat at the bottom pole, apart. Below the equator the ball's own
underside overhangs, so the slicer's supports hold it there (`supported_below`); above it, and
inside the lattices everywhere, it prints without.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from . import plate
from .joints import ScrewLattice
from .joints.lattice import slide

SPACE = 6.0         # mm, between the parts on the plate
STEP = 0.25         # mm, between points of an outline before it is warped
REACH = 1.0         # mm, the extrusion runs on past the ball at both ends


@dataclass(frozen=True, eq=False)
class ScrewBall:
    """name: the figure's. ink: the ornament's strokes in a disc of radius 1, one piece, its
    ground in that disc one piece with the hoop round it."""
    name: str
    ink: CrossSection = field(repr=False)
    radius: float = 20.0        # mm
    twist: float = 90.0         # deg over the ball's height
    gap: float = 0.2            # mm, square to the walls
    inset: float = 0.92         # of the radius: the strokes' disc; outside it, the hoop
    foot_r: float = 8.0         # mm, the flat it stands on
    steep: float = 1.0          # the steepest the top may fall, per mm out, where it is undone
    divisions: int = 120        # sections in the twisted extrusion
    segments: int = 192         # round the ball

    loose = True

    # ------------------------------------------------------------------ the screw

    @property
    def rate(self) -> float:
        """Twist, deg per mm."""
        return self.twist / (2 * self.radius)

    @property
    def low(self) -> float:
        """Height of the foot below the centre."""
        return math.sqrt(self.radius ** 2 - self.foot_r ** 2)

    @property
    def lattice(self) -> ScrewLattice:
        return ScrewLattice(rate=self.rate, gap=self.gap, wall_r=self.inset * self.radius + 0.5,
                            travel=2 * self.radius + 1.0)

    def turned(self, z):
        """deg the extrusion has turned at height z (it starts REACH below the ball)."""
        return self.rate * (np.asarray(z) + self.radius + REACH)

    def seen(self, r):
        """Height whose twist each radius is turned back by: the ball's top, sqrt(R^2 - r^2),
        until it falls `steep` mm per mm; from there on, a straight line as steep. Undoing the
        whole fall near the rim would shear the strips there thin. So the top view is exact
        out to that radius, and a little turned beyond it, where the ball is seen aslant."""
        R, k = self.radius, self.steep
        r = np.asarray(r, float)
        r_k = R * k / math.sqrt(1 + k * k)
        top = np.sqrt(np.clip(R * R - r * r, 0, None))
        return np.where(r <= r_k, top, math.sqrt(R * R - r_k * r_k) - k * (r - r_k))

    def _unwarp(self, cs: CrossSection) -> CrossSection:
        R = self.radius
        out = []
        for p in cs.to_polygons():
            p = np.asarray(p)
            p = np.vstack([a + (b - a) * np.arange(n)[:, None] / n
                           for a, b in zip(p, np.roll(p, -1, axis=0))
                           for n in [max(1, math.ceil(np.linalg.norm(b - a) / STEP))]])
            r = np.hypot(p[:, 0], p[:, 1])
            top = self.seen(r)
            phi = np.arctan2(p[:, 1], p[:, 0]) - np.radians(self.turned(top))
            out.append(np.column_stack([r * np.cos(phi), r * np.sin(phi)]))
        return CrossSection(out)

    @cached_property
    def sections(self) -> dict[str, CrossSection]:
        """The 2D sections the extrusion starts from, below the ball: every horizontal section of
        either part is its own turned, and cut by the ball's outline."""
        R = self.radius
        ink = self._unwarp(self.ink.scale((self.inset * R, self.inset * R)))
        hole = ink.offset(self.lattice.xy_gap, JoinType.Miter)
        return {"ink": ink, "hole": hole,
                "ground": CrossSection.circle(R, self.segments) - hole}

    def _extruded(self, cs: CrossSection) -> Manifold:
        h = 2 * (self.radius + REACH)
        return (cs.extrude(h, n_divisions=self.divisions, twist_degrees=self.rate * h)
                .translate((0, 0, -self.radius - REACH)))

    # ------------------------------------------------------------------ the parts

    @cached_property
    def ball(self) -> Manifold:
        """The whole ball about the origin, its foot cut flat."""
        R = self.radius
        floor = Manifold.cube((3 * R, 3 * R, 2 * R), center=True).translate((0, 0, R - self.low))
        return Manifold.sphere(R, self.segments) ^ floor

    @cached_property
    def _assembled(self) -> dict[str, Manifold]:
        return {"ink": self.ball ^ self._extruded(self.sections["ink"]),
                "ground": self.ball - self._extruded(self.sections["hole"])}

    def assembled(self) -> dict[str, Manifold]:
        """The closed ball about its centre, by part name."""
        return dict(self._assembled)

    def slid(self, dz: float) -> dict[str, Manifold]:
        """Opened: the ground slid dz mm up its screw."""
        a = self.assembled()
        return {"ink": a["ink"], "ground": slide(a["ground"], dz, self.rate)}

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        up = (0, 0, self.low)
        a = self._assembled
        return {"ink": a["ink"].translate(up),
                "ground": a["ground"].translate(up).translate((2 * self.radius + SPACE, 0, 0))}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed: upright on their feet, side by side."""
        return dict(self._solids)

    # ------------------------------------------------------------------ Piece

    @property
    def supported_below(self) -> float:
        """mm above the bed up to which the slicer's supports hold the parts: the equator."""
        return self.low

    def part_names(self) -> list[str]:
        return list(self._solids)

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._assembled.values()]

    def joints(self):
        def resolve():
            a, s = self._assembled, self.sections
            return (a["ink"], a["ground"]), {"sections": [s["ink"], s["ground"]]}
        return [self.lattice.bind(name=f"{self.name}/screw", resolve=resolve)]

    def summary(self) -> str:
        how = f"{self.twist:.0f} deg of twist" if self.twist else "sliding straight"
        return (f"{self.name}: {2 * self.radius:.0f} mm ball of 2 parts, ornament and ground, "
                f"that screw together, {how}; supports under the lower half")

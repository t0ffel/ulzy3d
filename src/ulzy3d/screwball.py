"""ScrewBall: a ball of two parts, an ornament's strokes and its ground, that screw together.

The steps of `ulzy3d.ball` (sphere, chart, screw, seam, features, figure) composed into one class,
for the straight sketch and the engine's tests; the naslakh ball composes them itself.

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

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, Manifold

from .ball import Orthographic, Screw, Seam, Sphere, Top, carry, features, project
from .ball.features import BEVEL_STEPS, DIMPLE_STEP, GROOVE_STEPS, RING_END
from .ball.figure import SPACE, BallFigure
from .ball.screw import REACH
from .ball.seam import STEP, SWEEP_STEPS, SWEEP_TOL
from .joints import ScrewLattice

__all__ = ["ScrewBall", "SPACE", "STEP", "REACH", "RING_END", "GROOVE_STEPS", "BEVEL_STEPS",
           "SWEEP_STEPS", "SWEEP_TOL", "DIMPLE_STEP"]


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
    wall: float | None = None   # mm, narrowest strip or gap; None: the print limit
    groove: float = 0.0         # mm, depth of the V-groove along every seam on the outside
    groove_w: float | None = None   # mm, its half width at the surface; None: as deep (90 deg V)
    rings: tuple[float, ...] = (1.0,)   # radii of the ornament's round seams; 1: the hoop's
    hoop_end: float = RING_END  # mm, the ground outside the outermost seam ends this thick
    band: tuple[str, ...] | None = None  # grid ('.' = ground) of a band round the middle
    band_n: int = 6             # periods round
    band_depth: float = 0.7     # mm, how deep its ground lies
    band_wall: float = 50.0     # deg from flat at least, walls that face down: no overhang
    dimple: float = 0.0         # mm deep, a dish in the ground's top: a thumb pushes the ink out
    dimple_r: float = 7.0       # mm, its radius on the ball
    grip: tuple[float, float] | None = None  # radii (of the strokes' disc) between which to notch
    grip_n: int = 24            # notches round, top and bottom, in the ink
    grip_w: float = 1.0         # mm wide
    grip_d: float = 0.6         # mm deep
    bevel: float = 0.0          # mm, both parts' edges drawn back at the foot, where they meet
    flats: tuple[float, float] | None = None  # radii (of the strokes' disc) of a round band
                                # whose bottom is flat, not the ball's curve
    flat_z: float | None = None  # mm below the centre, that flat; None: where `rings` cut it
    notch: float = 0.0          # mm deep, a groove round the flat band's outside, to pull by
    notch_lip: float = 1.5      # mm, the band left under it
    sweep: float = 0.0          # mm, the hole swept along the screw each way: room for layer steps
    steep: float = 1.0          # the steepest the top may fall, per mm out, where it is undone
    divisions: int = 120        # sections in the twisted extrusion
    segments: int = 192         # round the ball

    loose = True

    # ------------------------------------------------------------------ the steps

    @cached_property
    def _sphere(self) -> Sphere:
        return Sphere(self.radius, self.foot_r, self.segments)

    @cached_property
    def _top(self) -> Top:
        return project(self.ink, Orthographic(self.steep), self._sphere, self.inset * self.radius)

    @cached_property
    def _screw(self) -> Screw:
        return Screw.through(self._sphere, self.twist, self.divisions)

    @cached_property
    def _seam(self) -> Seam:
        return carry(self._top, self._screw, self.gap, self.sweep, self.wall)

    def _r(self, c: float) -> float:
        """mm, radius c of the strokes' disc, multiplied out as ScrewBall always has."""
        return c * self.inset * self.radius

    # ------------------------------------------------------------------ the screw

    @property
    def rate(self) -> float:
        """Twist, deg per mm."""
        return self._screw.rate

    @property
    def low(self) -> float:
        """Height of the foot below the centre."""
        return self._sphere.low

    @property
    def lattice(self) -> ScrewLattice:
        return self._seam.lattice

    def turned(self, z):
        """deg the extrusion has turned at height z (it starts REACH below the ball)."""
        return self._screw.turned(z)

    def seen(self, r):
        """Height whose twist each radius is turned back by (`Chart.seen`)."""
        return self._top.chart.seen(r, self.radius)

    @property
    def sections(self) -> dict[str, CrossSection]:
        """The 2D sections the extrusion starts from, below the ball (`Seam.sections`)."""
        return self._seam.sections

    def _extruded(self, cs: CrossSection) -> Manifold:
        return self._screw.extrude(cs)

    # ------------------------------------------------------------------ the features

    @property
    def ball(self) -> Manifold:
        """The whole ball about the origin, its foot cut flat."""
        return self._sphere.solid()

    @cached_property
    def ring_ends(self) -> Manifold:
        """`features.ring_ends` at each of `rings`; the outermost, the hoop, ends `hoop_end`
        thick, the rest RING_END."""
        return features.ring_ends(self._sphere, self._seam, [
            (self._r(c), self.hoop_end if c == max(self.rings) else RING_END)
            for c in self.rings])

    @cached_property
    def band_cut(self) -> Manifold:
        return features.band_cut(self._sphere, self.band, self.band_n, self.band_depth,
                                 self.band_wall)

    @cached_property
    def seam_groove(self) -> Manifold:
        return features.seam_groove(self._sphere, self._seam, self.groove, self.groove_w)

    @property
    def dimple_rim(self) -> float:
        """Height of the dish's rim, where its upright step meets its floor."""
        return features.dimple_rim(self._sphere, self.dimple_r)

    @cached_property
    def dimple_cut(self) -> Manifold:
        return features.dimple_cut(self._sphere, self.dimple, self.dimple_r)

    @cached_property
    def grip_cut(self) -> Manifold:
        if not self.grip:
            return Manifold()
        r0, r1 = (self._r(c) for c in self.grip)
        return features.grip_cut(self._sphere, self._seam, r0, r1, self._r(self.grip[1]),
                                 self.grip_n, self.grip_w, self.grip_d)

    @property
    def flat_h(self) -> float:
        """Depth of the band's flat below the centre: by default the height `ring_ends` cuts
        the band to above its inner seam, as deep below."""
        if self.flat_z is not None:
            return self.flat_z
        return features.flat_depth(self._sphere, self._seam, self._r(self.flats[0]), RING_END)

    @cached_property
    def flat_band(self) -> dict[str, Manifold]:
        if not self.flats:
            return features.flat_band(self._sphere, self._seam, 0.0, 0.0, 0.0)
        s = self.inset * self.radius
        return features.flat_band(self._sphere, self._seam, self.flats[0] * s,
                                  self.flats[1] * s, self.flat_h, self.notch, self.notch_lip)

    @cached_property
    def bevels(self) -> dict[str, Manifold]:
        return features.bevels(self._sphere, self._seam, self.bevel)

    # ------------------------------------------------------------------ the figure

    @cached_property
    def _figure(self) -> BallFigure:
        """The parts, in today's order: the ink, the ball inside the seam, gains the flat's
        strokes, then loses the shared cut (groove, ring ends, the flat's), the grip, then the
        ink's bevel; the ground, outside it, gains the flat's ground, then loses the shared cut,
        the band, the dimple and its bevel."""
        def make():
            cut = self.seam_groove
            cut = cut + self.ring_ends
            bev, flat = self.bevels, self.flat_band
            cut = cut + flat["cut"]
            ink = (self._seam.part("ink").add(flat["ink"])
                   .cut(cut).cut(self.grip_cut).cut(bev["ink"]))
            ground = (self._seam.part("ground").add(flat["ground"])
                      .cut(cut).cut(self.band_cut).cut(self.dimple_cut).cut(bev["ground"]))
            return [ink, ground], {"ring_ends": self.ring_ends, "band": self.band_cut,
                                   "groove": self.seam_groove, "dimple": self.dimple_cut,
                                   "grip": self.grip_cut, "flat": flat, "bevels": bev}
        return BallFigure(self.name, self._sphere, self._top, self._screw, self._seam, make,
                          self._summary())

    def _summary(self) -> str:
        how = f"{self.twist:.0f} deg of twist" if self.twist else "sliding straight"
        return (f"{self.name}: {2 * self.radius:.0f} mm ball of 2 parts, ornament and ground, "
                f"that screw together, {how}; supports under the lower half")

    def assembled(self) -> dict[str, Manifold]:
        """The closed ball about its centre, by part name."""
        return self._figure.assembled()

    def slid(self, dz: float) -> dict[str, Manifold]:
        """Opened: the ground slid dz mm up its screw."""
        return self._figure.slid(dz)

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed: upright on their feet, side by side."""
        return self._figure.solids()

    # ------------------------------------------------------------------ Piece

    @property
    def supported_below(self) -> float:
        """mm above the bed up to which the slicer's supports hold the parts: the equator."""
        return self._sphere.supported_below

    def part_names(self) -> list[str]:
        return self._figure.part_names()

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return self._figure.parts()

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return self._figure.assembled_parts()

    def joints(self):
        return self._figure.joints()

    def summary(self) -> str:
        return self._summary()

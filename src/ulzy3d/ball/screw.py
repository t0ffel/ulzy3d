"""A screw along the z axis: a constant twist, `rate` deg per mm, from `start` up `height`."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold

from ..joints.lattice import slide
from .sphere import Sphere

REACH = 1.0         # mm, the extrusion runs on past the ball at both ends


@dataclass(frozen=True, eq=False)
class Screw:
    rate: float                 # deg per mm
    start: float                # mm, height it starts at, unturned
    height: float               # mm, its length
    divisions: int = 120        # sections in the twisted extrusion

    @classmethod
    def through(cls, sphere: Sphere, twist: float, divisions: int = 120) -> Screw:
        """`twist` deg over the sphere's height, running on REACH past it at both ends."""
        R = sphere.radius
        return cls(rate=twist / (2 * R), start=-R - REACH, height=2 * (R + REACH),
                   divisions=divisions)

    def turned(self, z):
        """deg it has turned at height z: rate * (z - start). Spelled out as rate * ((z + R) +
        REACH), R = -(start + REACH), the summation order the golden mesh hashes were recorded
        with: the same angles to the bit."""
        return self.rate * (np.asarray(z) - (self.start + REACH) + REACH)

    def extrude(self, cs: CrossSection) -> Manifold:
        h = self.height
        return (cs.extrude(h, n_divisions=self.divisions, twist_degrees=self.rate * h)
                .translate((0, 0, self.start)))

    def slide(self, m: Manifold, dz: float) -> Manifold:
        """m slid dz mm up the screw."""
        return slide(m, dz, self.rate)

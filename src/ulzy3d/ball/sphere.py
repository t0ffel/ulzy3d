"""The sphere a ball is cut from, and a sign projected onto its top."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

from manifold3d import CrossSection, Manifold

from .charts import Chart


@dataclass(frozen=True, eq=False)
class Sphere:
    """A ball of `radius` about the origin, its foot cut flat `foot_r` round."""
    radius: float               # mm
    foot_r: float               # mm, the flat it stands on
    segments: int = 192         # round the ball

    @property
    def low(self) -> float:
        """Height of the foot below the centre."""
        return math.sqrt(self.radius ** 2 - self.foot_r ** 2)

    @cached_property
    def _solid(self) -> Manifold:
        R = self.radius
        floor = Manifold.cube((3 * R, 3 * R, 2 * R), center=True).translate((0, 0, R - self.low))
        return Manifold.sphere(R, self.segments) ^ floor

    def solid(self) -> Manifold:
        """The whole ball about the origin, its foot cut flat."""
        return self._solid

    @property
    def supported_below(self) -> float:
        """mm above the bed up to which the slicer's supports hold it: the equator."""
        return self.low


@dataclass(frozen=True, eq=False)
class Top:
    """A sign, drawn in a disc of radius 1, laid on the sphere's top through `chart`, `scale`
    mm to its edge."""
    sign: CrossSection = field(repr=False)
    chart: Chart
    sphere: Sphere
    scale: float                # mm, the sign's radius 1 on the sign's own plane

    @property
    def edge(self) -> float:
        """mm, the sign's edge: the chart keeps it where it is."""
        return self.scale

    def seam_r(self, c: float) -> float:
        """mm from the axis in the section, a round seam drawn at radius c of the sign."""
        return float(self.chart.radial(c * self.scale, self.edge, self.sphere.radius))


def project(sign: CrossSection, chart: Chart, sphere: Sphere, scale: float) -> Top:
    """The sign on the sphere's top, through `chart`."""
    return Top(sign, chart, sphere, scale)

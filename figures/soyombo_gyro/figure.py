"""The gyroscopic Soyombo put together: one body, and the rings that turn in it."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from manifold3d import Manifold

from ulzy3d.bridges import Bridges
from ulzy3d.joints import GimbalRings
from ulzy3d.piece import SolidPiece


@dataclass(frozen=True)
class Attached:
    """What is built onto the hoop, where it stands."""
    flame: Manifold         # its cord hole cut
    moon: Manifold
    rays: Manifold
    bridges: Bridges


class GyroSoyombo(SolidPiece):
    """`make` builds what is on the hoop, once, when first asked for. What quick checks read is
    given apart from it."""
    name = "soyombo_gyro"

    def __init__(self, rings: GimbalRings, make: Callable[[], Attached], *, moon_d: float,
                 flame_outline: np.ndarray, hang_at: np.ndarray):
        self.rings, self._make, self.moon_d = rings, make, moon_d
        self.flame_outline, self.hang_at = flame_outline, hang_at

    @cached_property
    def attached(self) -> Attached:
        return self._make()

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        hoop, rings = self.rings.build()
        a = self.attached
        body = hoop + a.flame + a.moon + a.rays + a.bridges.moon + a.bridges.flame
        return dict(zip(self.part_names(), [body, *rings], strict=True))

    def solids(self) -> dict[str, Manifold]:
        """The parts by name."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", *(f"ring{k + 1}" for k in range(self.rings.n_rings))]

    def joints(self):
        def resolve():
            return (dict(zip(self.rings.part_names(), self._solids.values(), strict=True)),), {}
        return [self.rings.bind(name=f"{self.name}/rings", resolve=resolve)]

    def summary(self) -> str:
        g = self.rings
        return (f"{self.name}: flat, its sun {g.n_rings} rings that tumble one in the other, open "
                f"middle {2 * g.bore_r:.1f} mm, moon {self.moon_d:.1f} mm across, "
                f"{g.height:.1f} mm thick")

"""The spinner put together: outer race with flame and moon, inner race, rollers."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

from manifold3d import CrossSection, Manifold

from ulzy3d.joints import RollerBearing
from ulzy3d.piece import SolidPiece

from .connectors import Cloud


@dataclass(frozen=True)
class Outlines:
    """All that is drawn, in mm, where it stands: what quick checks read."""
    flame: CrossSection
    moon: CrossSection
    flame_ornament: CrossSection        # to engrave, as is the scroll
    scroll: CrossSection
    eye: CrossSection                   # the cord's hole, without its bevel
    clouds: tuple[Cloud, Cloud]         # to the flame, to the moon

    @cached_property
    def web(self) -> CrossSection:
        return self.clouds[0].web + self.clouds[1].web


class SoyomboSpinner(SolidPiece):
    """`make` builds the body, without the race, once, when first asked for."""
    name = "soyombo_spinner"

    def __init__(self, bearing: RollerBearing, outlines: Outlines, make: Callable[[], Manifold]):
        self.bearing, self.outlines, self._make = bearing, outlines, make

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        inner, outer, rollers = self.bearing.build()
        return {"body": outer + self._make(), "inner": inner,
                **{f"roller{k}": r for k, r in enumerate(rollers)}}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", "inner", *(f"roller{k}" for k in range(self.bearing.n_rollers))]

    def joints(self):
        def resolve():
            s = self._solids
            parts = {
                "inner": s["inner"],
                "outer": s["body"],
                **{f"roller{k}": s[f"roller{k}"] for k in range(self.bearing.n_rollers)},
            }
            return (parts,), {}
        return [self.bearing.bind(name=f"{self.name}/bearing", resolve=resolve)]

    def summary(self) -> str:
        b, (x0, _, x1, _) = self.bearing, self.outlines.moon.bounds()
        return (f"{self.name}: flat spinner, sun {2 * b.bore_r:.1f} mm, {b.n_rollers} rollers, "
                f"moon {x1 - x0:.1f} mm across, {b.height:.1f} mm thick")

"""The figure put together: the sun, which stays, and the ring with flame and moon."""
from collections.abc import Callable
from functools import cached_property

from manifold3d import CrossSection, Manifold

from ulzy3d.flat.parts import engrave
from ulzy3d.flat.solids import Outlines
from ulzy3d.joints import ClickRing
from ulzy3d.piece import SolidPiece


class SoyomboClick(SolidPiece):
    """`face`: what is engraved in the sun, `depth` mm deep; `make` builds flame and moon, once, when
    first asked for."""
    name = "soyombo_click"

    def __init__(self, click: ClickRing, outlines: Outlines, face: CrossSection, depth: float,
                 make: Callable[[], Manifold]):
        self.click, self.outlines, self.face, self.depth, self._make = click, outlines, face, depth, make

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        hub, ring = self.click.build()
        return {"body": ring + self._make(), "sun": engrave(hub, self.face, self.click.height, self.depth)}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", "sun"]

    def joints(self):
        def resolve():
            return ({"hub": self._solids["sun"], "ring": self._solids["body"]},), {}
        return [self.click.bind(name=f"{self.name}/click", resolve=resolve)]

    def summary(self) -> str:
        c, (x0, _, x1, _) = self.click, self.outlines.moon.bounds()
        return (f"{self.name}: flat, clicks {c.n_teeth} times a turn at about {c.torque:.0f} N mm, sun "
                f"{2 * c.bore_r:.1f} mm, moon {x1 - x0:.1f} mm across, {c.height:.1f} mm thick")

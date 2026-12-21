"""The webs that hold flame and moon to the outer race, drawn as clouds. They lie low, sunk below
the front, so what of them is drawn into flame and moon is not seen."""
from dataclasses import dataclass

from manifold3d import CrossSection, JoinType, Manifold

from ulzy3d.drawings import Drawing
from ulzy3d.emblem import disc

from .parts import engrave

BITE = 0.5              # mm, how far they reach into the race: no further, to the rollers;
                        # and into flame and moon at least


@dataclass(frozen=True)
class Cloud:
    """A web from the front, mm, where it stands."""
    web: CrossSection
    curls: CrossSection

    def solid(self, height: float, depth: float) -> Manifold:
        return engrave(self.web.extrude(height), self.curls, height, depth)


def cloud(drawn: Drawing, sun_r: float) -> Cloud:
    """As drawn, the sun its ring, as far as into the race."""
    at = drawn.on_ring(sun_r)
    return Cloud(drawn.place(*at) - disc(0, sun_r - BITE), drawn.place_engraving(*at))


def widths(web: CrossSection, sun_r: float) -> list[float]:
    """mm, how wide each web is, measured round the race, just outside it."""
    ring = CrossSection.circle(sun_r + 0.8, 256) - CrossSection.circle(sun_r + 0.7, 256)
    return [c.area() / 0.1 for c in (web ^ ring).decompose()]


def grip(web: CrossSection, part: CrossSection) -> float:
    """mm, how wide the web is where it has run BITE into the part it holds, along its edge."""
    rim = part.offset(-BITE, JoinType.Round) - part.offset(-BITE - 0.1, JoinType.Round)
    return max((c.area() / 0.1 for c in (web ^ rim).decompose()), default=0.0)

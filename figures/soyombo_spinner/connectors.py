"""The webs that hold flame and moon to the outer race, shaped as clouds: a solid middle between
two round lobes, a curl engraved in each lobe. They lie low, sunk below the front."""
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold

from ulzy3d.emblem import disc, moon_circles
from ulzy3d.pattern import PathBuilder, Stroke
from ulzy3d.relief import stroke_section

from .parts import engrave, mirrored

BITE = 0.5              # mm, webs reach into the race, flame and moon
MOON_CLOUD, FLAME_CLOUD = 24.0, 13.5    # deg about the sun, middle of the web to its lobes
PUFF = (2.1, 0.8)       # mm, a lower lobe beyond each: radius, its centre above the race
LOBE_CURL = (1.4, 0.6)  # mm, radius of the curls where they start, at their tips
LOBE_W = 0.7            # mm, width of their groove


@dataclass(frozen=True)
class Cloud:
    """A web from the front, mm, where it stands."""
    web: CrossSection
    curls: CrossSection

    def solid(self, height: float, depth: float) -> Manifold:
        return engrave(self.web.extrude(height), self.curls, height, depth)


def clouds(sun_r: float, bulb_y: float, bulb_r: float) -> tuple[Cloud, Cloud]:
    """To the flame, its bulb of radius `bulb_r` about (0, bulb_y), and to the moon."""
    _, (y_in, r_in) = moon_circles(sun_r)
    flame, flame_curls = _cloud(sun_r, FLAME_CLOUD, bulb_y, -bulb_r)
    moon, moon_curls = _cloud(sun_r, MOON_CLOUD, -y_in, r_in)
    race = disc(0, sun_r - BITE)
    return (Cloud(flame - race, flame_curls),
            Cloud(moon.mirror((0, 1)) - race, moon_curls.mirror((0, 1))))


def _cloud(sun_r: float, deg: float, y: float, r: float) -> tuple[CrossSection, CrossSection]:
    """(web, its curls to engrave) from the race straight up to the circle of radius |r| about
    (0, y): its near side if r < 0, as the flame's, its far side if r > 0, as the moon's."""
    def far(a):
        """Distance from the sun's centre to the circle, at an angle from straight up."""
        return y * np.cos(a) + np.sign(r) * np.sqrt(r ** 2 - (y * np.sin(a)) ** 2)

    def at(a, rho):
        return rho * np.array([np.sin(a), np.cos(a)])

    a = np.radians(deg)
    mid = (sun_r + far(a)) / 2
    middle = CrossSection([[(0, 0), *(at(t, far(t) + BITE) for t in np.linspace(a, -a, 33))]])
    big = (far(a) - sun_r) / 2 + BITE
    lobe = CrossSection.circle(big, 64).translate(tuple(at(a, mid)))
    puff = CrossSection.circle(PUFF[0], 64).translate(
        tuple(at(a + (big + PUFF[0] / 2) / mid, sun_r + PUFF[1])))
    curl = PathBuilder(tuple(at(a, mid + LOBE_CURL[0])), heading=-a)
    if far(0) - sun_r > 4 * LOBE_W:         # room for a line from curl to curl
        curl = PathBuilder((0, (sun_r + far(0)) / 2)).biarc_to(curl.pos, end_heading=-a)
    curl = curl.spiral_turn(-1.6 * np.pi, *LOBE_CURL).build()
    return middle + mirrored(lobe + puff), mirrored(stroke_section(Stroke(curl, LOBE_W)))


def widths(web: CrossSection, sun_r: float) -> list[float]:
    """mm, how wide each web is, measured round the race, just outside it."""
    ring = CrossSection.circle(sun_r + 0.8, 256) - CrossSection.circle(sun_r + 0.7, 256)
    return [c.area() / 0.1 for c in (web ^ ring).decompose()]

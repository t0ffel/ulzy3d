"""The geared Soyombo: the flat spinner, rebuilt as a machine. Prints lying down, in place.

A `PlanetaryGears` set lies at its heart. The toothed hub with the hole is the sun, six planet
gears run round it, flame and moon are one body with the ring gear. Hold the hub, turn the rest.

The moon is a piece of a cog wheel, the flame is cut with straight edges, both with hex holes in
raised collars. A cord through the flame's hangs it.
"""
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d import plate
from ulzy3d.emblem import BULB, disc, moon_circles, slab
from ulzy3d.joints import PlanetaryGears

# No carrier holds the planets, so the play is all the gears': with the defaults one could tilt
# 4 deg and float 0.4 mm toward a neighbour, ride over the teeth and jam. No room below the tips
# (root), a steeper lean and 1 mm more height leave 0.25 mm and 3 deg, the hub 0.7 mm along
# the axis, not 1.0. The gap is the least that keeps 0.2 mm across the leaning flanks.
GEARS = PlanetaryGears(height=9.0, helix_deg=35.0, gap=0.245, root=0.0, max_play=0.8)
R = GEARS.outer_r       # mm, ring outside, the emblem's sun disc: all proportions follow from it
FLAT = 6.0              # mm, thickness of flame and moon: lower than the gears
BEVEL = 0.6             # mm, along their front edges

MOON_OUT, MOON_IN = moon_circles(R)         # (centre y, radius)
COG_H, COG_DEG, COG_N = 2.2, 11.0, 13       # moon's teeth: height in mm, pitch in deg, how many
COG_FOOT, COG_TIP = 2.1, 1.3                # mm, half widths of a tooth

# Flame: the tongues of the state emblem's, all edges straight. Units: the bulb about BULB in
# radius, its centre the origin.
FLAME = [(-25, -62), (-62, -25), (-62, 12), (-48, 36), (-50, 54), (-39, 82),
         (-36, 56), (-28, 38), (-36, 16), (-36, 5), (-29, -2), (-21, -2), (-14, 5), (-14, 20),
         (-22, 47), (-9, 84), (-13, 110), (-2, 142),
         (0, 118), (13, 97), (24, 53), (14, 20), (14, 5), (21, -2), (29, -2), (36, 5), (36, 16),
         (28, 38), (36, 56), (39, 82), (50, 54), (48, 36), (62, 12), (62, -25), (25, -62)]
FLAME_SCALE = 0.2130    # mm per unit: the flame balances the moon about the sun
FLAME_GAP = 1.5         # mm, bulb to ring
FLAME_Y = R + FLAME_GAP + BULB * FLAME_SCALE        # mm, the bulb's centre

# Bushings: hex holes right through moon and flame, each in a raised round collar like a screw's
# head.
HEX = 2.6                                   # mm, across the flats
COLLAR_R, COLLAR_H, COLLAR_BEVEL = 2.7, 1.4, 0.4        # mm; height above the front
MOON_HOLES = (-138, -114, -90, -66, -42)    # deg, along the middle of the moon
FLAME_HOLE = -32                            # flame units up from the bulb's centre

GROOVE, GROOVE_IN, GROOVE_D = 0.8, 1.7, 0.6     # mm, engraved line: width, from the edge, depth

WEB_H = 3.0             # mm, struts across the gaps: half of FLAT, from the bed
STRUT, STRUT_DEG = 5.0, (-32, 0, 32)        # moon's: width in mm, deg from straight down
FLAME_STRUT = 9.0       # mm, width of the flame's


def moon_section() -> CrossSection:
    """The moon without its cog teeth."""
    return disc(*MOON_OUT) - disc(*MOON_IN)


def cog_teeth() -> CrossSection:
    y, r = MOON_OUT
    tooth = CrossSection([[(r - 1.5, -COG_FOOT), (r, -COG_FOOT), (r + COG_H, -COG_TIP),
                           (r + COG_H, COG_TIP), (r, COG_FOOT), (r - 1.5, COG_FOOT)]])
    at = (np.arange(COG_N) - (COG_N - 1) / 2) * COG_DEG - 90
    return CrossSection.batch_boolean([tooth.rotate(a).translate((0, y)) for a in at], OpType.Add)


def flame_section() -> CrossSection:
    return CrossSection([np.array(FLAME[::-1], float) * FLAME_SCALE + (0, FLAME_Y)])


def engraved_line(panel: CrossSection) -> CrossSection:
    """A line all along the panel's edge, inside it."""
    return (panel.offset(-GROOVE_IN, JoinType.Miter, 2)
            - panel.offset(-GROOVE_IN - GROOVE, JoinType.Miter, 2))


def panelled(section: CrossSection, panel: CrossSection) -> Manifold:
    """The section as a bevelled slab, the panel's line engraved."""
    line = engraved_line(panel).extrude(2).translate((0, 0, FLAT - GROOVE_D))
    return slab(section, FLAT, BEVEL) - line


def bushing_places() -> list[tuple[float, float]]:
    """Centres of the moon's bushings, then the flame's."""
    r, mid = MOON_OUT[1], (MOON_OUT[0] + MOON_IN[0]) / 2
    return [*((r * np.cos(a), mid + r * np.sin(a)) for a in np.radians(MOON_HOLES)),
            (0.0, FLAME_Y + FLAME_HOLE * FLAME_SCALE)]


def bushings() -> tuple[Manifold, Manifold]:
    """(collars, holes): what to add to, and then cut out of, moon and flame."""
    sink = GROOVE_D + 0.2       # mm, collars reach below the engraved line where they cross it
    h, b = sink + COLLAR_H, COLLAR_BEVEL
    collar = (Manifold.cylinder(h - b, COLLAR_R, COLLAR_R, 64)
              + Manifold.cylinder(b, COLLAR_R, COLLAR_R - b, 64).translate((0, 0, h - b)))
    corner = HEX / np.sqrt(3)
    foot = corner + 0.3         # mm, chamfer at the bed: no elephant's foot, kind to the cord
    hole = (CrossSection.circle(corner, 6).extrude(FLAT + COLLAR_H + 2).translate((0, 0, -1))
            + Manifold.cylinder(foot, foot, 0.0, 64))
    collars, holes = (
        Manifold.batch_boolean([m.translate((x, y, z)) for x, y in bushing_places()], OpType.Add)
        for m, z in ((collar, FLAT - sink), (hole, 0)))
    return collars, holes


def webs() -> Manifold:
    """Low struts from the ring to the moon and the flame."""
    bar = CrossSection.square((STRUT, 40)).translate((-STRUT / 2, -40))
    moon = CrossSection.batch_boolean([bar.rotate(a) for a in STRUT_DEG], OpType.Add)
    moon ^= disc(MOON_IN[0] - 1.5, MOON_IN[1])
    flame = CrossSection.square((FLAME_STRUT, R + FLAME_GAP + 4)).translate((-FLAME_STRUT / 2, 0))
    return (moon + flame - disc(0, R - 0.5)).extrude(WEB_H)


class GearSoyombo:
    """Ring gear with flame and moon, hub, planets."""
    name = "soyombo_gear"
    gears = GEARS

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        hub, ring, planets = self.gears.build()
        flame = panelled(flame_section(), flame_section())
        moon = panelled(moon_section() + cog_teeth(), moon_section())
        collars, holes = bushings()
        body = ring + (flame + moon + webs() + collars - holes)
        return {"body": body, "hub": hub, **{f"planet{k}": p for k, p in enumerate(planets)}}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", "hub", *(f"planet{k}" for k in range(self.gears.n_planets))]

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def joints(self):
        def resolve():
            body, hub, *planets = self._solids.values()
            return (hub, body, planets), {}
        return [self.gears.bind(name=f"{self.name}/gears", resolve=resolve)]

    def summary(self) -> str:
        g = self.gears
        return (f"{self.name}: geared spinner, sun {2 * g.bore_r:.1f} mm, teeth {g.hub_teeth}/"
                f"{g.planet_teeth}/{g.ring_teeth}, moon {2 * MOON_OUT[1]:.1f} mm across, "
                f"{g.height + g.hub_up:.1f} mm thick")


PIECE = GearSoyombo()

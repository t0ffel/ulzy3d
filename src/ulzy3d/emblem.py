"""The Soyombo's moon and flame, seen from the front: outlines the flat figures share.

The sun's disc stands at the origin and its radius sets the scale. Flames are drawn in units of
their own, with the bulb's centre at the origin.
"""
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .drawings import FOLDER, svg_drawing

SEGMENTS = 160      # sides of a full circle
BEVEL_STEP = 0.1    # mm, bevels are cut in steps this high: half a layer, so none shows

BULB = 62.0         # flame units, radius of the flame's round bulb

# Drawn against the sun: `ring` in each is its edge.
FLAME = svg_drawing(FOLDER / "flame.svg", needs={"foot": "edge", "cord": "inside"})
MOON = svg_drawing(FOLDER / "moon.svg", needs={"cradle": "edge"})
RAYS = svg_drawing(FOLDER / "rays.svg", needs={"halo": "circle"}, pieces=None)
MOON_CLOUD = svg_drawing(FOLDER / "moon_cloud.svg", engraved=True)      # webs, for flat figures
FLAME_CLOUD = svg_drawing(FOLDER / "flame_cloud.svg", engraved=True)
MOON_SCROLL = svg_drawing(FOLDER / "moon_scroll.svg", pieces=None, holes=True, against="strip")


def disc(y: float, r: float) -> CrossSection:
    """Circle of radius r about (0, y)."""
    return CrossSection.circle(r, SEGMENTS).translate((0, y))


def moon_circles(sun_r: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """(centre y, radius) of the moon's outer and inner edge, as on the flag of Buryatia: two
    equal circles half a sun radius apart, a clear gap under the sun, horns ending just below
    the sun's centre."""
    return (-sun_r / 3, sun_r * 4 / 3), (sun_r / 6, sun_r * 4 / 3)


def slab(section: CrossSection, height: float, bevel: float) -> Manifold:
    """The section `height` mm thick, its upper edges bevelled, its points rounded."""
    core = section.offset(-bevel, JoinType.Round, 2, 48).simplify(0.01)
    insets = np.arange(0, bevel - 1e-9, BEVEL_STEP)
    return Manifold.batch_boolean(
        [core.offset(float(bevel - t), JoinType.Round, 2, 48)
         .extrude(float(height - bevel + t + BEVEL_STEP)) for t in insets], OpType.Add)

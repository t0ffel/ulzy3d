"""The Soyombo's moon and flame, seen from the front: outlines the flat figures share.

The sun's disc stands at the origin and its radius sets the scale. Flames are drawn in units of
their own, with the bulb's centre at the origin.
"""
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .drawings import FOLDER, svg_drawing
from .fidget import spline

SEGMENTS = 160      # sides of a full circle
BEVEL_STEP = 0.1    # mm, bevels are cut in steps this high: half a layer, so none shows

BULB = 62.0         # flame units, radius of the flame's round bulb
SIDE_TIP = 74.0     # flame units, height of the side tongues' tips

# Drawn against the sun: `ring` in each is its edge.
FLAME = svg_drawing(FOLDER / "flame.svg", needs={"foot": "edge", "cord": "inside"})
MOON = svg_drawing(FOLDER / "moon.svg", needs={"cradle": "edge"})
RAYS = svg_drawing(FOLDER / "rays.svg", needs={"halo": "circle"}, pieces=None)

# Flame as in the Mongolian state emblem: a round bulb, drop-shaped notches, wavy tongues, the
# middle one an S.
_SIDE = [(-62, 0), (-59, 18), (-47, 37), (-49, 54), (-39, 74)]      # bulb -> left tip
_NOTCH_L = [(-39, 74), (-37, 58), (-28, 38), (-35, 19), (-36, 8), (-25, -1), (-14, 8), (-14, 20),
            (-21, 45), (-10, 84), (-12, 113), (-2, 135)]            # left tip -> middle tip
_NOTCH_R = [(-2, 135), (-1, 119), (12, 97), (24, 53), (14, 20), (14, 8), (25, -1), (36, 8),
            (35, 19), (28, 38), (37, 58), (39, 74)]                 # middle tip -> right tip


def disc(y: float, r: float) -> CrossSection:
    """Circle of radius r about (0, y)."""
    return CrossSection.circle(r, SEGMENTS).translate((0, y))


def moon_circles(sun_r: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """(centre y, radius) of the moon's outer and inner edge, as on the flag of Buryatia: two
    equal circles half a sun radius apart, a clear gap under the sun, horns ending just below
    the sun's centre."""
    return (-sun_r / 3, sun_r * 4 / 3), (sun_r / 6, sun_r * 4 / 3)


def flame_section(scale: float, centre_y: float) -> CrossSection:
    """Splines between the tongues' points, the bulb an arc. scale: mm per flame unit;
    centre_y: mm, height of the bulb's centre."""
    right = [(-x, y) for x, y in _SIDE[::-1]]
    a = np.radians(np.linspace(0, -180, 49))[:-1]
    outline = np.vstack([*(spline(p, 16)[:-1] for p in (_SIDE, _NOTCH_L, _NOTCH_R, right)),
                         BULB * np.column_stack([np.cos(a), np.sin(a)])])
    return CrossSection([outline[::-1] * scale + (0, centre_y)])


def slab(section: CrossSection, height: float, bevel: float) -> Manifold:
    """The section `height` mm thick, its upper edges bevelled, its points rounded."""
    core = section.offset(-bevel, JoinType.Round, 2, 48).simplify(0.01)
    insets = np.arange(0, bevel - 1e-9, BEVEL_STEP)
    return Manifold.batch_boolean(
        [core.offset(float(bevel - t), JoinType.Round, 2, 48)
         .extrude(float(height - bevel + t + BEVEL_STEP)) for t in insets], OpType.Add)

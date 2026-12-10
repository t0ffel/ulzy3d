"""The flat Soyombo: a spinner that prints lying down.

The hole through a print-in-place `RollerBearing` is the sun, the rollers round it are its rays.
Flame and moon are one body with the outer race and spin round the sun; the inner race is what
you hold. In the emblem the three float apart: here low webs, sunk below the front, hold flame
and moon across the gaps.
"""
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d import plate
from ulzy3d.fidget import spline
from ulzy3d.joints import RollerBearing

BEARING = RollerBearing()
R = BEARING.outer_r     # mm, the emblem's sun disc: all proportions follow from it
FLAT = 6.0              # mm, thickness of flame and moon: lower than the bearing
BEVEL = 0.6             # mm, along their front edges; also the radius of their points
BEVEL_STEP = 0.1        # mm, the bevel is cut in steps this high: half a layer, so none shows
SEGMENTS = 160

# Moon as on the flag of Buryatia: two equal circles half a sun radius apart, a clear gap under
# the sun, horns ending just below the sun's centre. (centre y, radius)
MOON_OUT = (-R / 3, R * 4 / 3)
MOON_IN = (R / 6, R * 4 / 3)

# Flame as in the Mongolian state emblem: a round bulb, drop-shaped notches, wavy tongues, the
# middle one an S. Units: the bulb's radius is 62, its centre the origin.
BULB = 62.0
SIDE = [(-62, 0), (-59, 18), (-47, 37), (-49, 54), (-39, 74)]       # bulb -> left tip
NOTCH_L = [(-39, 74), (-37, 58), (-28, 38), (-35, 19), (-36, 8), (-25, -1), (-14, 8), (-14, 20),
           (-21, 45), (-10, 84), (-12, 113), (-2, 135)]             # left tip -> middle tip
NOTCH_R = [(-2, 135), (-1, 119), (12, 97), (24, 53), (14, 20), (14, 8), (25, -1), (36, 8),
           (35, 19), (28, 38), (37, 58), (39, 74)]                  # middle tip -> right tip
FLAME_SCALE = 0.2035    # mm per unit: the flame balances the moon about the sun
FLAME_GAP = 1.5         # mm, bulb to outer race

EYE_R = 1.25            # mm, hole to hang it by, for a cord of up to 2 mm
EYE_Y = 57.0            # flame units, where up the middle tongue: its widest part
EYE_EDGE = 0.4          # mm, 45 deg chamfer at both ends: kind to the cord, no elephant's foot

WEB_H = 3.0             # mm, webs across the gaps: half of FLAT, from the bed
WEB_MOON, WEB_FLAME = 10.0, 5.0     # mm, half widths
BITE = 0.5              # mm, webs reach into the race, and at least this into flame and moon


def _disc(y: float, r: float) -> CrossSection:
    return CrossSection.circle(r, SEGMENTS).translate((0, y))


def moon_section() -> CrossSection:
    return _disc(*MOON_OUT) - _disc(*MOON_IN)


def flame_section() -> CrossSection:
    """Splines between the tongues' points, the bulb an arc."""
    right = [(-x, y) for x, y in SIDE[::-1]]
    a = np.radians(np.linspace(0, -180, 49))[:-1]
    outline = np.vstack([*(spline(p, 16)[:-1] for p in (SIDE, NOTCH_L, NOTCH_R, right)),
                         BULB * np.column_stack([np.cos(a), np.sin(a)])])
    centre = (0, R + FLAME_GAP + BULB * FLAME_SCALE)
    return CrossSection([outline[::-1] * FLAME_SCALE + centre])


def slab(section: CrossSection) -> Manifold:
    """The section FLAT mm thick, its upper edges bevelled, its points rounded."""
    core = section.offset(-BEVEL, JoinType.Round, 2, 48).simplify(0.01)
    insets = np.arange(0, BEVEL - 1e-9, BEVEL_STEP)
    return Manifold.batch_boolean(
        [core.offset(float(BEVEL - t), JoinType.Round, 2, 48).extrude(float(FLAT - BEVEL + t + BEVEL_STEP))
         for t in insets], OpType.Add)


def eyelet() -> Manifold:
    """Cutter for the cord's hole, straight over the sun so that the emblem hangs upright."""
    r, e = EYE_R, EYE_EDGE
    cone = Manifold.cylinder(e + 1, r + e + 1, r, 64).translate((0, 0, -1))
    cut = (Manifold.cylinder(FLAT + 2, r, r, 64).translate((0, 0, -1))
           + cone + cone.mirror((0, 0, 1)).translate((0, 0, FLAT)))
    return cut.translate((0, R + FLAME_GAP + (BULB + EYE_Y) * FLAME_SCALE, 0))


def webs() -> Manifold:
    """From the outer race to the moon and to the flame."""
    def strip(half, y0, y1):
        return CrossSection.square((2 * half, y1 - y0)).translate((-half, y0))
    moon = strip(WEB_MOON, -2 * R, 0) ^ _disc(MOON_IN[0] - BEVEL - BITE, MOON_IN[1])
    flame = strip(WEB_FLAME, 0, R + FLAME_GAP + BEVEL + BITE + 2)
    return (moon + flame - _disc(0, R - BITE)).extrude(WEB_H)


class FlatSoyombo:
    """Outer race with flame and moon, inner race, rollers."""
    name = "soyombo_flat"
    bearing = BEARING

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        inner, outer, rollers = self.bearing.build()
        body = outer + (slab(flame_section()) - eyelet()) + slab(moon_section()) + webs()
        return {"body": body, "inner": inner, **{f"roller{k}": r for k, r in enumerate(rollers)}}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", "inner", *(f"roller{k}" for k in range(self.bearing.n_rollers))]

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def joints(self):
        def resolve():
            body, inner, *rollers = self._solids.values()
            return (inner, body, rollers), {}
        return [self.bearing.bind(name=f"{self.name}/bearing", resolve=resolve)]

    def summary(self) -> str:
        b = self.bearing
        return (f"{self.name}: flat spinner, sun {2 * b.bore_r:.1f} mm, {b.n_rollers} rollers, "
                f"moon {2 * MOON_OUT[1]:.1f} mm across, {b.height:.1f} mm thick")


PIECE = FlatSoyombo()

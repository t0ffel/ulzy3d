"""The Soyombo spinner: flat, prints lying down.

The hole through a print-in-place `RollerBearing` is the sun, the rollers round it are its rays.
Flame and moon are one body with the outer race and spin round the sun; the inner race is what
you hold. In the emblem the three float apart: here low webs, sunk below the front, hold flame
and moon across the gaps, shaped as clouds.

The fronts are engraved: a cloud scroll (үүлэн хээ) along the moon, its curls shrinking towards
the horns, and a small flame within the flame, with a lick up each tongue.
"""
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d import plate
from ulzy3d.fidget import spline
from ulzy3d.joints import RollerBearing
from ulzy3d.pattern import PathBuilder, Stroke
from ulzy3d.relief import disc_chain, stroke_section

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

EYE_R = 1.25            # mm, hole to hang it by, for a cord of up to 2 mm: a drop, this its
EYE_TIP = (0.35, 2.9)   #   round end; radius of its tip, and how far up that is
EYE_Y = 50.0            # flame units, where up the middle tongue: its widest part
EYE_EDGE = 0.4          # mm, 45 deg chamfer at both ends: kind to the cord, no elephant's foot

ENGRAVE = 0.8           # mm, depth of all ornament: four layers

# Cloud scroll along the moon, in units of the moon's thickness at each place (`moon_chart`): a
# wave with a curl in every bend, mirrored about the middle, where a pearl lies in its trough.
SCROLL_PERIOD, SCROLL_AMP = 1.8, 0.25
SCROLL_CURL = (0.28, 0.12)          # radius of a curl where it leaves the wave, at its tip
SCROLL_TURN = 330.0                 # deg a curl winds
SCROLL_BENDS = 4                    # curls on either side
SCROLL_W, SCROLL_MIN_W = 0.115, 0.7     # groove width; and in mm, at least
PEARL = (0.17, 0.13)                # v of its centre, radius

INNER_FLAME = (0.36, -30.0)         # small flame: scale, flame units its bulb's centre is up
LICK_SIDE = [(-37, -27), (-46, -6), (-46, 16), (-38, 35), (-41, 48)]    # flame units, root -> tip
LICK_MID = [(4, 80), (3, 90), (-2, 100), (-4, 108)]
LICK_W = (1.2, 0.6)     # mm, widest and at the ends

# Each web is a cloud: a solid middle between two round lobes, a curl engraved in each lobe.
WEB_H = 3.0             # mm, webs across the gaps: half of FLAT, from the bed
BITE = 0.5              # mm, webs reach into the race, flame and moon
MOON_CLOUD, FLAME_CLOUD = 24.0, 13.5    # deg about the sun, middle of the web to its lobes
PUFF = (2.1, 0.8)       # mm, a lower lobe beyond each: radius, its centre above the race
LOBE_CURL = (1.4, 0.6)  # mm, radius of the curls where they start, at their tips
LOBE_W = 0.7            # mm, width of their groove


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


def _mirrored(section: CrossSection) -> CrossSection:
    """The section and its mirror image, left and right."""
    return section + section.mirror((1, 0))


def moon_chart(uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points in mm, thickness of the moon there) at ornament coordinates (u, v).

    u runs along the moon from its middle, v across it, -1/2 at the outer edge and 1/2 at the
    inner. A unit of either is the moon's thickness at that place: curls shrink but stay round.
    """
    u, v = uv.T
    r, full = MOON_OUT[1], MOON_IN[0] - MOON_OUT[0]
    # at an angle a from straight down the moon is full * cos(a) thick: du = r da / (full cos a)
    a = np.arcsin(np.tanh(u * full / r))
    thick = full * np.cos(a)
    rho = np.sqrt(r ** 2 - (full / 2 * np.sin(a)) ** 2) - v * thick     # exact at both edges
    return np.column_stack([rho * np.sin(a), (MOON_OUT[0] + MOON_IN[0]) / 2 - rho * np.cos(a)]), thick


def moon_scroll() -> CrossSection:
    """The cloud scroll, to engrave."""
    half, amp = SCROLL_PERIOD / 2, SCROLL_AMP
    grooves = []
    for k in range(SCROLL_BENDS):           # half a wave up or down to a bend, and its curl
        up = (-1) ** k
        bend = ((k + 1) * half, up * amp)
        wave = PathBuilder((k * half, -up * amp)).biarc_to(bend, end_heading=0.0)
        curl = PathBuilder(bend).spiral_turn(-up * np.radians(SCROLL_TURN), *SCROLL_CURL)
        for path in (wave, curl):
            p, thick = moon_chart(path.build().sample(0.02))
            grooves.append(disc_chain(p, np.maximum(SCROLL_W * thick, SCROLL_MIN_W) / 2))
    (at,), (thick,) = moon_chart(np.array([(0, PEARL[0])]))
    pearl = CrossSection.circle(PEARL[1] * thick, 48).translate(tuple(at))
    return _mirrored(CrossSection.batch_boolean(grooves, OpType.Add)) + pearl


def flame_ornament() -> CrossSection:
    """The small flame and the licks, to engrave."""
    centre = np.array([0, R + FLAME_GAP + BULB * FLAME_SCALE])
    scale, up = INNER_FLAME
    small = (flame_section().translate(tuple(-centre)).scale((scale, scale))
             .translate(tuple(centre + (0, up * FLAME_SCALE))))

    def lick(pts):
        p = spline(pts, 12) * FLAME_SCALE + centre
        wide, ends = LICK_W
        swell = np.sin(np.pi * np.linspace(0, 1, len(p)) ** 0.7)    # widest below the middle
        return disc_chain(p, (ends + (wide - ends) * swell) / 2)
    return small + _mirrored(lick(LICK_SIDE)) + lick(LICK_MID)


def engrave(solid: Manifold, ornament: CrossSection, top: float) -> Manifold:
    return solid - ornament.extrude(ENGRAVE + 1).translate((0, 0, top - ENGRAVE))


def eyelet() -> Manifold:
    """Cutter for the cord's hole, straight over the sun so that the emblem hangs upright."""
    def drop(z0, z1, grow0=0.0, grow1=0.0):
        return Manifold.batch_hull(
            [Manifold.cylinder(z1 - z0, r + grow0, r + grow1, 64).translate((0, y, z0))
             for r, y in ((EYE_R, 0), EYE_TIP)])
    e = EYE_EDGE
    cut = drop(-1, FLAT + 1) + drop(-1, e, grow0=e + 1) + drop(FLAT - e, FLAT + 1, grow1=e + 1)
    return cut.translate((0, R + FLAME_GAP + (BULB + EYE_Y) * FLAME_SCALE, 0))


def _cloud(deg: float, y: float, r: float) -> tuple[CrossSection, CrossSection]:
    """(web, its curls to engrave) from the race straight up to the circle of radius |r| about
    (0, y): its near side if r < 0, as the flame's, its far side if r > 0, as the moon's."""
    def far(a):
        """Distance from the sun's centre to the circle, at an angle from straight up."""
        return y * np.cos(a) + np.sign(r) * np.sqrt(r ** 2 - (y * np.sin(a)) ** 2)

    def at(a, rho):
        return rho * np.array([np.sin(a), np.cos(a)])

    a = np.radians(deg)
    mid = (R + far(a)) / 2
    middle = CrossSection([[(0, 0), *(at(t, far(t) + BITE) for t in np.linspace(a, -a, 33))]])
    big = (far(a) - R) / 2 + BITE
    lobe = CrossSection.circle(big, 64).translate(tuple(at(a, mid)))
    puff = CrossSection.circle(PUFF[0], 64).translate(
        tuple(at(a + (big + PUFF[0] / 2) / mid, R + PUFF[1])))
    curl = PathBuilder(tuple(at(a, mid + LOBE_CURL[0])), heading=-a)
    if far(0) - R > 4 * LOBE_W:             # room for a line from curl to curl
        curl = PathBuilder((0, (R + far(0)) / 2)).biarc_to(curl.pos, end_heading=-a)
    curl = curl.spiral_turn(-1.6 * np.pi, *LOBE_CURL).build()
    return middle + _mirrored(lobe + puff), _mirrored(stroke_section(Stroke(curl, LOBE_W)))


def webs() -> Manifold:
    """From the outer race to the moon and to the flame."""
    bulb = BULB * FLAME_SCALE
    flame, flame_curls = _cloud(FLAME_CLOUD, R + FLAME_GAP + bulb, -bulb)
    moon, moon_curls = _cloud(MOON_CLOUD, -MOON_IN[0], MOON_IN[1])
    web = flame + moon.mirror((0, 1)) - _disc(0, R - BITE)
    return engrave(web.extrude(WEB_H), flame_curls + moon_curls.mirror((0, 1)), WEB_H)


class SoyomboSpinner:
    """Outer race with flame and moon, inner race, rollers."""
    name = "soyombo_spinner"
    bearing = BEARING

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        inner, outer, rollers = self.bearing.build()
        flame = engrave(slab(flame_section()) - eyelet(), flame_ornament(), FLAT)
        moon = engrave(slab(moon_section()), moon_scroll(), FLAT)
        body = outer + flame + moon + webs()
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


PIECE = SoyomboSpinner()

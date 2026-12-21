"""Moon and flame of the spinner, what is engraved in them, and the flame's hole for a cord.
Sizes come as arguments; which are used, the design says. mm, the sun's axis at the origin."""
from collections.abc import Callable

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d.drawings import Drawing
from ulzy3d.emblem import disc, moon_circles
from ulzy3d.fidget import spline
from ulzy3d.pattern import PathBuilder
from ulzy3d.relief import disc_chain

EYE_TIP = (0.35, 2.9)   # mm, the cord's hole is a drop: radius of its tip, and how far up that is

# Cloud scroll along the moon, in units of the moon's thickness at each place (`moon_chart`): a
# wave with a curl in every bend, mirrored about the middle, where a pearl lies in its trough.
SCROLL_PERIOD, SCROLL_AMP = 1.8, 0.25
SCROLL_CURL = (0.28, 0.12)          # radius of a curl where it leaves the wave, at its tip
SCROLL_TURN = 330.0                 # deg a curl winds
SCROLL_BENDS = 4                    # curls on either side
SCROLL_W, SCROLL_MIN_W = 0.115, 0.7     # groove width; and in mm, at least
PEARL = (0.17, 0.13)                # v of its centre, radius

LICK_SIDE = [(-37, -27), (-46, -6), (-46, 16), (-38, 35), (-41, 48)]    # flame units, root -> tip
LICK_MID = [(4, 80), (3, 90), (-2, 100), (-4, 108)]


def mirrored(section: CrossSection) -> CrossSection:
    """The section and its mirror image, left and right."""
    return section + section.mirror((1, 0))


def engrave(solid: Manifold, ornament: CrossSection, top: float, depth: float) -> Manifold:
    return solid - ornament.extrude(depth + 1).translate((0, 0, top - depth))


# ------------------------------------------------------------------ the moon

def moon_section(sun_r: float) -> CrossSection:
    out, in_ = moon_circles(sun_r)
    return disc(*out) - disc(*in_)


def moon_chart(uv: np.ndarray, sun_r: float) -> tuple[np.ndarray, np.ndarray]:
    """(points in mm, thickness of the moon there) at ornament coordinates (u, v).

    u runs along the moon from its middle, v across it, -1/2 at the outer edge and 1/2 at the
    inner. A unit of either is the moon's thickness at that place: curls shrink but stay round.
    """
    (y_out, r), (y_in, _) = moon_circles(sun_r)
    u, v = uv.T
    full = y_in - y_out
    # at an angle a from straight down the moon is full * cos(a) thick: du = r da / (full cos a)
    a = np.arcsin(np.tanh(u * full / r))
    thick = full * np.cos(a)
    rho = np.sqrt(r ** 2 - (full / 2 * np.sin(a)) ** 2) - v * thick     # exact at both edges
    return np.column_stack([rho * np.sin(a), (y_out + y_in) / 2 - rho * np.cos(a)]), thick


def moon_scroll(sun_r: float) -> CrossSection:
    """The cloud scroll, to engrave."""
    half, amp = SCROLL_PERIOD / 2, SCROLL_AMP
    grooves = []
    for k in range(SCROLL_BENDS):           # half a wave up or down to a bend, and its curl
        up = (-1) ** k
        bend = ((k + 1) * half, up * amp)
        wave = PathBuilder((k * half, -up * amp)).biarc_to(bend, end_heading=0.0)
        curl = PathBuilder(bend).spiral_turn(-up * np.radians(SCROLL_TURN), *SCROLL_CURL)
        for path in (wave, curl):
            p, thick = moon_chart(path.build().sample(0.02), sun_r)
            grooves.append(disc_chain(p, np.maximum(SCROLL_W * thick, SCROLL_MIN_W) / 2))
    (at,), (thick,) = moon_chart(np.array([(0, PEARL[0])]), sun_r)
    pearl = CrossSection.circle(PEARL[1] * thick, 48).translate(tuple(at))
    return mirrored(CrossSection.batch_boolean(grooves, OpType.Add)) + pearl


# ------------------------------------------------------------------ the flame

def bulb(flame: Drawing) -> tuple[np.ndarray, float]:
    """(centre, radius) of its round foot, flame units: the outline is widest there."""
    x0, _, x1, _ = flame.outline.bounds()
    r = (x1 - x0) / 2
    return np.array(flame.spot("foot", 1.0)) + (0, r), r


def bulb_y(flame: Drawing, sun_r: float, distance: float, scale: float) -> float:
    """mm, how far up the bulb's centre is, its foot `distance` from the race."""
    return sun_r + distance + bulb(flame)[1] * scale


def flame_section(flame: Drawing, scale: float, y: float) -> CrossSection:
    """Its outline, the bulb's centre at (0, y)."""
    x0, y0 = bulb(flame)[0] * scale
    return flame.place(scale, (-x0, y - y0))


def flame_ornament(outline: CrossSection, scale: float, y: float, *, size: float, drop: float,
                   width: float, end: float) -> CrossSection:
    """The small flame, `size` times the flame and `drop` flame units down, and the licks, `width`
    wide and `end` at their ends: to engrave."""
    small = outline.translate((0, -y)).scale((size, size)).translate((0, y - drop * scale))

    def lick(pts):
        p = spline(pts, 12) * scale + (0, y)
        swell = np.sin(np.pi * np.linspace(0, 1, len(p)) ** 0.7)    # widest below the middle
        return disc_chain(p, (end + (width - end) * swell) / 2)
    return small + mirrored(lick(LICK_SIDE)) + lick(LICK_MID)


def balanced_scale(offset: Callable[[float], float], start: tuple[float, float]) -> float:
    """The scale at which `offset`, mm the centre of mass lies up from the axis, is 0: by secants
    from two scales near it, as it is close to a straight line. To 1e-3 mm, as the solids' outlines
    are simplified and jitter by almost that; then to 1e-4 of a unit, so that it is the same number
    on any machine. ValueError where a step leaves 0.02 to 1, or 12 do not get there."""
    a, b = start
    at_a, at_b = offset(a), offset(b)
    for _ in range(10):
        if abs(at_b) < 1e-3:
            return round(b, 4)
        if at_a == at_b:
            break
        a, b, at_a = b, b - at_b * (b - a) / (at_b - at_a), at_b
        if not 0.02 <= b <= 1:
            break
        at_b = offset(b)
    raise ValueError("no flame balances the moon")


def eye_section(y: float, r: float, grow: float = 0.0) -> CrossSection:
    """The cord's hole: a drop, its round end about (0, y), straight over the sun so that the
    emblem hangs upright."""
    tip, up = EYE_TIP
    return CrossSection.batch_hull([CrossSection.circle(r + grow, 64).translate((0, y)),
                                    CrossSection.circle(tip + grow, 64).translate((0, y + up))])


def eyelet(y: float, r: float, bevel: float, thickness: float) -> Manifold:
    """Its cutter, both ends bevelled: kind to the cord, no elephant's foot."""
    def drop(z0, z1, grow0=0.0, grow1=0.0):
        return Manifold.batch_hull(
            [Manifold.cylinder(z1 - z0, q + grow0, q + grow1, 64).translate((0, up, z0))
             for q, up in ((r, 0), EYE_TIP)])
    e, h = bevel, thickness
    cut = drop(-1, h + 1) + drop(-1, e, grow0=e + 1) + drop(h - e, h + 1, grow1=e + 1)
    return cut.translate((0, y, 0))

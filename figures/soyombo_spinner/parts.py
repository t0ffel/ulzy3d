"""Moon and flame of the spinner, what is engraved in them, and the flame's hole for a cord.
Sizes come as arguments; which are used, the design says. mm, the sun's axis at the origin."""
from collections.abc import Callable

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d.drawings import Drawing
from ulzy3d.emblem import disc, moon_circles
from ulzy3d.relief import disc_chain, to_edge

BENT_STEP = 0.02        # of the moon's thickness, the straight sides a bent line is made of
EYE_TIP = (0.35, 2.9)   # mm, the cord's hole is a drop: radius of its tip, and how far up that is

LICK_CUT = 2.0          # flame units between the cuts across a tongue that a lick's line is found by
LICK_TAIL = 30          # deg a side lick goes on round the bulb, below where its tongue parts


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


def bent(strip: CrossSection, sun_r: float) -> CrossSection:
    """What is drawn on a straight strip 1 high, bent round the moon by `moon_chart` and mirrored."""
    out = []
    for p in strip.to_polygons():
        line = []
        for a, b in zip(p, np.roll(p, -1, 0)):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / BENT_STEP)))
            line.append(a + (b - a) * np.arange(n)[:, None] / n)
        out.append(moon_chart(np.vstack(line), sun_r)[0])
    return mirrored(CrossSection(out))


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


def _cut(flame: Drawing, up: float) -> list[tuple[float, float]]:
    """(left, right) of each piece of the flame `up` over the bulb's centre, from that centre."""
    x, y = bulb(flame)[0]
    line = CrossSection.square((1e4, 0.02), True).translate((x, y + up))
    return sorted((c.bounds()[0] - x, c.bounds()[2] - x)
                  for c in (flame.outline ^ line).decompose())


def tongues(flame: Drawing) -> int:
    return len(_cut(flame, 0.4 * bulb(flame)[1]))


def licks(flame: Drawing, *, clear: float, above: float) -> list[np.ndarray]:
    """The lines the licks run along, left, right, middle, from the lower end up: midway between
    their tongue's edges, as far as they are `clear` of the outline all round, the middle one from
    `above` on. Flame units about the bulb's centre. None on a flame without three tongues."""
    centre, r = bulb(flame)
    if tongues(flame) != 3:
        return []
    top = flame.outline.bounds()[3] - centre[1]
    cuts = [(up, _cut(flame, up)) for up in np.arange(-r / 2, top, LICK_CUT)]
    parted = next(up for up, c in cuts if len(c) == 3) + 3 * LICK_CUT      # clear of the bulb
    lines = []
    for side in (0, -1):
        line = []
        for up, c in cuts:
            if up >= parted:
                if len(c) < 3:
                    break
                line.append((sum(c[side]) / 2, up))
        if not line:
            return []
        far, at = np.hypot(*line[0]), np.arctan2(*line[0][::-1])
        down = at + np.radians(np.arange(LICK_TAIL, 0, -3)) * (1 if side == 0 else -1)
        lines.append(np.vstack([far * np.c_[np.cos(down), np.sin(down)], line]))
    lines.append(np.array([(sum(min(_cut(flame, up), key=lambda c: abs(sum(c)))) / 2, up)
                           for up in np.arange(above, top, LICK_CUT)]).reshape(-1, 2))
    edge = flame.outline.to_polygons()[0] - centre
    ended = [_until(q, to_edge(q, edge) - clear) for q in map(_smooth, (q for q in lines if len(q) > 1))]
    return [_evenly(q) for q in ended if len(q) > 1]


def _until(line: np.ndarray, spare: np.ndarray) -> np.ndarray:
    """The line from its start to where `spare`, given at its points, runs out."""
    out = np.flatnonzero(spare < 0)
    if not len(out):
        return line
    k = out[0]
    if k == 0:
        return line[:0]
    t = spare[k - 1] / (spare[k - 1] - spare[k])
    return np.vstack([line[:k], line[k - 1] + t * (line[k] - line[k - 1])])


def _evenly(p: np.ndarray, n: int = 80) -> np.ndarray:
    """`n` points along it, as far from each other."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, s[-1], n)
    return np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]


def _smooth(line: np.ndarray) -> np.ndarray:
    """Even points along it, each the mean of the 9 about it; its ends stay."""
    even = np.pad(_evenly(np.asarray(line)), ((4, 4), (0, 0)), mode="reflect", reflect_type="odd")
    return np.column_stack([np.convolve(q, np.full(9, 1 / 9), "valid") for q in even.T])


def flame_ornament(outline: CrossSection, scale: float, y: float, lines: list[np.ndarray], *,
                   size: float, drop: float, width: float, end: float) -> CrossSection:
    """The small flame, `size` times the flame and `drop` flame units down, and the licks along
    `lines`, `width` wide and `end` at their ends: to engrave."""
    small = outline.translate((0, -y)).scale((size, size)).translate((0, y - drop * scale))

    def lick(line):
        swell = np.sin(np.pi * np.linspace(0, 1, len(line)) ** 0.7)     # widest below the middle
        return disc_chain(line * scale + (0, y), (end + (width - end) * swell) / 2)
    return CrossSection.batch_boolean([small, *map(lick, lines)], OpType.Add)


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

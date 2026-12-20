"""What holds the ball Soyombo's parts on: the low bridges from the ring to moon and flame, and
how strong they are. Knows sizes and places, no drawing and no part. mm, N, MPa."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from manifold3d import CrossSection, Manifold

from ulzy3d.emblem import disc

INTO_RING, INTO_MOON = 0.5, 1.5     # mm, how far a bridge runs into what it joins
WIDEST = 1000.0                     # mm, no bridge is looked for beyond
CUT_STEP = 0.4                      # mm, between the cuts through the finished body


@dataclass(frozen=True)
class Bridges:
    ring_r: float                       # the ring, outside
    gap: float                          # ring to moon, ring to flame
    h: float                            # from the bed
    half_moon: float                    # half their widths
    half_flame: float
    moon_inner: tuple[float, float]     # (centre y, radius) of the crescent's inner edge

    @property
    def moon(self) -> Manifold:
        (y, r), w, far = self.moon_inner, self.half_moon, 2 * (self.ring_r + self.gap)
        strip = CrossSection.square((2 * w, far)).translate((-w, -far))
        return self._outside(strip ^ disc(y - INTO_MOON, r))

    @property
    def flame(self) -> Manifold:
        # half its width into the flame: past the curve of a bulb at least as wide
        w = self.half_flame
        return self._outside(CrossSection.square((2 * w, self.ring_r + self.gap + w))
                             .translate((-w, 0)))

    def _outside(self, section: CrossSection) -> Manifold:
        return (section - disc(0, self.ring_r - INTO_RING)).extrude(self.h)

    def widths(self) -> dict[str, float]:
        """Measured round the ring, just outside it."""
        near = (CrossSection.circle(self.ring_r + 0.8, 256)
                - CrossSection.circle(self.ring_r + 0.7, 256))
        return {k: (m.slice(self.h / 2) ^ near).area() / 0.1
                for k, m in (("moon", self.moon), ("flame", self.flame))}


# ------------------------------------------------------------------ strength

def _pulls(force: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`force` in 24 directions round by 9 from the plane to square to it: (Fx, Fy, Fz)."""
    round_, up = (a.ravel() for a in np.meshgrid(np.arange(24) * np.pi / 12,
                                                 np.linspace(0, np.pi / 2, 9)))
    return (force * np.cos(up) * np.cos(round_), force * np.cos(up) * np.sin(round_),
            force * np.sin(up))


def _worst(points, force, area, weak, strong, twist) -> float:
    """MPa, the worst over points (x across from the section's centre, y along from it) and
    directions. weak, strong: the section's moduli against a pull front to back and in the
    plane, twist: against torsion, mm^3."""
    fx, fy, fz = _pulls(force)
    x, y = points[:, :1], points[:, 1:]
    bend = (np.abs(fz * y) / weak + np.abs(fy * x - fx * y) / strong + np.abs(fy) / area)
    return float(np.sqrt(bend ** 2 + 3 * (fz * x / twist) ** 2).max())


def bridge_stress(width: float, thickness: float, points: np.ndarray, force: float) -> float:
    """The worst stress at a bridge's end, as beam theory has it, of `force` in any direction at
    any of `points`: (n, 2), x across, y along, from that end."""
    w, t = width, thickness
    long, short = max(w, t), min(w, t)
    return _worst(points, force, w * t, w * t ** 2 / 6, t * w ** 2 / 6,
                  long * short ** 2 / (3 + 1.8 * short / long))


def least_width(thickness: float, outline: np.ndarray, ends: tuple[float, float], force: float,
                allowed: float) -> float:
    """The least width at which a bridge holds its part, pulled at any point of `outline`: the
    stress within `allowed` at both its ends, at the y given. Infinite where none will do."""
    points = np.ascontiguousarray(outline, float)
    return _least_width(thickness, points.tobytes(), tuple(ends), force, allowed)


@lru_cache(maxsize=256)
def _least_width(thickness, outline: bytes, ends, force, allowed) -> float:
    if not (thickness > 0 and allowed > 0):
        return float("inf")
    points = np.frombuffer(outline).reshape(-1, 2)

    def holds(w):
        return all(bridge_stress(w, thickness, points - (0, y), force) <= allowed for y in ends)
    lo, hi = 0.0, WIDEST
    if not holds(hi):
        return float("inf")
    while hi - lo > 1e-9 * hi:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if holds(mid) else (mid, hi)
    return hi


def _section(polygons: list[np.ndarray]) -> tuple[float, np.ndarray, np.ndarray]:
    """(area, centre, second moments about it (of x, of z)) of a section, from its contours."""
    area, first, second = 0.0, np.zeros(2), np.zeros(2)
    for p in polygons:
        q = np.roll(p, -1, 0)
        cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        area += cross.sum() / 2
        first += ((p + q) * cross[:, None]).sum(0) / 6
        second += ((p * p + p * q + q * q) * cross[:, None]).sum(0) / 12
    centre = first / area
    return area, centre, second - area * centre ** 2


def worst_stress(body: Manifold, outline: np.ndarray, start: float, stop: float,
                 force: float) -> tuple[float, float]:
    """(MPa, y): the worst stress of the same pulls on the finished body, cut square to y every
    `CUT_STEP` from start to stop, and where. Upward, to the flame's tip: all a cut's pieces (two
    beside the cord hole), points beyond the cut. Downward, to the moon's middle: the piece
    through x = 0, all points, as its horns reach back."""
    up = stop > start
    turned = body.rotate((90, 0, 0))            # y up; the section's axes are x and -z
    worst = (0.0, start)
    for y in np.arange(start, stop, CUT_STEP if up else -CUT_STEP):
        cut = turned.slice(float(y))
        points = outline[outline[:, 1] > y] if up else outline
        if not up:
            cut = next((c for c in cut.decompose() if c.bounds()[0] <= 0 <= c.bounds()[2]),
                       CrossSection())
        if cut.is_empty() or not len(points):
            continue
        area, centre, second = _section(cut.to_polygons())
        x0, z0, x1, z1 = cut.bounds()
        reach = np.maximum(np.array([x1, z1]) - centre, centre - (x0, z0))
        strong, weak = second / reach
        b = min(x1 - x0, z1 - z0)
        s = _worst(points - (centre[0], y), force, area, weak, strong,
                   area * b / (3 + 1.8 * b ** 2 / area))
        worst = max(worst, (s, float(y)))
    return worst

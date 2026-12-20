"""What the ball Soyombo draws: flame, moon, rays, halo and meander, in one record, so that any
of them can be swapped. The design sets the size they are used at, and asks nothing of how they
are made."""
import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from ulzy3d import emblem
from ulzy3d.emblem import BULB, moon_circles
from ulzy3d.ornaments import ORNAMENT1

FLAME_UNITS = 112           # flame units to the ring's radius
APART = 1 / 6               # of the ring's radius, ring to flame: as the moon, clear of the rays
CORD = (3.5, 60)            # flame units, hole for a cord: as high as there is room for good walls

DRAWN_FOR = 19.3            # mm, the ring's radius the rays and the halo below are drawn for
RAYS = 12                   # long ones, with as many short ones between
RAY_LONG, RAY_SHORT = 5.0, 2.8      # mm, beyond the ring, over flame and moon
RAY_FOOT, RAY_TIP = 2.1, 0.6        # mm, radii at a ray's two ends
RAY_IN = 0.6                # mm, the middle of its foot, inside the ring's edge
HALO_R = 17.6               # mm, V groove round the cap's front, inside the rays

HASHED = ((112.0, 1.0), (23.0, 1.2))    # (ring_r, size) a drawing is hashed at: how it scales too
HASHED_RAY = (3.0, 0.4)                 # mm, height and bevel of the rays hashed


@dataclass(frozen=True)
class Drawings:
    """Each drawn for a ring of radius `ring_r`, mm, where it stands; the sun is at the origin.
    `size`: times as drawn against the ring, scaled about the point nearest the ring."""
    flame: Callable[[float, float], CrossSection]       # (ring_r, size): its outline, still sharp
    cord: Callable[[float, float], np.ndarray]          # (ring_r, size): where its cord hole is
    # (ring_r, size): (centre y, radius) of the outer and of the inner edge
    moon: Callable[[float, float], tuple[tuple[float, float], tuple[float, float]]]
    rays: Callable[[float, float, float, float], Manifold]      # (ring_r, z, height, bevel)
    halo_r: Callable[[float], float]                    # (ring_r): radius of the groove
    band: tuple[str, ...]                               # the meander's rows

    def hashes(self) -> dict[str, str]:
        """A short hash of each, for the lock: the same on any machine, another if redrawn."""
        height, bevel = HASHED_RAY

        def rays(ring_r):
            solid = self.rays(ring_r, 0.0, height, bevel)
            return [*_contours(solid.project()), *_contours(solid.slice(height - bevel / 2))]
        drawn = {
            "flame": [_contours(self.flame(r, s)) for r, s in HASHED],
            "cord": [_rounded(self.cord(r, s)) for r, s in HASHED],
            "moon": [_rounded(self.moon(r, s)) for r, s in HASHED],
            "rays": [rays(r) for r, _ in HASHED],
            "halo_r": [_rounded(self.halo_r(r)) for r, _ in HASHED],
            "band": self.band,
        }
        return {k: hashlib.sha256(repr(v).encode()).hexdigest()[:12] for k, v in drawn.items()}


def _rounded(p) -> list:
    """To 1e-4 mm. The sum makes one zero of -0.0 and 0.0."""
    return (np.round(np.asarray(p, float), 4) + 0.0).tolist()


def _contours(section: CrossSection) -> list:
    """The outlines' points, each from its lowest on, in order."""
    out = []
    for p in section.to_polygons():
        q = _rounded(p)
        k = q.index(min(q))
        out.append(q[k:] + q[:k])
    return sorted(out)


# ------------------------------------------------------------------ today's

def _flame_place(ring_r: float, size: float) -> tuple[float, float]:
    """(mm per flame unit, height of the bulb's centre)."""
    scale = ring_r / FLAME_UNITS * size
    return scale, ring_r * (1 + APART) + BULB * scale


def flame(ring_r: float, size: float) -> CrossSection:
    return emblem.flame_section(*_flame_place(ring_r, size))


def cord(ring_r: float, size: float) -> np.ndarray:
    scale, y = _flame_place(ring_r, size)
    return np.array(CORD) * scale + (0, y)


def moon(ring_r: float, size: float) -> tuple[tuple[float, float], tuple[float, float]]:
    outer, (y, r) = moon_circles(ring_r)
    near = y - r                # the inner edge's lowest point, nearest the ring
    a, b = ((near + (y - near) * size, r * size) for y, r in (outer, (y, r)))
    return a, b


def rays(ring_r: float, z: float, height: float, bevel: float) -> Manifold:
    """Drops round the ring, drawn out to a soft point, a long one at the top."""
    k, h = ring_r / DRAWN_FOR, height - bevel

    def button(r, y):
        return (Manifold.cylinder(h, r, r, 32) + Manifold.cylinder(bevel, r, r - bevel, 32)
                .translate((0, 0, h))).translate((0, y, z))
    foot = button(RAY_FOOT * k, ring_r - RAY_IN * k)
    drops = [Manifold.batch_hull([foot, button(RAY_TIP * k, ring_r + (out - RAY_TIP) * k)])
             for out in (RAY_LONG, RAY_SHORT)]
    return Manifold.batch_boolean([drops[n % 2].rotate((0, 0, 180 * n / RAYS))
                                   for n in range(2 * RAYS)], OpType.Add)


def halo_r(ring_r: float) -> float:
    return HALO_R * ring_r / DRAWN_FOR


DRAWINGS = Drawings(flame, cord, moon, rays, halo_r,
                    tuple(ORNAMENT1[1:-1]))     # its edge bars are the plain ball above and below

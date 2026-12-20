"""What the ball Soyombo draws: flame, moon, rays, halo and meander, in one record, so that any
of them can be swapped. The design sets the size they are used at, and asks nothing of how they
are made. Their outlines are the engine's (`ulzy3d.drawings`), as files to be redrawn."""
import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection

from ulzy3d.drawings import Drawing
from ulzy3d.emblem import FLAME, MOON, RAYS
from ulzy3d.ornaments import MEANDER

HASHED = ((112.0, 1.0), (23.0, 1.2))    # (ring_r, size) a drawing is hashed at: how it scales too


@dataclass(frozen=True)
class Drawings:
    """Each drawn for a ring of radius `ring_r`, mm, where it stands; the sun is at the origin.
    `size`: times as drawn against the ring, scaled about the point nearest the ring."""
    flame: Callable[[float, float], CrossSection]       # (ring_r, size): its outline, still sharp
    cord: Callable[[float, float], np.ndarray]          # (ring_r, size): where its cord hole is
    moon: Callable[[float, float], CrossSection]        # (ring_r, size): its outline, still sharp
    rays: Callable[[float], CrossSection]               # (ring_r): their outlines
    halo_r: Callable[[float], float]                    # (ring_r): radius of the groove
    gaps: Callable[[float], tuple[float, float]]        # (ring_r): ring to moon, ring to flame, at any size
    band: tuple[CrossSection, float]    # the meander's ground and its height, for a repeat 1 long, about y = 0
    sources: tuple[Drawing, ...]        # as drawn, for what each must keep

    def hashes(self) -> dict[str, str]:
        """A short hash of each, for the lock: the same on any machine, another if redrawn."""
        ground, height = self.band
        drawn = {
            "flame": [_contours(self.flame(r, s)) for r, s in HASHED],
            "cord": [_rounded(self.cord(r, s)) for r, s in HASHED],
            "moon": [_contours(self.moon(r, s)) for r, s in HASHED],
            "rays": [_contours(self.rays(r)) for r, _ in HASHED],
            "halo_r": [_rounded(self.halo_r(r)) for r, _ in HASHED],
            "gaps": [_rounded(self.gaps(r)) for r, _ in HASHED],
            "band": [_contours(ground), _rounded(height)],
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


# ------------------------------------------------------------------ from the engine's files

def drawings_of(flame: Drawing = FLAME, moon: Drawing = MOON, rays: Drawing = RAYS,
                band: Drawing = MEANDER) -> Drawings:
    """Those drawings, sized for this figure."""
    def flame_on(ring_r, size):
        return flame.on_ring(ring_r, size, "foot")

    return Drawings(
        flame=lambda ring_r, size: flame.place(*flame_on(ring_r, size)),
        cord=lambda ring_r, size: flame.spot("cord", *flame_on(ring_r, size)),
        moon=lambda ring_r, size: moon.place(*moon.on_ring(ring_r, size, "cradle")),
        rays=lambda ring_r: rays.place(*rays.on_ring(ring_r)),
        halo_r=lambda ring_r: rays.marks["halo"].r * rays.on_ring(ring_r)[0],
        gaps=lambda ring_r: (moon.gap("cradle", ring_r), flame.gap("foot", ring_r)),
        band=band.ground(),
        sources=(flame, moon, rays, band))


DRAWINGS = drawings_of()

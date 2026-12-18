"""Does a part stand on its own, or does the slicer give it a brim? Bambu Studio's and
OrcaSlicer's own rule (`configBrimWidthByVolumeGroups` in their Brim.cpp), for PLA."""
from __future__ import annotations

import math

import numpy as np
from manifold3d import CrossSection

from .limits import DEFAULT_LIMITS

LEAST, MOST = 5.0, 18.0     # mm: the slicer omits a narrower brim and draws none wider
THERMAL = 200.0             # mm, PLA's reference length there; its adhesion factor is 1


def second_moments(cs: CrossSection) -> tuple[float, float]:
    """mm^4, Ixx and Iyy of cs about its own centroid."""
    area = sx = sy = xx = yy = 0.0
    for poly in cs.to_polygons():
        q = np.asarray(poly)
        (x, y), (u, v) = q.T, np.roll(q, -1, 0).T
        k = x * v - u * y
        area += k.sum() / 2
        sx += ((x + u) * k).sum() / 6
        sy += ((y + v) * k).sum() / 6
        xx += ((y * y + y * v + v * v) * k).sum() / 12
        yy += ((x * x + x * u + u * u) * k).sum() / 12
    return xx - sy * sy / area, yy - sx * sx / area


def auto_brim(foot: CrossSection, height: float, speed: float = DEFAULT_LIMITS.max_speed
              ) -> float:
    """mm of brim the slicer would give a part `height` mm tall on the first layer `foot`,
    before it drops those under LEAST."""
    if foot.is_empty():
        return MOST
    ixx, iyy = second_moments(foot)
    x0, y0, x1, y1 = np.ravel(foot.bounds())
    across = math.hypot(x1 - x0, y1 - y0)
    topple = max(height / ixx * (y1 - y0), height / iyy * (x1 - x0)) * height / 1920 * speed
    warp = across * 8 / THERMAL * min(height, 30.0) / 30
    return min(max(topple, warp), MOST, 1.5 * across)

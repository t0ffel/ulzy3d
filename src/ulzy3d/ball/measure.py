"""What a built ball measures, for a design's constraints to hold it to: read from the meshes
and sections themselves, not from the numbers they were made with."""
from __future__ import annotations

import math

import numpy as np
from manifold3d import CrossSection, JoinType

from ..brim import auto_brim
from ..limits import DEFAULT_LIMITS
from .figure import BallFigure

JUST = 0.005    # mm inside a face, to slice by it


def _reach(cs: CrossSection) -> float:
    """mm from the axis to cs's furthest point."""
    return max((np.hypot(*np.asarray(q).T).max() for q in cs.to_polygons()), default=0.0)


def ledge_width(b: BallFigure, seam_r: float) -> float:
    """mm, the thinner of the flat ledges the ground ends in, above and below, outside its
    round seam at `seam_r`."""
    R, r = b.sphere.radius, seam_r + b.seam.lattice.xy_gap
    out = CrossSection.circle(R + 1, 384) - CrossSection.circle(r - 0.05, 384)
    hoop = b.assembled()["ground"] ^ out.extrude(2 * R).translate((0, 0, -R))
    _, _, z0, _, _, z1 = hoop.bounding_box()
    return min(math.sqrt(hoop.slice(z).area() / math.pi + r * r) - r
               for z in (z0 + JUST, z1 - JUST))


def notched_ring(b: BallFigure, r_in: float, floor: float) -> tuple[float, float]:
    """mm: how deep the notch whose floor is at z = `floor` goes into the ink's outer ring, and
    how much of the ring, from its inner seam at `r_in`, is left behind it."""
    ink = b.assembled()["ink"]
    below = _reach(ink.slice(floor - 0.05))
    above = _reach(ink.slice(floor + JUST)) - JUST      # its roof slopes out 45 deg from there
    return below - above, above - r_in


def stands_back(b: BallFigure) -> float:
    """mm each part's edges stand back at the bed, over the gap between the parts."""
    ink, ground = (b.assembled()[k].slice(JUST - b.sphere.low) for k in ("ink", "ground"))
    lo, hi = 0.0, 2.0
    for _ in range(14):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if (ink.offset(m, JoinType.Round) ^ ground).area() < 1e-6 else (lo, m)
    return (lo - b.seam.lattice.xy_gap) / 2


def brim(b: BallFigure, speed: float = DEFAULT_LIMITS.max_speed) -> float:
    """mm of brim the slicer would give the part that needs it more (`auto_brim`)."""
    s = b.sphere
    disc, at = CrossSection.circle(s.foot_r, s.segments), b.screw.turned(-s.low)
    return max(auto_brim(b.seam.sections[k].rotate(at) ^ disc, s.low + s.radius, speed)
               for k in ("ink", "ground"))

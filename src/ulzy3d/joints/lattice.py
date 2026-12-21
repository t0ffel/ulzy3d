"""ScrewLattice: two solids cut apart by one twisted extrusion, parting by a screw (manifold3d).

Whatever the cross-section, a solid inside a constant-twist extrusion and one outside it slide
apart along the helix: moved up by dz and turned by dz * rate, each keeps clear of the other.
That is what lets an ornament of any shape be the seam of a fidget.

Both sides are lattices of strips; the 2D sections they are extruded from carry the strips'
widths, and every horizontal section is one of them turned (and cut by the outline).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from .base import Joint
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits

OVERLAP = 1e-3      # mm^3, less is a touch, not a collision
TOL = 0.01          # mm, tessellation allowed on a gap
LOOK = 0.05         # mm, past the gap: min_gap looks no further, which keeps it quick


def slide(m: Manifold, dz: float, rate: float) -> Manifold:
    """m moved up its screw by dz mm: turned dz * rate deg about z as it rises."""
    return m.rotate((0, 0, dz * rate)).translate((0, 0, dz))


def narrow(cs: CrossSection, wall: float, corner: float = 40.0) -> list[str]:
    """Where cs is narrower than wall: thinned by half a wall from each side, a piece of it
    vanishes or falls in two; or, opened (thinned and grown back), it loses a free end.

    A strip that ends, narrower than a wall, only thins shorter, and the first test misses it.
    Opened by half a wall r, cs loses every bit narrower than a wall, free ends and the cusp
    in every convex corner alike. A corner of angle a leaves a cusp at most
    2r(1 - sin a/2)/(1 + sin a/2) across, and r * max(cot a/2, 2 cos a/2) long. A bit is a
    free end when it is wider than the cusp of a `corner`-deg corner, or longer than any cusp
    as wide as it (with some slack, for corners between curves)."""
    errs = []
    r = wall / 2
    s_min = math.sin(math.radians(corner) / 2)
    widest = 1.02 * 2 * r * (1 - s_min) / (1 + s_min)
    for k, piece in enumerate(cs.decompose()):
        if piece.area() < 1e-6:
            continue
        x0, y0, x1, y1 = np.ravel(piece.bounds())
        where = f"piece {k} at x={(x0 + x1) / 2:.1f} y={(y0 + y1) / 2:.1f}"
        left = [p for p in piece.offset(-r, JoinType.Round).decompose() if p.area() > 1e-4]
        if len(left) != 1:
            errs.append(f"{where}: narrower than {wall:.2f} mm somewhere ({len(left)} left of "
                        f"it, thinned)")
            continue
        lost = piece - left[0].offset(r, JoinType.Round)
        for bit in lost.decompose():
            if bit.area() < 1e-3:
                continue
            t, d = _thickest(bit, r), _diameter(bit)
            s = (2 * r - t) / (2 * r + t)
            c = math.sqrt(1 - s * s)
            if t > widest or d > 1.3 * r * max(c / s, 2 * c) + 0.1:
                bx0, by0, bx1, by1 = np.ravel(bit.bounds())
                errs.append(f"{where}: a free end narrower than {wall:.2f} mm at "
                            f"x={(bx0 + bx1) / 2:.1f} y={(by0 + by1) / 2:.1f} ({t:.2f} mm "
                            f"across, {d:.1f} mm long)")
    return errs


def _thickest(cs: CrossSection, most: float) -> float:
    """mm across the widest disc in cs, up to 2 * most. Drawn in, cs stays within itself: what
    lies outside is a hair on its outline (a cusp's tip may have one, 1 um long) that offset
    turned inside out, not thickness."""
    lo, hi = 0.0, most
    for _ in range(12):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if (cs.offset(-m, JoinType.Round) ^ cs).area() > 1e-6 else (lo, m)
    return 2 * lo


def _diameter(cs: CrossSection) -> float:
    """mm between the furthest two points of cs's outline."""
    p = np.vstack([np.asarray(q) for q in cs.to_polygons()])
    if len(p) > 400:
        p = p[np.linspace(0, len(p) - 1, 400).astype(int)]
    return float(np.max(np.linalg.norm(p[:, None] - p[None], axis=2)))


@dataclass(frozen=True)
class ScrewLattice(Joint):
    """The seam between a constant-twist extrusion and its outside.

    rate   -- twist, deg per mm of height
    gap    -- clearance square to the helical walls
    wall_r -- the furthest any wall stands from the axis: there the helix is steepest
    travel -- how far one side slides along the screw until the two are apart
    wall   -- the narrowest a strip or gap between strips may be; None: the print limit
    """
    rate: float = 2.25
    gap: float = 0.2
    wall_r: float = 18.5
    travel: float = 42.0
    wall: float | None = None

    def helix_deg(self, r: float) -> float:
        """Angle of the helix from vertical at radius r."""
        return math.degrees(math.atan(math.radians(abs(self.rate)) * r))

    @property
    def xy_gap(self) -> float:
        """Clearance in a horizontal section that is `gap` square to the walls everywhere."""
        return self.gap / math.cos(math.radians(self.helix_deg(self.wall_r)))

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.gap < limits.min_gap - 1e-6:
            errs.append(f"gap {self.gap:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        steep = self.helix_deg(self.wall_r)
        if steep > limits.max_slope_deg:
            errs.append(f"helix {steep:.1f} deg from vertical at r={self.wall_r:.1f} mm: the "
                        f"walls overhang more than {limits.max_slope_deg:.0f} deg")
        if self.wall is not None and self.wall < limits.min_xy_wall:
            errs.append(f"wall {self.wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        if self.travel <= 0:
            errs.append("travel must be positive")
        return errs

    def part_names(self) -> tuple[str, str]:
        return ("inner", "outer")

    def collision_pairs(self) -> list[CollisionPair]:
        return [("inner", "outer")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return [RestGap("inner", "outer", self.gap, tol=TOL, look=self.gap + LOOK)]

    def motions(self, *args, steps: int | None = None, **kwargs) -> list[Motion]:
        n = 12 if steps is None else steps
        samples = tuple(
            float(way * dz)
            for dz in np.linspace(0, self.travel, n + 1)[1:]
            for way in (1, -1)
        )
        return [
            Motion(
                name="slide",
                samples=samples,
                pose=lambda p, dz, _s: {
                    "inner": p["inner"],
                    "outer": slide(p["outer"], dz, self.rate),
                },
                kind="clear",
                hit_vol=OVERLAP,
            )
        ]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "slide" and result.fail_q is not None:
            vol = result.overlap_vol or 0.0
            return [f"slid {result.fail_q:+.1f} mm along the screw, they collide ({vol:.3f} mm^3)"]
        return super().describe(motion, result)

    def check_mechanics(
        self,
        parts: Parts,
        *,
        sections: Sequence[CrossSection] = (),
        steps: int | None = None,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        return super().check_mechanics(
            parts, sections=sections, steps=steps, limits=limits
        )

    def check_extra(
        self,
        parts: Parts,
        *args,
        results: Mapping[str, MotionResult],
        limits: PrintLimits = DEFAULT_LIMITS,
        sections: Sequence[CrossSection] = (),
        steps: int | None = None,
        **kwargs,
    ) -> list[str]:
        """Full gap held throughout the slide, final parting distance, and 2D strip widths."""
        inside, outside = parts["inner"], parts["outer"]
        n = 12 if steps is None else steps
        errs = []
        for dz in np.linspace(0, self.travel, n + 1)[1:]:
            for way in (1, -1):
                moved = slide(outside, way * dz, self.rate)
                g = inside.min_gap(moved, self.gap + LOOK)     # all the way, never tighter
                if g < self.gap - TOL:
                    errs.append(f"slid {way * dz:+.1f} mm along the screw, gap {g:.3f} mm < "
                                f"{self.gap:.2f} mm")
        apart = inside.min_gap(slide(outside, self.travel, self.rate), 1.0)
        if apart < 1.0:
            errs.append(f"slid {self.travel:.1f} mm, still {apart:.2f} mm from parting")
        for k, cs in enumerate(sections):
            errs += [f"section {k}: {e}" for e in narrow(cs, self.wall or limits.min_xy_wall)]
        return errs
